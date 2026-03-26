#!/usr/bin/env python3
"""H4: Adaptive K Heuristics — K auto-selection strategies.

Tests:
- Heuristics: N/B_target, sqrtN, sqrtN/2, 2sqrtN
- Scales: 1K, 5K, 10K items
- Per heuristic + scale: R@5, Gini, bucket imbalance

Data: Real embeddings across 3 corpus sizes
"""
import os
import sys
import json
import time
import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rm.embeddings.local import LocalEmbeddings
from rm.codebook import Codebook
from rm.retrieval import L1Retriever

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences, generate_queries
from experiments.shared.plotting import setup_style, save_figure, COLORS, COLOR_CYCLE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans

# ── Config ───────────────────────────────────────────────────────────────────

SCALES = [1_000, 5_000, 10_000]
N_QUERIES = 300
N_PROBES = 8
B_TARGET = 20  # target bucket size for N/B_target heuristic
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h4_adaptive_k")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

HEURISTICS = {
    "N/B_target": lambda n: max(2, int(math.ceil(n / B_TARGET))),
    "sqrtN": lambda n: max(2, int(math.ceil(math.sqrt(n)))),
    "sqrtN/2": lambda n: max(2, int(math.ceil(math.sqrt(n) / 2))),
    "2sqrtN": lambda n: max(2, int(math.ceil(2 * math.sqrt(n)))),
}


def compute_gini(sizes: np.ndarray) -> float:
    if len(sizes) == 0 or sizes.sum() == 0:
        return 0.0
    sorted_s = np.sort(sizes).astype(float)
    n = len(sorted_s)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_s) - (n + 1) * np.sum(sorted_s)) / (n * np.sum(sorted_s)))


def fit_with_k(embeddings, item_ids, K, seed):
    """Fit codebook with forced K."""
    K = min(K, len(item_ids))
    kmeans = MiniBatchKMeans(n_clusters=K, random_state=seed, batch_size=min(256, len(item_ids)), n_init=3)
    labels = kmeans.fit_predict(embeddings)
    centroids = kmeans.cluster_centers_
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = (centroids / np.maximum(norms, 1e-10)).astype(np.float32)

    cb = Codebook(dim=embeddings.shape[1], seed=seed)
    cb.centroids = centroids
    cb._fitted = True
    cb.buckets = {}
    for idx, label in enumerate(labels):
        label = int(label)
        if label not in cb.buckets:
            from rm.codebook import CentroidBucket
            cb.buckets[label] = CentroidBucket()
        cb.buckets[label].item_ids.append(item_ids[idx])
        cb.buckets[label].embeddings.append(embeddings[idx])
    cb._n_items = len(item_ids)
    return cb, labels


def run():
    print("=" * 60)
    print("H4: Adaptive K Heuristics")
    print("=" * 60)

    np.random.seed(EXP_SEED)

    # ── Step 1: Generate data at all scales ──────────────────────────────────
    max_n = max(SCALES)
    print(f"\n[1/3] Generating {max_n} sentences and embeddings...")
    t0 = time.time()
    sentences_with_cats = generate_sentences(max_n, seed=EXP_SEED)
    texts = [s for s, _ in sentences_with_cats]

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")
    all_embeddings = embedder.encode_batch(texts)
    print(f"  Embedded {max_n} items: {time.time() - t0:.1f}s")

    # ── Step 2: Run experiments ──────────────────────────────────────────────
    print(f"\n[2/3] Running heuristics across scales...")

    all_results = []

    for scale in SCALES:
        print(f"\n  === Scale: N={scale} ===")
        embs = all_embeddings[:scale]
        item_ids = [f"item_{i}" for i in range(scale)]
        txts = texts[:scale]

        # Generate queries
        queries_with_gt = generate_queries(txts, N_QUERIES, seed=EXP_SEED)
        query_texts = [q for q, _ in queries_with_gt]
        query_embs = embedder.encode_batch(query_texts)

        # Dense ground truth
        dense_gts = []
        for qe in query_embs:
            scores = qe @ embs.T
            dense_gts.append(list(np.argsort(scores)[-20:][::-1]))

        for h_name, h_func in HEURISTICS.items():
            K = h_func(scale)
            K = min(K, 512)  # cap
            print(f"    {h_name:>12s} -> K={K:>5d} ... ", end="", flush=True)
            t1 = time.time()

            cb, labels = fit_with_k(embs, item_ids, K, EXP_SEED)

            # Retriever
            retriever = L1Retriever(cb, n_probes=N_PROBES, top_k=20, score_threshold=0.0)
            for iid, txt, emb in zip(item_ids, txts, embs):
                retriever.register_item(iid, txt, emb)

            # Recall@5
            id_to_idx = {f"item_{i}": i for i in range(scale)}
            recalls = []
            for qi, qe in enumerate(query_embs):
                l1_result = retriever.query(qe)
                retrieved_idx = [id_to_idx[r.item_id] for r in l1_result.results if r.item_id in id_to_idx]
                gt5 = set(dense_gts[qi][:5])
                r5 = len(set(retrieved_idx[:5]) & gt5) / max(len(gt5), 1)
                recalls.append(r5)

            # Bucket stats
            bucket_sizes = np.array([len(cb.buckets[cid].item_ids) if cid in cb.buckets else 0 for cid in range(cb.K)])
            gini = compute_gini(bucket_sizes)
            imbalance = float(bucket_sizes.max()) / max(float(bucket_sizes[bucket_sizes > 0].mean()), 1)
            dead_rate = float(np.sum(bucket_sizes == 0)) / cb.K

            elapsed = time.time() - t1
            result = {
                "scale": scale,
                "heuristic": h_name,
                "K": K,
                "recall_at5": round(float(np.mean(recalls)), 4),
                "gini": round(gini, 4),
                "bucket_imbalance": round(imbalance, 2),
                "dead_code_rate": round(dead_rate, 4),
                "max_bucket": int(bucket_sizes.max()),
                "mean_bucket": round(float(bucket_sizes.mean()), 1),
                "time_s": round(elapsed, 2),
            }
            all_results.append(result)
            print(f"R@5={result['recall_at5']:.4f}  Gini={gini:.3f}  ({elapsed:.1f}s)")

    # ── Step 3: Figures ──────────────────────────────────────────────────────
    print(f"\n[3/3] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    h_names = list(HEURISTICS.keys())

    # Fig 1: R@5 by heuristic (grouped bar, per scale)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(h_names))
    width = 0.25
    for si, scale in enumerate(SCALES):
        vals = [r["recall_at5"] for r in all_results if r["scale"] == scale]
        ax.bar(x + si * width, vals, width, label=f"N={scale:,}", color=COLOR_CYCLE[si])
    ax.set_xticks(x + width)
    ax.set_xticklabels(h_names)
    ax.set_ylabel("Recall@5")
    ax.set_title("H4: Recall@5 by K Heuristic and Scale")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h4_fig1_recall_by_heuristic.png")
    print("  ->h4_fig1_recall_by_heuristic.png")

    # Fig 2: Gini by heuristic (grouped bar)
    fig, ax = plt.subplots(figsize=(10, 5))
    for si, scale in enumerate(SCALES):
        vals = [r["gini"] for r in all_results if r["scale"] == scale]
        ax.bar(x + si * width, vals, width, label=f"N={scale:,}", color=COLOR_CYCLE[si])
    ax.set_xticks(x + width)
    ax.set_xticklabels(h_names)
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("H4: Bucket Imbalance (Gini) by K Heuristic and Scale")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h4_fig2_gini_by_heuristic.png")
    print("  ->h4_fig2_gini_by_heuristic.png")

    # Fig 3: K values chosen by each heuristic (table-like bar)
    fig, ax = plt.subplots(figsize=(10, 5))
    for si, scale in enumerate(SCALES):
        vals = [r["K"] for r in all_results if r["scale"] == scale]
        ax.bar(x + si * width, vals, width, label=f"N={scale:,}", color=COLOR_CYCLE[si])
    ax.set_xticks(x + width)
    ax.set_xticklabels(h_names)
    ax.set_ylabel("K (centroids)")
    ax.set_title("H4: K Selected by Each Heuristic")
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h4_fig3_k_selected.png")
    print("  ->h4_fig3_k_selected.png")

    # ── Save metrics ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H4_Adaptive_K_Heuristics",
        "scales": SCALES,
        "heuristics": h_names,
        "n_queries": N_QUERIES,
        "results": all_results,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    # Summary table
    print("\n" + "=" * 90)
    print(f"{'Scale':>8} {'Heuristic':>12} {'K':>6} {'R@5':>8} {'Gini':>8} {'Imbal':>8} {'Dead%':>8}")
    print("-" * 90)
    for r in all_results:
        print(f"{r['scale']:>8,} {r['heuristic']:>12} {r['K']:>6} {r['recall_at5']:>8.4f} "
              f"{r['gini']:>8.3f} {r['bucket_imbalance']:>8.1f}x {r['dead_code_rate']*100:>7.1f}%")
    print("=" * 90)

    return metrics


if __name__ == "__main__":
    run()
