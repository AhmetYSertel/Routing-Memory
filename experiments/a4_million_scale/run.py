#!/usr/bin/env python3
"""A4: Million-Scale Scalability -- RM at 100K-1M scale.

Tests:
- Scales: 100K, 300K, 500K, 1M
- Per scale: RM R@5, Dense R@5, ratio, latency
- Token savings, compression ratio

FIX: Use adaptive K that scales with N. Override K_MAX per scale.
Heuristic: K = 2*sqrt(N), which gives K=632 at 100K, K=2000 at 1M.

Data: Synthetic paragraphs
Runtime: ~4-6 hours (embedding 1M paragraphs)
"""
import os
import sys
import json
import time
import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences
from experiments.shared.plotting import setup_style, save_figure, COLORS

# -- Config --
SCALES = [100_000, 300_000, 500_000, 1_000_000]
N_QUERIES = 500
TOP_K = 20  # reranking pool size
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "a4_million_scale")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def adaptive_k_for_scale(n: int) -> int:
    """Compute K using 2*sqrt(N) heuristic, capped at 4096."""
    return min(int(math.ceil(2 * math.sqrt(n))), 4096)


def generate_large_corpus(n: int, seed: int):
    """Generate large corpus. Tries Wikipedia, falls back to synthetic."""
    try:
        from datasets import load_dataset
        print(f"  Loading Wikipedia paragraphs ({n:,})...")
        ds = load_dataset("wikipedia", "20220301.en", split="train", streaming=True)
        texts = []
        for row in ds:
            paragraphs = row["text"].split("\n\n")
            for p in paragraphs:
                p = p.strip()
                if len(p) > 50:
                    texts.append(p[:500])
                if len(texts) >= n:
                    break
            if len(texts) >= n:
                break
        if len(texts) >= n // 2:
            return texts[:n]
    except Exception as e:
        print(f"  Wikipedia load failed: {e}")

    print(f"  Generating {n:,} synthetic paragraphs...")
    all_texts = []
    batch = 10_000
    for i in range(0, n, batch):
        sents = generate_sentences(min(batch, n - i), seed=seed + i)
        all_texts.extend([s for s, _ in sents])
    return all_texts[:n]


def run():
    print("=" * 60)
    print("A4: Million-Scale Scalability")
    print("=" * 60)
    np.random.seed(EXP_SEED)

    from rm.embeddings.local import LocalEmbeddings
    from rm.codebook import Codebook
    from rm.retrieval import L1Retriever
    from sklearn.cluster import MiniBatchKMeans

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")

    # Generate max corpus
    max_n = max(SCALES)
    print(f"\n[1/3] Generating corpus up to {max_n:,} items...")
    t0 = time.time()
    all_texts = generate_large_corpus(max_n, seed=EXP_SEED)
    actual_max = len(all_texts)
    print(f"  Generated {actual_max:,} texts, took {time.time()-t0:.1f}s")

    # Embed everything
    print(f"\n[2/3] Embedding {actual_max:,} items...")
    t1 = time.time()
    batch_size = 512
    all_embs_list = []
    for i in range(0, actual_max, batch_size):
        batch = all_texts[i:i+batch_size]
        all_embs_list.append(embedder.encode_batch(batch))
        if (i // batch_size) % 50 == 0 and i > 0:
            print(f"    {min(i+batch_size, actual_max):,}/{actual_max:,}")
    all_embs = np.vstack(all_embs_list)
    dim = all_embs.shape[1]
    print(f"  Embeddings: {all_embs.shape}, took {time.time()-t1:.1f}s")

    # Queries
    rng = np.random.RandomState(EXP_SEED)
    q_indices = rng.choice(actual_max, N_QUERIES, replace=False)
    q_embs = all_embs[q_indices] + rng.randn(N_QUERIES, dim).astype(np.float32) * 0.05
    norms = np.linalg.norm(q_embs, axis=1, keepdims=True)
    q_embs /= np.maximum(norms, 1e-10)

    # Run per scale
    print(f"\n[3/3] Running scale sweep...")
    scale_results = []

    for scale in SCALES:
        if scale > actual_max:
            print(f"  N={scale:,} -- skipping (only {actual_max:,} available)")
            continue

        print(f"\n  === N={scale:,} ===")
        embs = all_embs[:scale]
        item_ids = [f"item_{i}" for i in range(scale)]

        # Adaptive K for this scale
        target_k = adaptive_k_for_scale(scale)
        actual_k = min(target_k, scale)

        # Fit codebook with proper K using direct MiniBatchKMeans
        t2 = time.time()
        kmeans = MiniBatchKMeans(
            n_clusters=actual_k,
            random_state=EXP_SEED,
            batch_size=min(1024, scale),
            n_init=3,
        )
        labels = kmeans.fit_predict(embs)

        # Build codebook manually
        centroids = kmeans.cluster_centers_
        cnorms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = (centroids / np.maximum(cnorms, 1e-10)).astype(np.float32)

        cb = Codebook(dim=dim, seed=EXP_SEED)
        cb.centroids = centroids
        cb._fitted = True
        cb.buckets = {}
        from rm.codebook import CentroidBucket
        for idx, label in enumerate(labels):
            label = int(label)
            if label not in cb.buckets:
                cb.buckets[label] = CentroidBucket()
            cb.buckets[label].item_ids.append(item_ids[idx])
            cb.buckets[label].embeddings.append(embs[idx])
        cb._n_items = scale

        fit_time = time.time() - t2
        # Adaptive n_probes: probe ~5% of K, min 8, max 128
        n_probes = max(8, min(128, int(math.ceil(actual_k * 0.05))))
        print(f"    K={cb.K} (target={target_k}), n_probes={n_probes}, fit time={fit_time:.1f}s")

        retriever = L1Retriever(cb, n_probes=n_probes, top_k=TOP_K, score_threshold=0.0)
        for iid, emb in zip(item_ids, embs):
            retriever.register_item(iid, "", emb)

        id_to_idx = {f"item_{i}": i for i in range(scale)}

        # RM recall + latency
        rm_recalls = []
        rm_latencies = []
        for qi, qe in enumerate(q_embs):
            t3 = time.perf_counter()
            l1 = retriever.query(qe)
            rm_latencies.append((time.perf_counter() - t3) * 1e6)
            retrieved = set(id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx)
            # GT: dense top-5
            scores = qe @ embs.T
            gt5 = set(np.argsort(scores)[-5:][::-1])
            rm_recalls.append(len(retrieved & gt5) / 5)

        # Dense latency
        dense_latencies = []
        for qe in q_embs:
            t3 = time.perf_counter()
            scores = qe @ embs.T
            _ = np.argsort(scores)[-5:][::-1]
            dense_latencies.append((time.perf_counter() - t3) * 1e6)

        # Storage: routing-only = N * 2 bytes (uint16 centroid_id) + K * d * 4 (centroids)
        routing_only_bytes = scale * 2 + cb.K * dim * 4
        dense_fp16_bytes = scale * dim * 2

        result = {
            "scale": scale,
            "K": cb.K,
            "n_probes": n_probes,
            "rm_recall_at5": round(float(np.mean(rm_recalls)), 4),
            "dense_recall_at5": 1.0,
            "ratio": round(float(np.mean(rm_recalls)), 4),
            "rm_latency_p50_us": round(float(np.percentile(rm_latencies, 50)), 1),
            "dense_latency_p50_us": round(float(np.percentile(dense_latencies, 50)), 1),
            "rm_bytes": routing_only_bytes,
            "dense_fp16_bytes": dense_fp16_bytes,
            "compression": round(dense_fp16_bytes / max(routing_only_bytes, 1), 1),
        }
        scale_results.append(result)
        print(f"    RM R@5={result['rm_recall_at5']:.4f}  "
              f"RM lat={result['rm_latency_p50_us']:.0f}us  "
              f"Dense lat={result['dense_latency_p50_us']:.0f}us  "
              f"Compression={result['compression']:.0f}x")

    # -- Figures --
    if not scale_results:
        print("  No results to plot!")
        return {"experiment": "A4_Million_Scale", "error": "no_scales_completed"}

    print(f"\n  Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    scales_k = [r["scale"] / 1000 for r in scale_results]

    # Fig 1: Latency vs corpus size
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(scales_k, [r["rm_latency_p50_us"] for r in scale_results],
            "o-", color=COLORS["rm"], linewidth=2, label="RM p50")
    ax.plot(scales_k, [r["dense_latency_p50_us"] for r in scale_results],
            "s-", color=COLORS["dense"], linewidth=2, label="Dense p50")
    ax.set_xlabel("Corpus Size (K items)")
    ax.set_ylabel("Latency p50 (us)")
    ax.set_title("A4: Latency vs Corpus Size")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "a4_fig1_latency_vs_scale.png")
    print("  -> a4_fig1_latency_vs_scale.png")

    # Fig 2: Compression vs corpus size
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(scale_results)), [r["compression"] for r in scale_results],
                  color=COLORS["rm"], edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(scale_results)))
    ax.set_xticklabels([f"{r['scale']:,}" for r in scale_results], rotation=20)
    ax.set_xlabel("Corpus Size")
    ax.set_ylabel("Compression Ratio (vs fp16)")
    ax.set_title("A4: Compression at Scale")
    for bar, r in zip(bars, scale_results):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{r['compression']:.0f}x\nK={r['K']}", ha="center", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a4_fig2_compression.png")
    print("  -> a4_fig2_compression.png")

    # Fig 3: Recall parity
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(scales_k, [r["rm_recall_at5"] for r in scale_results],
            "o-", color=COLORS["rm"], linewidth=2, markersize=8, label="RM R@5")
    ax.axhline(y=1.0, color=COLORS["dense"], linestyle="--", label="Dense R@5")
    ax.set_xlabel("Corpus Size (K items)")
    ax.set_ylabel("Recall@5")
    ax.set_title("A4: Recall Parity at Scale (adaptive n_probes)")
    ax.legend()
    ax.set_ylim(0, 1.1)
    for r in scale_results:
        ax.annotate(f"K={r['K']}", (r["scale"]/1000, r["rm_recall_at5"]),
                    textcoords="offset points", xytext=(0, 10), fontsize=9, ha="center")
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "a4_fig3_recall_parity.png")
    print("  -> a4_fig3_recall_parity.png")

    # -- Save --
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "A4_Million_Scale_Scalability",
        "scales": SCALES,
        "n_queries": N_QUERIES,
        "n_probes": "adaptive (5% of K, min=8, max=128)",
        "k_heuristic": "2*sqrt(N), capped at 4096",
        "scale_results": scale_results,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")
    return metrics


if __name__ == "__main__":
    run()
