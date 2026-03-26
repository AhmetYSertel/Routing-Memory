#!/usr/bin/env python3
"""A6: Bucket Imbalance Analysis -- Bucket size distribution and capping.

Tests:
- Bucket size distribution (histogram)
- Max, mean, p95 bucket sizes
- Gini coefficient
- Capping simulation: p90, p95, p99 -> R@5 impact

Data: 100K items, K=256
Runtime: ~30 minutes
"""
import os
import sys
import json
import time
import numpy as np
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences
from experiments.shared.plotting import setup_style, save_figure, COLORS

# -- Config --
N_ITEMS = 100_000
FORCED_K = 256
CAPPING_PERCENTILES = [90, 95, 99]
N_QUERIES = 500
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "a6_imbalance")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def compute_gini(sizes):
    if len(sizes) == 0 or np.sum(sizes) == 0:
        return 0.0
    sorted_s = np.sort(sizes).astype(float)
    n = len(sorted_s)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_s) - (n + 1) * np.sum(sorted_s)) / (n * np.sum(sorted_s)))


def run():
    print("=" * 60)
    print("A6: Bucket Imbalance Analysis")
    print("=" * 60)
    np.random.seed(EXP_SEED)

    from rm.embeddings.local import LocalEmbeddings
    embedder = LocalEmbeddings("all-MiniLM-L6-v2")

    # Generate data
    print(f"\n[1/4] Generating {N_ITEMS:,} items...")
    t0 = time.time()
    sents = generate_sentences(N_ITEMS, seed=EXP_SEED)
    texts = [s for s, _ in sents]

    print("  Embedding...")
    batch_size = 512
    embs_list = []
    for i in range(0, len(texts), batch_size):
        embs_list.append(embedder.encode_batch(texts[i:i+batch_size]))
        if (i // batch_size) % 20 == 0 and i > 0:
            print(f"    {min(i+batch_size, len(texts)):,}/{len(texts):,}")
    embs = np.vstack(embs_list)
    dim = embs.shape[1]
    print(f"  Done: {embs.shape}, took {time.time()-t0:.1f}s")

    # -- Step 2: Fit with forced K --
    print(f"\n[2/4] Fitting K={FORCED_K}...")
    kmeans = MiniBatchKMeans(n_clusters=FORCED_K, random_state=EXP_SEED,
                             batch_size=min(1024, N_ITEMS), n_init=3)
    labels = kmeans.fit_predict(embs)
    centroids = kmeans.cluster_centers_
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = (centroids / np.maximum(norms, 1e-10)).astype(np.float32)

    bucket_sizes = np.bincount(labels, minlength=FORCED_K)
    gini = compute_gini(bucket_sizes)
    print(f"  Gini={gini:.4f}, max={bucket_sizes.max()}, min={bucket_sizes.min()}, "
          f"mean={bucket_sizes.mean():.1f}, p95={np.percentile(bucket_sizes, 95):.0f}")

    # -- Step 3: Capping simulation --
    print(f"\n[3/4] Capping simulation...")

    # Queries
    rng = np.random.RandomState(EXP_SEED)
    q_idx = rng.choice(N_ITEMS, N_QUERIES, replace=False)
    q_embs = embs[q_idx] + rng.randn(N_QUERIES, dim).astype(np.float32) * 0.05
    q_norms = np.linalg.norm(q_embs, axis=1, keepdims=True)
    q_embs /= np.maximum(q_norms, 1e-10)

    # Dense GT
    print("  Computing dense GT...")
    dense_gts = []
    for qe in q_embs:
        scores = qe @ embs.T
        dense_gts.append(set(np.argsort(scores)[-5:][::-1]))

    # Build bucket->items mapping
    bucket_items = {k: [] for k in range(FORCED_K)}
    for idx, label in enumerate(labels):
        bucket_items[label].append(idx)

    # Uncapped recall
    def compute_recall_with_cap(cap=None):
        recalls = []
        for qi, qe in enumerate(q_embs):
            # Find top centroids
            dots = qe @ centroids.T
            top_cids = np.argsort(dots)[-8:][::-1]  # n_probes=8

            candidates = []
            for cid in top_cids:
                items = bucket_items[cid]
                if cap is not None:
                    items = items[:cap]
                for item_idx in items:
                    score = float(qe @ embs[item_idx])
                    candidates.append((item_idx, score))

            candidates.sort(key=lambda x: x[1], reverse=True)
            top5 = set(c[0] for c in candidates[:5])
            recalls.append(len(top5 & dense_gts[qi]) / 5)
        return float(np.mean(recalls))

    uncapped_recall = compute_recall_with_cap(cap=None)
    print(f"  Uncapped R@5: {uncapped_recall:.4f}")

    capping_results = [{"cap": "none", "recall@5": round(uncapped_recall, 4)}]
    for pct in CAPPING_PERCENTILES:
        cap_value = int(np.percentile(bucket_sizes, pct))
        recall = compute_recall_with_cap(cap=cap_value)
        capping_results.append({
            "cap": f"p{pct}",
            "cap_value": cap_value,
            "recall@5": round(recall, 4),
            "recall_drop": round(uncapped_recall - recall, 4),
        })
        print(f"  p{pct} cap={cap_value}: R@5={recall:.4f} (drop={uncapped_recall - recall:.4f})")

    # -- Step 4: Figures --
    print(f"\n[4/4] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Fig 1: Bucket size histogram
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(bucket_sizes, bins=50, color=COLORS["rm"], edgecolor="black", linewidth=0.5, alpha=0.8)
    ax.axvline(x=bucket_sizes.mean(), color=COLORS["dense"], linestyle="--", linewidth=2,
               label=f"Mean={bucket_sizes.mean():.0f}")
    ax.axvline(x=np.percentile(bucket_sizes, 95), color=COLORS["accent2"], linestyle=":",
               linewidth=2, label=f"p95={np.percentile(bucket_sizes, 95):.0f}")
    ax.axvline(x=bucket_sizes.max(), color=COLORS["accent3"], linestyle="-.",
               linewidth=2, label=f"Max={bucket_sizes.max()}")
    ax.set_xlabel("Bucket Size")
    ax.set_ylabel("Count")
    ax.set_title(f"A6: Bucket Size Distribution (K={FORCED_K}, N={N_ITEMS:,}, Gini={gini:.3f})")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a6_fig1_bucket_histogram.png")
    print("  -> a6_fig1_bucket_histogram.png")

    # Fig 2: Capping simulation
    fig, ax = plt.subplots(figsize=(8, 5))
    cap_labels = [r["cap"] for r in capping_results]
    cap_recalls = [r["recall@5"] for r in capping_results]
    colors_bar = [COLORS["rm"]] + [COLORS["accent1"]] * len(CAPPING_PERCENTILES)
    bars = ax.bar(cap_labels, cap_recalls, color=colors_bar, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, cap_recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Recall@5")
    ax.set_title("A6: Capping Simulation -- Impact on Recall")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a6_fig2_capping_simulation.png")
    print("  -> a6_fig2_capping_simulation.png")

    # -- Save --
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "A6_Bucket_Imbalance",
        "n_items": N_ITEMS,
        "K": FORCED_K,
        "gini": round(gini, 4),
        "bucket_stats": {
            "max": int(bucket_sizes.max()),
            "min": int(bucket_sizes.min()),
            "mean": round(float(bucket_sizes.mean()), 1),
            "p50": int(np.percentile(bucket_sizes, 50)),
            "p95": int(np.percentile(bucket_sizes, 95)),
            "p99": int(np.percentile(bucket_sizes, 99)),
        },
        "capping_results": capping_results,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")
    return metrics


if __name__ == "__main__":
    run()
