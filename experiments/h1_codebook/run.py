#!/usr/bin/env python3
"""H1: Codebook Fundamentals — VQ codebook behavior across K values.

Tests:
- K scaling: K=2, 4, 16, 64, 256, 512, 1024
- Per-K: mean cosine fidelity, median fidelity, dead code rate, Gini coefficient
- Sweet spot analysis: fidelity gain per K doubling

Data: 10K sentences via sentence-transformers (real embeddings, d=384)
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rm.embeddings.local import LocalEmbeddings
from rm.codebook import Codebook

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences
from experiments.shared.plotting import setup_style, save_figure, COLORS, COLOR_CYCLE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ───────────────────────────────────────────────────────────────────

N_ITEMS = 10_000
K_VALUES = [2, 4, 16, 64, 256, 512, 1024]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h1_codebook")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def compute_gini(sizes: np.ndarray) -> float:
    """Gini coefficient of bucket sizes."""
    if len(sizes) == 0 or sizes.sum() == 0:
        return 0.0
    sorted_s = np.sort(sizes).astype(float)
    n = len(sorted_s)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_s) - (n + 1) * np.sum(sorted_s)) / (n * np.sum(sorted_s)))


def cosine_fidelity(original: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    """Cosine similarity between original vectors and their centroid reconstructions."""
    dots = np.sum(original * reconstructed, axis=1)
    return dots  # already normalized


def run():
    print("=" * 60)
    print("H1: Codebook Fundamentals")
    print("=" * 60)

    np.random.seed(EXP_SEED)

    # ── Step 1: Generate data ────────────────────────────────────────────────
    print(f"\n[1/4] Generating {N_ITEMS} sentences and computing embeddings...")
    t0 = time.time()
    sentences_with_cats = generate_sentences(N_ITEMS, seed=EXP_SEED)
    texts = [s for s, _ in sentences_with_cats]

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")
    embeddings = embedder.encode_batch(texts)
    print(f"  Embeddings shape: {embeddings.shape}, took {time.time() - t0:.1f}s")

    # ── Step 2: Sweep K values ───────────────────────────────────────────────
    print(f"\n[2/4] Sweeping K values: {K_VALUES}")

    results = []
    for K in K_VALUES:
        print(f"  K={K:>5d} ... ", end="", flush=True)
        t1 = time.time()

        # Fit codebook with fixed K
        cb = Codebook(dim=embeddings.shape[1], seed=EXP_SEED)
        # Override adaptive K — force specific K
        from sklearn.cluster import MiniBatchKMeans

        actual_k = min(K, N_ITEMS)
        kmeans = MiniBatchKMeans(
            n_clusters=actual_k,
            random_state=EXP_SEED,
            batch_size=min(256, N_ITEMS),
            n_init=3,
        )
        labels = kmeans.fit_predict(embeddings)

        # Normalize centroids
        centroids = kmeans.cluster_centers_
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        centroids = (centroids / norms).astype(np.float32)

        # Reconstruct: each point replaced by its centroid
        reconstructed = centroids[labels]

        # Cosine fidelity
        fidelities = cosine_fidelity(embeddings, reconstructed)
        mean_fidelity = float(np.mean(fidelities))
        median_fidelity = float(np.median(fidelities))
        std_fidelity = float(np.std(fidelities))
        p5_fidelity = float(np.percentile(fidelities, 5))
        p95_fidelity = float(np.percentile(fidelities, 95))

        # Bucket sizes
        bucket_sizes = np.bincount(labels, minlength=actual_k)
        dead_codes = int(np.sum(bucket_sizes == 0))
        dead_code_rate = dead_codes / actual_k
        gini = compute_gini(bucket_sizes)

        # Quantization error stats
        qerrs = 1.0 - fidelities
        mean_qerr = float(np.mean(qerrs))

        elapsed = time.time() - t1

        result = {
            "K": K,
            "actual_K": actual_k,
            "mean_fidelity": round(mean_fidelity, 6),
            "median_fidelity": round(median_fidelity, 6),
            "std_fidelity": round(std_fidelity, 6),
            "p5_fidelity": round(p5_fidelity, 6),
            "p95_fidelity": round(p95_fidelity, 6),
            "mean_qerr": round(mean_qerr, 6),
            "dead_codes": dead_codes,
            "dead_code_rate": round(dead_code_rate, 4),
            "gini": round(gini, 4),
            "max_bucket": int(bucket_sizes.max()),
            "min_bucket": int(bucket_sizes[bucket_sizes > 0].min()) if dead_codes < actual_k else 0,
            "mean_bucket": round(float(bucket_sizes.mean()), 1),
            "time_s": round(elapsed, 2),
        }
        results.append(result)
        print(f"fidelity={mean_fidelity:.4f}  gini={gini:.3f}  dead={dead_codes}  ({elapsed:.1f}s)")

    # ── Step 3: Sweet spot analysis ──────────────────────────────────────────
    print(f"\n[3/4] Sweet spot analysis...")

    sweet_spot = []
    for i in range(1, len(results)):
        prev = results[i - 1]
        curr = results[i]
        fidelity_gain = curr["mean_fidelity"] - prev["mean_fidelity"]
        k_ratio = curr["K"] / prev["K"]
        gain_per_doubling = fidelity_gain / np.log2(k_ratio) if k_ratio > 1 else 0
        sweet_spot.append({
            "K_from": prev["K"],
            "K_to": curr["K"],
            "fidelity_gain": round(fidelity_gain, 6),
            "gain_per_doubling": round(gain_per_doubling, 6),
        })

    best_transition = max(sweet_spot, key=lambda x: x["gain_per_doubling"])
    print(f"  Best gain/doubling: K={best_transition['K_from']}->{best_transition['K_to']}, "
          f"delta={best_transition['fidelity_gain']:.4f}, gain/2x={best_transition['gain_per_doubling']:.4f}")

    # ── Step 4: Figures ──────────────────────────────────────────────────────
    print(f"\n[4/4] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    ks = [r["K"] for r in results]

    # Fig 1: Fidelity vs K
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [r["mean_fidelity"] for r in results]
    medians = [r["median_fidelity"] for r in results]
    p5s = [r["p5_fidelity"] for r in results]
    p95s = [r["p95_fidelity"] for r in results]

    ax.fill_between(ks, p5s, p95s, alpha=0.15, color=COLORS["rm"])
    ax.plot(ks, means, "o-", color=COLORS["rm"], linewidth=2, label="Mean fidelity")
    ax.plot(ks, medians, "s--", color=COLORS["accent1"], linewidth=1.5, label="Median fidelity")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("K (number of centroids)")
    ax.set_ylabel("Cosine Fidelity")
    ax.set_title("H1: Codebook Fidelity vs K")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h1_fig1_fidelity_vs_k.png")
    print("  -> h1_fig1_fidelity_vs_k.png")

    # Fig 2: Gini vs K
    fig, ax = plt.subplots(figsize=(8, 5))
    ginis = [r["gini"] for r in results]
    bars = ax.bar(range(len(ks)), ginis, color=COLORS["accent2"], edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("K (number of centroids)")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("H1: Bucket Imbalance (Gini) vs K")
    for bar, g in zip(bars, ginis):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{g:.3f}", ha="center", va="bottom", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h1_fig2_gini_vs_k.png")
    print("  -> h1_fig2_gini_vs_k.png")

    # Fig 3: Dead code rate vs K
    fig, ax = plt.subplots(figsize=(8, 5))
    dcrs = [r["dead_code_rate"] * 100 for r in results]
    bars = ax.bar(range(len(ks)), dcrs, color=COLORS["dense"], edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("K (number of centroids)")
    ax.set_ylabel("Dead Code Rate (%)")
    ax.set_title("H1: Dead Code Rate vs K")
    for bar, d in zip(bars, dcrs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{d:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h1_fig3_dead_code_vs_k.png")
    print("  -> h1_fig3_dead_code_vs_k.png")

    # Fig 4: Sweet spot — gain per doubling
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"{s['K_from']}->{s['K_to']}" for s in sweet_spot]
    gains = [s["gain_per_doubling"] for s in sweet_spot]
    colors = [COLORS["accent1"] if g == max(gains) else COLORS["rm_light"] for g in gains]
    bars = ax.bar(range(len(labels)), gains, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30)
    ax.set_xlabel("K Transition")
    ax.set_ylabel("Fidelity Gain per K-Doubling")
    ax.set_title("H1: Sweet Spot Analysis")
    for bar, g in zip(bars, gains):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0002,
                f"{g:.4f}", ha="center", va="bottom", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h1_fig4_sweet_spot.png")
    print("  -> h1_fig4_sweet_spot.png")

    # ── Save metrics ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H1_Codebook_Fundamentals",
        "n_items": N_ITEMS,
        "k_values": K_VALUES,
        "results": results,
        "sweet_spot": sweet_spot,
        "best_transition": best_transition,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    # Print summary table
    print("\n" + "=" * 80)
    print(f"{'K':>6} {'Fidelity':>10} {'Gini':>8} {'Dead%':>8} {'MaxBkt':>8} {'MeanBkt':>8}")
    print("-" * 80)
    for r in results:
        print(f"{r['K']:>6} {r['mean_fidelity']:>10.4f} {r['gini']:>8.3f} "
              f"{r['dead_code_rate']*100:>7.1f}% {r['max_bucket']:>8} {r['mean_bucket']:>8.1f}")
    print("=" * 80)

    return metrics


if __name__ == "__main__":
    run()
