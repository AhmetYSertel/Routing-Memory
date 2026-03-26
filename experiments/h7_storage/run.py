#!/usr/bin/env python3
"""H7: Storage & Latency Micro-Benchmark -- Compression ratio and routing latency.

Tests:
- Routing index size vs dense fp16 index size
- Compression ratio (routing-only vs full-index)
- Routing latency: p50, p95, p99
- Dense flat latency: p50, p95, p99
- Throughput: queries/second

FIX: Compression calculation now separates:
  - Routing-only: N * sizeof(centroid_id) = N * 2 bytes
  - Full index: centroids (K*d*4) + assignments (N*2)
  - Paper's 768x = d*2 (fp32->centroid_id), which is the per-item routing gain

Data: 10K items, 1K queries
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
from rm.retrieval import L1Retriever

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences
from experiments.shared.plotting import setup_style, save_figure, COLORS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -- Config --
N_ITEMS = 10_000
N_QUERIES = 1_000
N_PROBES = 8
N_WARMUP = 50
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h7_storage")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def run():
    print("=" * 60)
    print("H7: Storage & Latency Micro-Benchmark")
    print("=" * 60)

    np.random.seed(EXP_SEED)

    # -- Step 1: Generate data --
    print(f"\n[1/4] Generating {N_ITEMS} items and {N_QUERIES} queries...")
    t0 = time.time()
    sentences_with_cats = generate_sentences(N_ITEMS, seed=EXP_SEED)
    texts = [s for s, _ in sentences_with_cats]

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")
    embeddings = embedder.encode_batch(texts)
    item_ids = [f"item_{i}" for i in range(N_ITEMS)]
    dim = embeddings.shape[1]

    rng = np.random.RandomState(EXP_SEED)
    query_indices = rng.choice(N_ITEMS, N_QUERIES + N_WARMUP, replace=False)
    query_embs = embeddings[query_indices[:N_QUERIES + N_WARMUP]].copy()
    noise = rng.randn(N_QUERIES + N_WARMUP, dim).astype(np.float32) * 0.05
    query_embs += noise
    norms = np.linalg.norm(query_embs, axis=1, keepdims=True)
    query_embs /= np.maximum(norms, 1e-10)

    print(f"  Items: {embeddings.shape}, Queries: {query_embs.shape}, took {time.time() - t0:.1f}s")

    # -- Step 2: Storage comparison --
    print(f"\n[2/4] Computing storage sizes...")

    cb = Codebook(dim=dim, seed=EXP_SEED)
    cb.fit(embeddings, item_ids)
    K = cb.K

    # Dense storage
    dense_fp32_bytes = N_ITEMS * dim * 4   # N*d*4
    dense_fp16_bytes = N_ITEMS * dim * 2   # N*d*2

    # RM storage breakdown:
    # 1. Per-item routing overhead: just the centroid assignment
    per_item_routing_bytes = N_ITEMS * 2        # uint16 centroid_id per item
    # 2. Centroid codebook (fixed overhead, amortizes with N)
    centroid_bytes = K * dim * 4                # K centroids in fp32
    # 3. Full RM index = codebook + assignments
    rm_full_bytes = centroid_bytes + per_item_routing_bytes

    # Compression ratios
    # Per-item: each item goes from d*4 bytes (fp32) to 2 bytes (centroid_id)
    per_item_compression_fp32 = (dim * 4) / 2   # = d*2 = 768x for d=384
    per_item_compression_fp16 = (dim * 2) / 2   # = d = 384x for d=384
    # Full index compression (includes centroid overhead)
    full_compression_fp32 = dense_fp32_bytes / max(rm_full_bytes, 1)
    full_compression_fp16 = dense_fp16_bytes / max(rm_full_bytes, 1)

    print(f"  Dense fp32: {dense_fp32_bytes:,} bytes ({dense_fp32_bytes/1024:.1f} KB)")
    print(f"  Dense fp16: {dense_fp16_bytes:,} bytes ({dense_fp16_bytes/1024:.1f} KB)")
    print(f"  RM full index: {rm_full_bytes:,} bytes ({rm_full_bytes/1024:.1f} KB)")
    print(f"    - Codebook (K={K}): {centroid_bytes:,} bytes ({centroid_bytes/1024:.1f} KB)")
    print(f"    - Assignments (N={N_ITEMS}): {per_item_routing_bytes:,} bytes ({per_item_routing_bytes/1024:.1f} KB)")
    print(f"  Per-item compression: {per_item_compression_fp32:.0f}x (vs fp32), {per_item_compression_fp16:.0f}x (vs fp16)")
    print(f"  Full index compression: {full_compression_fp32:.1f}x (vs fp32), {full_compression_fp16:.1f}x (vs fp16)")

    # -- Step 3: Latency benchmark --
    print(f"\n[3/4] Latency benchmark ({N_QUERIES} queries after {N_WARMUP} warmup)...")

    retriever = L1Retriever(cb, n_probes=N_PROBES, top_k=5, score_threshold=0.0)
    for iid, txt, emb in zip(item_ids, texts, embeddings):
        retriever.register_item(iid, txt, emb)

    # Warmup
    for qe in query_embs[:N_WARMUP]:
        retriever.query(qe)
        _ = qe @ embeddings.T

    # RM latency
    rm_latencies_us = []
    for qe in query_embs[N_WARMUP:]:
        t1 = time.perf_counter()
        retriever.query(qe)
        t2 = time.perf_counter()
        rm_latencies_us.append((t2 - t1) * 1e6)

    # Dense flat latency
    dense_latencies_us = []
    for qe in query_embs[N_WARMUP:]:
        t1 = time.perf_counter()
        scores = qe @ embeddings.T
        top5 = np.argsort(scores)[-5:][::-1]
        t2 = time.perf_counter()
        dense_latencies_us.append((t2 - t1) * 1e6)

    rm_lat = np.array(rm_latencies_us)
    dense_lat = np.array(dense_latencies_us)

    rm_stats = {
        "p50_us": round(float(np.percentile(rm_lat, 50)), 1),
        "p95_us": round(float(np.percentile(rm_lat, 95)), 1),
        "p99_us": round(float(np.percentile(rm_lat, 99)), 1),
        "mean_us": round(float(np.mean(rm_lat)), 1),
        "throughput_qps": round(1e6 / max(float(np.mean(rm_lat)), 1), 0),
    }
    dense_stats = {
        "p50_us": round(float(np.percentile(dense_lat, 50)), 1),
        "p95_us": round(float(np.percentile(dense_lat, 95)), 1),
        "p99_us": round(float(np.percentile(dense_lat, 99)), 1),
        "mean_us": round(float(np.mean(dense_lat)), 1),
        "throughput_qps": round(1e6 / max(float(np.mean(dense_lat)), 1), 0),
    }

    print(f"  RM:    p50={rm_stats['p50_us']:.0f}us  p95={rm_stats['p95_us']:.0f}us  p99={rm_stats['p99_us']:.0f}us  ({rm_stats['throughput_qps']:.0f} qps)")
    print(f"  Dense: p50={dense_stats['p50_us']:.0f}us  p95={dense_stats['p95_us']:.0f}us  p99={dense_stats['p99_us']:.0f}us  ({dense_stats['throughput_qps']:.0f} qps)")

    # -- Step 4: Figures --
    print(f"\n[4/4] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Fig 1: Storage comparison (bar chart, log scale) — shows both per-item and full
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = ["Dense fp32\n(N*d*4)", "Dense fp16\n(N*d*2)", "RM full\n(K*d*4 + N*2)", "RM per-item\n(N*2 only)"]
    sizes_kb = [dense_fp32_bytes / 1024, dense_fp16_bytes / 1024,
                rm_full_bytes / 1024, per_item_routing_bytes / 1024]
    colors_bar = [COLORS["dense"], COLORS["dense_light"], COLORS["rm"], COLORS["rm_light"]]
    bars = ax.bar(labels, sizes_kb, color=colors_bar, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Index Size (KB)")
    ax.set_title(f"H7: Storage Comparison (N={N_ITEMS:,}, d={dim}, K={K})")
    ax.set_yscale("log")
    for bar, sz in zip(bars, sizes_kb):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15,
                f"{sz:.0f} KB", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    # Compression annotations
    ax.annotate(f"{full_compression_fp32:.0f}x vs fp32",
                xy=(2, sizes_kb[2]), xytext=(2.5, sizes_kb[0] * 0.3),
                arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9, color="gray")
    ax.annotate(f"{per_item_compression_fp32:.0f}x vs fp32",
                xy=(3, sizes_kb[3]), xytext=(3.2, sizes_kb[3] * 5),
                arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9, color="gray")
    save_figure(fig, FIGURES_DIR, "h7_fig1_storage.png")
    print("  -> h7_fig1_storage.png")

    # Fig 2: Latency distribution (box plot)
    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(
        [rm_lat, dense_lat],
        tick_labels=["RM Routing", "Dense Flat"],
        patch_artist=True,
        widths=0.5,
        showfliers=False,
    )
    bp["boxes"][0].set_facecolor(COLORS["rm_light"])
    bp["boxes"][1].set_facecolor(COLORS["dense_light"])
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2)
    ax.set_ylabel("Latency (us)")
    ax.set_title(f"H7: Query Latency Distribution (N={N_ITEMS:,})")
    ax.grid(True, alpha=0.3, axis="y")
    ax.text(1, rm_stats["p50_us"], f"p50={rm_stats['p50_us']:.0f}us", fontsize=9, va="bottom", ha="center")
    ax.text(2, dense_stats["p50_us"], f"p50={dense_stats['p50_us']:.0f}us", fontsize=9, va="bottom", ha="center")
    save_figure(fig, FIGURES_DIR, "h7_fig2_latency.png")
    print("  -> h7_fig2_latency.png")

    # Fig 3: Throughput comparison
    fig, ax = plt.subplots(figsize=(6, 5))
    methods = ["RM Routing", "Dense Flat"]
    qps = [rm_stats["throughput_qps"], dense_stats["throughput_qps"]]
    bars = ax.bar(methods, qps, color=[COLORS["rm"], COLORS["dense"]], edgecolor="black", linewidth=0.5, width=0.5)
    for bar, q in zip(bars, qps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{q:,.0f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Throughput (queries/sec)")
    ax.set_title("H7: Throughput Comparison")
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h7_fig3_throughput.png")
    print("  -> h7_fig3_throughput.png")

    # -- Save metrics --
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H7_Storage_Latency",
        "n_items": N_ITEMS,
        "n_queries": N_QUERIES,
        "dim": dim,
        "K": K,
        "n_probes": N_PROBES,
        "storage": {
            "dense_fp32_bytes": dense_fp32_bytes,
            "dense_fp16_bytes": dense_fp16_bytes,
            "rm_full_index_bytes": rm_full_bytes,
            "rm_routing_only_bytes": per_item_routing_bytes,
            "centroid_codebook_bytes": centroid_bytes,
            "per_item_compression_vs_fp32": round(per_item_compression_fp32, 0),
            "per_item_compression_vs_fp16": round(per_item_compression_fp16, 0),
            "full_index_compression_vs_fp32": round(full_compression_fp32, 1),
            "full_index_compression_vs_fp16": round(full_compression_fp16, 1),
        },
        "latency": {
            "rm": rm_stats,
            "dense": dense_stats,
        },
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    print("\n" + "=" * 60)
    print("Storage:")
    print(f"  Dense fp32:      {dense_fp32_bytes/1024:>8.1f} KB")
    print(f"  Dense fp16:      {dense_fp16_bytes/1024:>8.1f} KB")
    print(f"  RM full index:   {rm_full_bytes/1024:>8.1f} KB  ({full_compression_fp32:.0f}x vs fp32)")
    print(f"  RM per-item:     {per_item_routing_bytes/1024:>8.1f} KB  ({per_item_compression_fp32:.0f}x vs fp32)")
    print(f"\nPer-item compression: {per_item_compression_fp32:.0f}x (fp32), {per_item_compression_fp16:.0f}x (fp16)")
    print(f"\nLatency (us):")
    print(f"  {'':>10} {'p50':>8} {'p95':>8} {'p99':>8} {'QPS':>10}")
    print(f"  {'RM':>10} {rm_stats['p50_us']:>8.0f} {rm_stats['p95_us']:>8.0f} {rm_stats['p99_us']:>8.0f} {rm_stats['throughput_qps']:>10,.0f}")
    print(f"  {'Dense':>10} {dense_stats['p50_us']:>8.0f} {dense_stats['p95_us']:>8.0f} {dense_stats['p99_us']:>8.0f} {dense_stats['throughput_qps']:>10,.0f}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    run()
