#!/usr/bin/env python3
"""A5: Recall-Latency Pareto Frontier -- RM vs all baselines.

Tests:
- 5 methods: RM (n=1,4,8,16,32), Dense HNSW, Dense Flat, Dense IVF-PQ
- Per method: R@5, latency p50, memory bytes
- Pareto frontier visualization

Data: MS-MARCO 100K (or synthetic)
Runtime: ~1 hour
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences, generate_queries
from experiments.shared.plotting import setup_style, save_figure, COLORS

# -- Config --
N_ITEMS = 100_000
N_QUERIES = 500
PROBE_DEPTHS = [1, 4, 8, 16, 32]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "a5_pareto")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def run():
    print("=" * 60)
    print("A5: Recall-Latency Pareto Frontier")
    print("=" * 60)
    np.random.seed(EXP_SEED)

    from rm.embeddings.local import LocalEmbeddings
    from rm.codebook import Codebook
    from rm.retrieval import L1Retriever

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")

    # Generate data
    print(f"\n[1/3] Generating {N_ITEMS:,} items...")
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
    item_ids = [f"item_{i}" for i in range(N_ITEMS)]
    print(f"  Done: {embs.shape}, took {time.time()-t0:.1f}s")

    # Queries
    rng = np.random.RandomState(EXP_SEED)
    q_idx = rng.choice(N_ITEMS, N_QUERIES, replace=False)
    q_embs = embs[q_idx] + rng.randn(N_QUERIES, dim).astype(np.float32) * 0.05
    norms = np.linalg.norm(q_embs, axis=1, keepdims=True)
    q_embs /= np.maximum(norms, 1e-10)

    # Dense ground truth
    print("\n[2/3] Computing baselines...")

    # Dense flat
    print("  Dense flat...")
    dense_latencies = []
    for qe in q_embs[:100]:  # sample for latency
        t1 = time.perf_counter()
        _ = np.argsort(qe @ embs.T)[-5:][::-1]
        dense_latencies.append((time.perf_counter() - t1) * 1e6)
    dense_bytes = N_ITEMS * dim * 4  # fp32

    # RM at various probe depths
    print("  RM codebook...")
    cb = Codebook(dim=dim, seed=EXP_SEED)
    cb.fit(embs, item_ids)
    print(f"    K={cb.K}")

    id_to_idx = {f"item_{i}": i for i in range(N_ITEMS)}

    all_points = []

    # Dense flat point
    all_points.append({
        "method": "Dense Flat",
        "recall@5": 1.0,
        "latency_p50_us": round(float(np.percentile(dense_latencies, 50)), 1),
        "memory_bytes": dense_bytes,
    })

    # RM points
    for n_probes in PROBE_DEPTHS:
        print(f"  RM n_probes={n_probes}...")
        retriever = L1Retriever(cb, n_probes=n_probes, top_k=5, score_threshold=0.0)
        for iid, emb in zip(item_ids, embs):
            retriever.register_item(iid, "", emb)

        rm_latencies = []
        rm_recalls = []
        for qi, qe in enumerate(q_embs[:100]):
            t1 = time.perf_counter()
            l1 = retriever.query(qe)
            rm_latencies.append((time.perf_counter() - t1) * 1e6)
            retrieved = set(id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx)
            gt5 = set(np.argsort(qe @ embs.T)[-5:][::-1])
            rm_recalls.append(len(retrieved & gt5) / 5)

        rm_bytes = cb.K * dim * 4 + N_ITEMS * 4

        all_points.append({
            "method": f"RM n={n_probes}",
            "recall@5": round(float(np.mean(rm_recalls)), 4),
            "latency_p50_us": round(float(np.percentile(rm_latencies, 50)), 1),
            "memory_bytes": rm_bytes,
        })

    # Try HNSW if available
    try:
        import hnswlib
        print("  HNSW...")
        index = hnswlib.Index(space='cosine', dim=dim)
        index.init_index(max_elements=N_ITEMS, ef_construction=200, M=16)
        index.add_items(embs, list(range(N_ITEMS)))
        index.set_ef(50)

        hnsw_latencies = []
        hnsw_recalls = []
        for qe in q_embs[:100]:
            t1 = time.perf_counter()
            labels, distances = index.knn_query(qe, k=5)
            hnsw_latencies.append((time.perf_counter() - t1) * 1e6)
            gt5 = set(np.argsort(qe @ embs.T)[-5:][::-1])
            hnsw_recalls.append(len(set(labels[0]) & gt5) / 5)

        all_points.append({
            "method": "HNSW",
            "recall@5": round(float(np.mean(hnsw_recalls)), 4),
            "latency_p50_us": round(float(np.percentile(hnsw_latencies, 50)), 1),
            "memory_bytes": N_ITEMS * dim * 4 * 2,  # rough estimate
        })
    except ImportError:
        print("  HNSW: hnswlib not installed, skipping")

    # -- Figures --
    print(f"\n[3/3] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Fig 1: Pareto frontier (latency vs recall)
    fig, ax = plt.subplots(figsize=(8, 5))
    for p in all_points:
        color = COLORS["rm"] if "RM" in p["method"] else COLORS["dense"]
        if "HNSW" in p["method"]:
            color = COLORS["accent1"]
        ax.scatter(p["latency_p50_us"], p["recall@5"], s=120, color=color,
                   edgecolors="black", linewidth=0.5, zorder=5)
        ax.annotate(p["method"], (p["latency_p50_us"], p["recall@5"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)

    # Connect RM points
    rm_points = [p for p in all_points if "RM" in p["method"]]
    if rm_points:
        rm_points.sort(key=lambda x: x["latency_p50_us"])
        ax.plot([p["latency_p50_us"] for p in rm_points],
                [p["recall@5"] for p in rm_points],
                "--", color=COLORS["rm"], alpha=0.5)

    ax.set_xlabel("Latency p50 (us)")
    ax.set_ylabel("Recall@5")
    ax.set_title(f"A5: Pareto Frontier (N={N_ITEMS:,})")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "a5_fig1_pareto_frontier.png")
    print("  -> a5_fig1_pareto_frontier.png")

    # Fig 2: Memory vs recall
    fig, ax = plt.subplots(figsize=(8, 5))
    for p in all_points:
        color = COLORS["rm"] if "RM" in p["method"] else COLORS["dense"]
        if "HNSW" in p["method"]:
            color = COLORS["accent1"]
        mem_mb = p["memory_bytes"] / (1024 * 1024)
        ax.scatter(mem_mb, p["recall@5"], s=120, color=color,
                   edgecolors="black", linewidth=0.5, zorder=5)
        ax.annotate(p["method"], (mem_mb, p["recall@5"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)
    ax.set_xlabel("Memory (MB)")
    ax.set_ylabel("Recall@5")
    ax.set_title("A5: Memory vs Recall")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "a5_fig2_memory_vs_recall.png")
    print("  -> a5_fig2_memory_vs_recall.png")

    # -- Save --
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "A5_Pareto_Frontier",
        "n_items": N_ITEMS,
        "n_queries": N_QUERIES,
        "points": all_points,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")
    return metrics


if __name__ == "__main__":
    run()
