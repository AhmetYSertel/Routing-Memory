#!/usr/bin/env python3
"""H2: Retrieval Quality — Multi-probe retrieval accuracy at small scale.

Tests:
- Probe depth sweep: n=1, 2, 4, 8, 16, 32
- Per-n: Recall@1, @5, @10, @20
- Purity vs recall tradeoff
- Baseline: brute-force dense flat

Data: 5K items, 500 queries (real embeddings, d=384)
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
from rm.retrieval import L1Retriever, RetrievalResult

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences, generate_queries
from experiments.shared.plotting import setup_style, save_figure, COLORS, COLOR_CYCLE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ───────────────────────────────────────────────────────────────────

N_ITEMS = 5_000
N_QUERIES = 500
PROBE_DEPTHS = [1, 2, 4, 8, 16, 32]
RECALL_KS = [1, 5, 10, 20]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h2_retrieval")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def dense_flat_search(query_emb: np.ndarray, all_embs: np.ndarray, top_k: int) -> list:
    """Brute-force dense flat search (ground truth)."""
    scores = query_emb @ all_embs.T
    top_idx = np.argsort(scores)[-top_k:][::-1]
    return list(top_idx)


def compute_recall(retrieved_ids: list, ground_truth_ids: list, k: int) -> float:
    """Recall@k: fraction of top-k ground truth found in retrieved."""
    gt_set = set(ground_truth_ids[:k])
    ret_set = set(retrieved_ids[:k])
    if not gt_set:
        return 0.0
    return len(gt_set & ret_set) / len(gt_set)


def compute_purity(retrieved_items: list, query_emb: np.ndarray,
                   all_embs: np.ndarray, item_ids: list) -> float:
    """Purity: fraction of retrieved items that are in the correct centroid."""
    if not retrieved_items:
        return 0.0
    # Get ground truth top items
    scores = query_emb @ all_embs.T
    gt_top = set(np.argsort(scores)[-len(retrieved_items):][::-1])
    ret_indices = []
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    for r in retrieved_items:
        if r in id_to_idx:
            ret_indices.append(id_to_idx[r])
    return len(set(ret_indices) & gt_top) / max(len(ret_indices), 1)


def run():
    print("=" * 60)
    print("H2: Retrieval Quality (Small Scale)")
    print("=" * 60)

    np.random.seed(EXP_SEED)

    # ── Step 1: Generate data ────────────────────────────────────────────────
    print(f"\n[1/4] Generating {N_ITEMS} items and {N_QUERIES} queries...")
    t0 = time.time()
    sentences_with_cats = generate_sentences(N_ITEMS, seed=EXP_SEED)
    texts = [s for s, _ in sentences_with_cats]

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")
    embeddings = embedder.encode_batch(texts)
    item_ids = [f"item_{i}" for i in range(N_ITEMS)]
    print(f"  Items embedded: {embeddings.shape}, took {time.time() - t0:.1f}s")

    # Generate queries: paraphrase-style queries with known ground truth
    queries_with_gt = generate_queries(texts, N_QUERIES, seed=EXP_SEED)
    query_texts = [q for q, _ in queries_with_gt]
    query_gt_indices = [idx for _, idx in queries_with_gt]

    print(f"  Encoding {len(query_texts)} queries...")
    query_embeddings = embedder.encode_batch(query_texts)

    # Dense ground truth for each query
    print("  Computing dense flat ground truth...")
    max_k = max(RECALL_KS)
    dense_gts = []
    for qe in query_embeddings:
        dense_gts.append(dense_flat_search(qe, embeddings, max_k))

    print(f"  Total prep time: {time.time() - t0:.1f}s")

    # ── Step 2: Sweep probe depths ───────────────────────────────────────────
    print(f"\n[2/4] Sweeping probe depths: {PROBE_DEPTHS}")

    # Fit one codebook (adaptive K)
    cb = Codebook(dim=embeddings.shape[1], seed=EXP_SEED)
    cb.fit(embeddings, item_ids)
    print(f"  Codebook: K={cb.K}")

    probe_results = []
    for n_probes in PROBE_DEPTHS:
        print(f"  n_probes={n_probes:>3d} ... ", end="", flush=True)
        t1 = time.time()

        retriever = L1Retriever(cb, n_probes=n_probes, top_k=max_k, score_threshold=0.0)
        for iid, txt, emb in zip(item_ids, texts, embeddings):
            retriever.register_item(iid, txt, emb)

        recall_at = {k: [] for k in RECALL_KS}
        purities = []

        for qi, qe in enumerate(query_embeddings):
            l1_result = retriever.query(qe)
            retrieved_ids_str = [r.item_id for r in l1_result.results]

            # Map to indices for recall computation
            id_to_idx = {f"item_{i}": i for i in range(N_ITEMS)}
            retrieved_indices = [id_to_idx[rid] for rid in retrieved_ids_str if rid in id_to_idx]

            gt_indices = dense_gts[qi]

            for k in RECALL_KS:
                r = compute_recall(retrieved_indices, gt_indices, k)
                recall_at[k].append(r)

            purity = compute_purity(retrieved_ids_str, qe, embeddings, item_ids)
            purities.append(purity)

        elapsed = time.time() - t1
        result = {
            "n_probes": n_probes,
            "K": cb.K,
        }
        for k in RECALL_KS:
            result[f"recall@{k}"] = round(float(np.mean(recall_at[k])), 4)
        result["purity"] = round(float(np.mean(purities)), 4)
        result["time_s"] = round(elapsed, 2)

        probe_results.append(result)
        r5 = result["recall@5"]
        print(f"R@5={r5:.4f}  purity={result['purity']:.4f}  ({elapsed:.1f}s)")

    # ── Step 3: Dense baseline ───────────────────────────────────────────────
    print(f"\n[3/4] Dense flat baseline...")
    dense_baseline = {}
    for k in RECALL_KS:
        dense_baseline[f"recall@{k}"] = 1.0  # by definition, dense flat = ground truth
    dense_baseline["purity"] = 1.0

    # Reranking gap: how much recall is lost at each probe depth
    reranking_gap = []
    for pr in probe_results:
        gap = {
            "n_probes": pr["n_probes"],
        }
        for k in RECALL_KS:
            gap[f"gap@{k}"] = round(1.0 - pr[f"recall@{k}"], 4)
        reranking_gap.append(gap)

    # ── Step 4: Figures ──────────────────────────────────────────────────────
    print(f"\n[4/4] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    probes = [r["n_probes"] for r in probe_results]

    # Fig 1: Recall@5 vs probe depth + purity overlay
    fig, ax1 = plt.subplots(figsize=(8, 5))
    r5_vals = [r["recall@5"] for r in probe_results]
    purities = [r["purity"] for r in probe_results]

    ax1.plot(probes, r5_vals, "o-", color=COLORS["rm"], linewidth=2, markersize=8, label="Recall@5 (RM)")
    ax1.axhline(y=1.0, color=COLORS["dense"], linestyle="--", linewidth=1.5, alpha=0.7, label="Dense Flat (R@5=1.0)")
    ax1.set_xlabel("Probe Depth (n)")
    ax1.set_ylabel("Recall@5", color=COLORS["rm"])
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(probes)
    ax1.set_xticklabels([str(p) for p in probes])
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(axis="y", labelcolor=COLORS["rm"])

    ax2 = ax1.twinx()
    ax2.plot(probes, purities, "s--", color=COLORS["accent1"], linewidth=1.5, markersize=6, label="Purity")
    ax2.set_ylabel("Purity", color=COLORS["accent1"])
    ax2.tick_params(axis="y", labelcolor=COLORS["accent1"])
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    ax1.set_title("H2: Recall@5 vs Probe Depth")
    ax1.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h2_fig1_recall_vs_probes.png")
    print("  ->h2_fig1_recall_vs_probes.png")

    # Fig 2: Reranking gap (shaded area)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, k in enumerate(RECALL_KS):
        rk_vals = [r[f"recall@{k}"] for r in probe_results]
        ax.fill_between(probes, rk_vals, 1.0, alpha=0.1)
        ax.plot(probes, rk_vals, "o-", linewidth=1.5, label=f"Recall@{k}", color=COLOR_CYCLE[i])

    ax.set_xlabel("Probe Depth (n)")
    ax.set_ylabel("Recall")
    ax.set_xscale("log", base=2)
    ax.set_xticks(probes)
    ax.set_xticklabels([str(p) for p in probes])
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("H2: Recall@K vs Probe Depth (gap to dense = shaded)")
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h2_fig2_reranking_gap.png")
    print("  ->h2_fig2_reranking_gap.png")

    # Fig 3: All recall@k as grouped bar
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(probes))
    width = 0.18
    for i, k in enumerate(RECALL_KS):
        vals = [r[f"recall@{k}"] for r in probe_results]
        bars = ax.bar(x + i * width, vals, width, label=f"R@{k}", color=COLOR_CYCLE[i])
    ax.set_xticks(x + width * (len(RECALL_KS) - 1) / 2)
    ax.set_xticklabels([f"n={p}" for p in probes])
    ax.set_ylabel("Recall")
    ax.set_title("H2: Recall@K by Probe Depth")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h2_fig3_recall_grouped_bar.png")
    print("  ->h2_fig3_recall_grouped_bar.png")

    # ── Save metrics ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H2_Retrieval_Quality",
        "n_items": N_ITEMS,
        "n_queries": N_QUERIES,
        "K": cb.K,
        "probe_depths": PROBE_DEPTHS,
        "recall_ks": RECALL_KS,
        "probe_results": probe_results,
        "dense_baseline": dense_baseline,
        "reranking_gap": reranking_gap,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    # Summary table
    print("\n" + "=" * 80)
    print(f"{'Probes':>8} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'R@20':>8} {'Purity':>8}")
    print("-" * 80)
    for r in probe_results:
        print(f"{r['n_probes']:>8} {r['recall@1']:>8.4f} {r['recall@5']:>8.4f} "
              f"{r['recall@10']:>8.4f} {r['recall@20']:>8.4f} {r['purity']:>8.4f}")
    print(f"{'Dense':>8} {'1.0000':>8} {'1.0000':>8} {'1.0000':>8} {'1.0000':>8} {'1.0000':>8}")
    print("=" * 80)

    return metrics


if __name__ == "__main__":
    run()
