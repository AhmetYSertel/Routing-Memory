#!/usr/bin/env python3
"""H3: Score-Based Filtering — Token savings via threshold tau.

Tests:
- tau sweep: 0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8
- Per-tau: avg passages returned, token savings %, recall retention
- Optimal tau analysis (savings vs recall tradeoff)
- Pareto frontier

Data: 5K items, 500 queries (real embeddings)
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
from rm.filtering import filter_by_score

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences, generate_queries
from experiments.shared.plotting import setup_style, save_figure, COLORS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ───────────────────────────────────────────────────────────────────

N_ITEMS = 5_000
N_QUERIES = 500
TAU_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TOP_K = 50   # large pool before filtering (more low-score items)
N_PROBES_FILTER = 32  # probe many centroids to get diverse (noisy) candidate pool
AVG_TOKENS_PER_PASSAGE = 50  # estimated avg tokens per passage
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h3_filtering")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def run():
    print("=" * 60)
    print("H3: Score-Based Filtering")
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

    queries_with_gt = generate_queries(texts, N_QUERIES, seed=EXP_SEED)
    query_texts = [q for q, _ in queries_with_gt]
    query_gt_indices = [idx for _, idx in queries_with_gt]
    query_embeddings = embedder.encode_batch(query_texts)

    # Dense ground truth
    max_k = TOP_K
    dense_gts = []
    for qe in query_embeddings:
        scores = qe @ embeddings.T
        top_idx = np.argsort(scores)[-max_k:][::-1]
        dense_gts.append(list(top_idx))

    print(f"  Data ready: {time.time() - t0:.1f}s")

    # ── Step 2: Fit codebook and run retrieval ───────────────────────────────
    print(f"\n[2/4] Building codebook and running retrieval...")
    cb = Codebook(dim=embeddings.shape[1], seed=EXP_SEED)
    cb.fit(embeddings, item_ids)
    print(f"  K={cb.K}")

    # Use high n_probes to get a diverse pool with many low-score candidates
    retriever = L1Retriever(cb, n_probes=N_PROBES_FILTER, top_k=TOP_K, score_threshold=0.0)
    for iid, txt, emb in zip(item_ids, texts, embeddings):
        retriever.register_item(iid, txt, emb)

    # Pre-compute all unfiltered results
    all_results = []
    for qe in query_embeddings:
        l1_result = retriever.query(qe)
        all_results.append(l1_result.results)

    # ── Step 3: Sweep tau values ───────────────────────────────────────────────
    print(f"\n[3/4] Sweeping tau values: {TAU_VALUES}")

    id_to_idx = {f"item_{i}": i for i in range(N_ITEMS)}
    baseline_passages = TOP_K  # at tau=0, all TOP_K are returned

    tau_results = []
    for tau in TAU_VALUES:
        print(f"  tau={tau:.1f} ... ", end="", flush=True)

        passages_counts = []
        recall_at_5 = []
        recall_at_10 = []

        for qi, results in enumerate(all_results):
            filtered = filter_by_score(results, tau=tau)
            n_passed = len(filtered)
            passages_counts.append(n_passed)

            # Recall vs dense GT
            retrieved_indices = [id_to_idx[r.item_id] for r in filtered if r.item_id in id_to_idx]
            gt5 = set(dense_gts[qi][:5])
            gt10 = set(dense_gts[qi][:10])

            r5 = len(set(retrieved_indices[:5]) & gt5) / max(len(gt5), 1)
            r10 = len(set(retrieved_indices[:10]) & gt10) / max(len(gt10), 1)
            recall_at_5.append(r5)
            recall_at_10.append(r10)

        avg_passages = float(np.mean(passages_counts))
        token_savings = (1.0 - avg_passages / baseline_passages) * 100 if baseline_passages > 0 else 0
        avg_r5 = float(np.mean(recall_at_5))
        avg_r10 = float(np.mean(recall_at_10))

        result = {
            "tau": tau,
            "avg_passages": round(avg_passages, 2),
            "token_savings_pct": round(token_savings, 2),
            "recall_retention_at5": round(avg_r5, 4),
            "recall_retention_at10": round(avg_r10, 4),
            "zero_result_queries": int(sum(1 for c in passages_counts if c == 0)),
        }
        tau_results.append(result)
        print(f"avg_passages={avg_passages:.1f}  savings={token_savings:.1f}%  R@5={avg_r5:.4f}")

    # Pareto optimal points: maximize savings AND recall
    # A point is Pareto-optimal if no other point has both higher savings AND higher recall
    pareto_points = []
    for i, r in enumerate(tau_results):
        dominated = False
        for j, other in enumerate(tau_results):
            if i != j:
                if (other["token_savings_pct"] >= r["token_savings_pct"] and
                    other["recall_retention_at5"] >= r["recall_retention_at5"] and
                    (other["token_savings_pct"] > r["token_savings_pct"] or
                     other["recall_retention_at5"] > r["recall_retention_at5"])):
                    dominated = True
                    break
        if not dominated:
            pareto_points.append(r["tau"])

    # ── Step 4: Figures ──────────────────────────────────────────────────────
    print(f"\n[4/4] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    taus = [r["tau"] for r in tau_results]

    # Fig 1: Token savings vs tau
    fig, ax = plt.subplots(figsize=(8, 5))
    savings = [r["token_savings_pct"] for r in tau_results]
    ax.plot(taus, savings, "o-", color=COLORS["rm"], linewidth=2, markersize=8)
    ax.fill_between(taus, savings, alpha=0.15, color=COLORS["rm"])
    ax.set_xlabel("Score Threshold (tau)")
    ax.set_ylabel("Token Savings (%)")
    ax.set_title("H3: Token Savings vs Threshold tau")
    ax.grid(True, alpha=0.3)
    # Annotate
    for r in tau_results:
        ax.annotate(f"{r['token_savings_pct']:.0f}%",
                     (r["tau"], r["token_savings_pct"]),
                     textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    save_figure(fig, FIGURES_DIR, "h3_fig1_token_savings.png")
    print("  ->h3_fig1_token_savings.png")

    # Fig 2: Recall retention vs tau
    fig, ax = plt.subplots(figsize=(8, 5))
    r5_vals = [r["recall_retention_at5"] for r in tau_results]
    r10_vals = [r["recall_retention_at10"] for r in tau_results]
    ax.plot(taus, r5_vals, "o-", color=COLORS["rm"], linewidth=2, label="Recall@5 retention")
    ax.plot(taus, r10_vals, "s--", color=COLORS["accent1"], linewidth=1.5, label="Recall@10 retention")
    ax.set_xlabel("Score Threshold (tau)")
    ax.set_ylabel("Recall Retention")
    ax.set_title("H3: Recall Retention vs Threshold tau")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h3_fig2_recall_retention.png")
    print("  ->h3_fig2_recall_retention.png")

    # Fig 3: Pareto frontier (savings vs recall scatter)
    fig, ax = plt.subplots(figsize=(8, 5))
    savings_vals = [r["token_savings_pct"] for r in tau_results]
    recall_vals = [r["recall_retention_at5"] for r in tau_results]
    colors_list = [COLORS["accent1"] if r["tau"] in pareto_points else COLORS["rm_light"] for r in tau_results]
    sizes = [120 if r["tau"] in pareto_points else 60 for r in tau_results]

    ax.scatter(savings_vals, recall_vals, c=colors_list, s=sizes, edgecolors="black", linewidth=0.5, zorder=5)
    for r in tau_results:
        ax.annotate(f"tau={r['tau']}", (r["token_savings_pct"], r["recall_retention_at5"]),
                     textcoords="offset points", xytext=(8, 5), fontsize=9)
    # Draw Pareto frontier line
    pareto_data = [(r["token_savings_pct"], r["recall_retention_at5"]) for r in tau_results if r["tau"] in pareto_points]
    if len(pareto_data) > 1:
        pareto_data.sort()
        px, py = zip(*pareto_data)
        ax.plot(px, py, "--", color=COLORS["accent1"], alpha=0.5, linewidth=1.5, label="Pareto frontier")

    ax.set_xlabel("Token Savings (%)")
    ax.set_ylabel("Recall@5 Retention")
    ax.set_title("H3: Pareto Frontier — Savings vs Recall")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h3_fig3_pareto.png")
    print("  ->h3_fig3_pareto.png")

    # ── Save metrics ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H3_Score_Based_Filtering",
        "n_items": N_ITEMS,
        "n_queries": N_QUERIES,
        "top_k": TOP_K,
        "tau_values": TAU_VALUES,
        "tau_results": tau_results,
        "pareto_optimal_taus": pareto_points,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    # Summary table
    print("\n" + "=" * 80)
    print(f"{'tau':>6} {'Passages':>10} {'Savings%':>10} {'R@5':>8} {'R@10':>8} {'Zero':>6}")
    print("-" * 80)
    for r in tau_results:
        pareto_mark = " *" if r["tau"] in pareto_points else ""
        print(f"{r['tau']:>6.1f} {r['avg_passages']:>10.1f} {r['token_savings_pct']:>9.1f}% "
              f"{r['recall_retention_at5']:>8.4f} {r['recall_retention_at10']:>8.4f} "
              f"{r['zero_result_queries']:>6}{pareto_mark}")
    print("=" * 80)

    return metrics


if __name__ == "__main__":
    run()
