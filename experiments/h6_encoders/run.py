#!/usr/bin/env python3
"""H6: Multi-Encoder Robustness — RM recall ratio across encoders.

Tests:
- 5 sentence-transformer encoders
- Per encoder: RM R@5, Dense R@5, ratio
- Encoder spread analysis

Data: 5K items, 500 queries
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rm.codebook import Codebook
from rm.retrieval import L1Retriever

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_sentences, generate_queries
from experiments.shared.plotting import setup_style, save_figure, COLORS, COLOR_CYCLE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ───────────────────────────────────────────────────────────────────

N_ITEMS = 5_000
N_QUERIES = 500
N_PROBES = 8

ENCODERS = [
    ("all-MiniLM-L6-v2", 384),
    ("all-mpnet-base-v2", 768),
    ("paraphrase-MiniLM-L6-v2", 384),
    ("multi-qa-MiniLM-L6-cos-v1", 384),
    ("all-distilroberta-v1", 768),
]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h6_encoders")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def run():
    print("=" * 60)
    print("H6: Multi-Encoder Robustness")
    print("=" * 60)

    np.random.seed(EXP_SEED)

    # ── Step 1: Generate text data (shared across encoders) ──────────────────
    print(f"\n[1/3] Generating {N_ITEMS} texts...")
    sentences_with_cats = generate_sentences(N_ITEMS, seed=EXP_SEED)
    texts = [s for s, _ in sentences_with_cats]
    item_ids = [f"item_{i}" for i in range(N_ITEMS)]

    queries_with_gt = generate_queries(texts, N_QUERIES, seed=EXP_SEED)
    query_texts = [q for q, _ in queries_with_gt]

    # ── Step 2: Run per encoder ──────────────────────────────────────────────
    print(f"\n[2/3] Running {len(ENCODERS)} encoders...")

    encoder_results = []
    for enc_name, expected_dim in ENCODERS:
        print(f"\n  === {enc_name} (d={expected_dim}) ===")
        t0 = time.time()

        # Embed
        from rm.embeddings.local import LocalEmbeddings
        # Reset singleton for each encoder
        import rm.embeddings.local as _local_mod
        _local_mod._model_instance = None

        embedder = LocalEmbeddings(enc_name)
        try:
            embs = embedder.encode_batch(texts)
            dim = embs.shape[1]
            q_embs = embedder.encode_batch(query_texts)
        except Exception as e:
            print(f"  [FAIL] Failed: {e}")
            encoder_results.append({
                "encoder": enc_name, "dim": expected_dim, "status": "failed", "error": str(e),
            })
            continue

        print(f"  Embedded: {embs.shape}, queries: {q_embs.shape} ({time.time() - t0:.1f}s)")

        # Dense ground truth
        dense_recalls = []
        rm_recalls = []

        # Build RM codebook
        cb = Codebook(dim=dim, seed=EXP_SEED)
        cb.fit(embs, item_ids)
        retriever = L1Retriever(cb, n_probes=N_PROBES, top_k=20, score_threshold=0.0)
        for iid, txt, emb in zip(item_ids, texts, embs):
            retriever.register_item(iid, txt, emb)

        id_to_idx = {f"item_{i}": i for i in range(N_ITEMS)}

        for qi, qe in enumerate(q_embs):
            # Dense flat
            scores = qe @ embs.T
            gt_top5 = set(np.argsort(scores)[-5:][::-1])
            dense_recalls.append(1.0)  # dense flat is ground truth by definition

            # RM
            l1 = retriever.query(qe)
            ret_idx = [id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx]
            rm_r5 = len(set(ret_idx[:5]) & gt_top5) / 5
            rm_recalls.append(rm_r5)

        rm_r5_mean = float(np.mean(rm_recalls))
        dense_r5_mean = 1.0
        ratio = rm_r5_mean / dense_r5_mean

        result = {
            "encoder": enc_name,
            "dim": dim,
            "K": cb.K,
            "rm_recall_at5": round(rm_r5_mean, 4),
            "dense_recall_at5": round(dense_r5_mean, 4),
            "ratio": round(ratio, 4),
            "status": "ok",
            "time_s": round(time.time() - t0, 1),
        }
        encoder_results.append(result)
        print(f"  RM R@5={rm_r5_mean:.4f}  Ratio={ratio:.4f}  K={cb.K}")

    # Reset singleton back to default
    import rm.embeddings.local as _local_mod
    _local_mod._model_instance = None

    # ── Step 3: Figures ──────────────────────────────────────────────────────
    print(f"\n[3/3] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    ok_results = [r for r in encoder_results if r.get("status") == "ok"]
    enc_labels = [r["encoder"].replace("all-", "").replace("paraphrase-", "para-") for r in ok_results]

    # Fig 1: RM vs Dense recall per encoder (grouped bar)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ok_results))
    width = 0.35
    rm_vals = [r["rm_recall_at5"] for r in ok_results]
    dense_vals = [r["dense_recall_at5"] for r in ok_results]
    ax.bar(x - width / 2, rm_vals, width, label="RM R@5", color=COLORS["rm"])
    ax.bar(x + width / 2, dense_vals, width, label="Dense R@5", color=COLORS["dense"])
    ax.set_xticks(x)
    ax.set_xticklabels(enc_labels, rotation=20, ha="right")
    ax.set_ylabel("Recall@5")
    ax.set_title("H6: RM vs Dense Recall by Encoder")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h6_fig1_rm_vs_dense.png")
    print("  ->h6_fig1_rm_vs_dense.png")

    # Fig 2: Ratio per encoder (bar chart with % labels)
    fig, ax = plt.subplots(figsize=(10, 5))
    ratios = [r["ratio"] for r in ok_results]
    bars = ax.bar(x, ratios, color=COLORS["accent1"], edgecolor="black", linewidth=0.5)
    ax.axhline(y=1.0, color=COLORS["dense"], linestyle="--", linewidth=1.5, alpha=0.7, label="Dense baseline")
    for bar, ratio in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{ratio*100:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(enc_labels, rotation=20, ha="right")
    ax.set_ylabel("RM / Dense Ratio")
    ax.set_title("H6: RM Recall Retention Ratio by Encoder")
    ax.legend()
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h6_fig2_ratio_per_encoder.png")
    print("  ->h6_fig2_ratio_per_encoder.png")

    # Encoder spread
    if ratios:
        spread = max(ratios) - min(ratios)
    else:
        spread = 0.0

    # ── Save metrics ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H6_Multi_Encoder_Robustness",
        "n_items": N_ITEMS,
        "n_queries": N_QUERIES,
        "n_probes": N_PROBES,
        "encoder_results": encoder_results,
        "encoder_spread": round(spread, 4),
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    # Summary table
    print("\n" + "=" * 80)
    print(f"{'Encoder':>30} {'d':>5} {'K':>5} {'RM R@5':>8} {'Ratio':>8}")
    print("-" * 80)
    for r in ok_results:
        print(f"{r['encoder']:>30} {r['dim']:>5} {r['K']:>5} {r['rm_recall_at5']:>8.4f} {r['ratio']:>8.4f}")
    print(f"\n  Encoder spread (max-min ratio): {spread:.4f}")
    print("=" * 80)

    return metrics


if __name__ == "__main__":
    run()
