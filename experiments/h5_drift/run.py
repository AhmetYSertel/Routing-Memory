#!/usr/bin/env python3
"""H5: Drift Detection — Online codebook adaptation under distribution shift.

Tests:
- Rolling qerr before/after domain shift
- Alarm latency (episodes after shift)
- EMA centroid update effectiveness
- Split/prune count
- Recovery: recall post-drift vs pre-drift

Data: 5K items domain A, then 5K items domain B injected mid-stream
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
from rm.drift import DriftMonitor

from experiments.shared.config import EXP_SEED
from experiments.shared.data_gen import generate_domain_sentences, generate_sentences
from experiments.shared.plotting import setup_style, save_figure, COLORS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ───────────────────────────────────────────────────────────────────

N_DOMAIN_A = 5_000
N_DOMAIN_B = 5_000
DOMAIN_A = "technology"
DOMAIN_B = "health"  # very different domain
N_QUERIES_PER_PHASE = 200
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "h5_drift")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def run():
    print("=" * 60)
    print("H5: Drift Detection")
    print("=" * 60)

    np.random.seed(EXP_SEED)

    # ── Step 1: Generate domain data ─────────────────────────────────────────
    print(f"\n[1/5] Generating domain data...")
    t0 = time.time()

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")

    # Domain A: technology
    texts_a = generate_domain_sentences(DOMAIN_A, N_DOMAIN_A, seed=EXP_SEED)
    embs_a = embedder.encode_batch(texts_a)
    ids_a = [f"a_{i}" for i in range(N_DOMAIN_A)]

    # Domain B: health (shift)
    texts_b = generate_domain_sentences(DOMAIN_B, N_DOMAIN_B, seed=EXP_SEED + 1)
    embs_b = embedder.encode_batch(texts_b)
    ids_b = [f"b_{i}" for i in range(N_DOMAIN_B)]

    # Queries from each domain
    queries_a = generate_domain_sentences(DOMAIN_A, N_QUERIES_PER_PHASE, seed=EXP_SEED + 10)
    queries_b = generate_domain_sentences(DOMAIN_B, N_QUERIES_PER_PHASE, seed=EXP_SEED + 11)
    q_embs_a = embedder.encode_batch(queries_a)
    q_embs_b = embedder.encode_batch(queries_b)

    print(f"  Domain A ({DOMAIN_A}): {N_DOMAIN_A} items")
    print(f"  Domain B ({DOMAIN_B}): {N_DOMAIN_B} items")
    print(f"  Took {time.time() - t0:.1f}s")

    # ── Step 2: Build initial codebook on domain A ───────────────────────────
    print(f"\n[2/5] Building codebook on domain A...")
    cb = Codebook(dim=embs_a.shape[1], seed=EXP_SEED)
    cb.fit(embs_a, ids_a)
    print(f"  K={cb.K}")

    retriever = L1Retriever(cb, n_probes=8, top_k=5, score_threshold=0.0)
    for iid, txt, emb in zip(ids_a, texts_a, embs_a):
        retriever.register_item(iid, txt, emb)

    drift_monitor = DriftMonitor()

    # ── Step 3: Phase 1 — query from domain A (baseline) ────────────────────
    print(f"\n[3/5] Phase 1: {N_QUERIES_PER_PHASE} queries from domain A (baseline)...")
    phase1_qerrs = []
    phase1_margins = []

    for qe in q_embs_a:
        cid, qerr = cb.encode(qe)
        margin = cb.margin(qe)
        alarm = drift_monitor.record(qerr, margin)
        cb.ema_update(cid, qe)
        phase1_qerrs.append(qerr)
        phase1_margins.append(margin)

    print(f"  Baseline qerr: mean={np.mean(phase1_qerrs):.4f}, std={np.std(phase1_qerrs):.4f}")
    print(f"  Drift status: in_drift={drift_monitor.in_drift}, alarms={len(drift_monitor.alarms)}")

    # Pre-drift recall on domain A
    pre_drift_recalls = []
    all_a_embs = embs_a
    for qe in q_embs_a[:50]:
        scores = qe @ all_a_embs.T
        gt_top5 = set(np.argsort(scores)[-5:][::-1])
        l1 = retriever.query(qe)
        id_to_idx = {f"a_{i}": i for i in range(N_DOMAIN_A)}
        retrieved = set(id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx)
        pre_drift_recalls.append(len(retrieved & gt_top5) / 5)
    pre_drift_recall = float(np.mean(pre_drift_recalls))
    print(f"  Pre-drift R@5 on domain A: {pre_drift_recall:.4f}")

    # ── Step 4: Inject domain B + Phase 2 queries ────────────────────────────
    print(f"\n[4/5] Injecting domain B and querying...")
    shift_episode = drift_monitor.episode_count

    # Add domain B items
    for iid, txt, emb in zip(ids_b, texts_b, embs_b):
        cb.add(iid, emb)
        retriever.register_item(iid, txt, emb)

    k_after_inject = cb.K
    print(f"  K after injection: {k_after_inject}")

    # Phase 2: query from domain B (shift)
    phase2_qerrs = []
    phase2_margins = []
    alarm_episodes = []
    k_trajectory = [cb.K]

    for i, qe in enumerate(q_embs_b):
        cid, qerr = cb.encode(qe)
        margin = cb.margin(qe)
        alarm = drift_monitor.record(qerr, margin)
        if alarm:
            alarm_episodes.append(shift_episode + i)
        cb.ema_update(cid, qe)
        phase2_qerrs.append(qerr)
        phase2_margins.append(margin)

        # Periodic adaptation
        if (i + 1) % 50 == 0:
            ops = cb.run_adaptation()
            k_trajectory.append(cb.K)

    # Alarm latency
    first_alarm_latency = None
    if alarm_episodes:
        first_alarm_latency = alarm_episodes[0] - shift_episode
    print(f"  Post-shift qerr: mean={np.mean(phase2_qerrs):.4f}, std={np.std(phase2_qerrs):.4f}")
    print(f"  Alarms: {len(alarm_episodes)}, first at latency={first_alarm_latency}")
    print(f"  K trajectory: {k_trajectory}")

    # ── Step 5: Recovery — recall on domain B after adaptation ───────────────
    print(f"\n[5/5] Measuring recovery...")

    # Refit codebook with all data
    all_ids = ids_a + ids_b
    all_texts = texts_a + texts_b
    all_embs = np.vstack([embs_a, embs_b])

    cb_recovery = Codebook(dim=all_embs.shape[1], seed=EXP_SEED)
    cb_recovery.fit(all_embs, all_ids)
    retriever_recovery = L1Retriever(cb_recovery, n_probes=8, top_k=5, score_threshold=0.0)
    for iid, txt, emb in zip(all_ids, all_texts, all_embs):
        retriever_recovery.register_item(iid, txt, emb)

    # Post-drift recall on domain B
    post_drift_recalls = []
    for qe in q_embs_b[:50]:
        scores = qe @ all_embs.T
        gt_top5 = set(np.argsort(scores)[-5:][::-1])
        l1 = retriever_recovery.query(qe)
        id_to_idx = {iid: i for i, iid in enumerate(all_ids)}
        retrieved = set(id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx)
        post_drift_recalls.append(len(retrieved & gt_top5) / 5)
    post_drift_recall = float(np.mean(post_drift_recalls))
    print(f"  Post-drift R@5 (after refit): {post_drift_recall:.4f}")

    # Figures
    print(f"\n  Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    all_qerrs = phase1_qerrs + phase2_qerrs
    episodes = list(range(len(all_qerrs)))

    # Fig 1: Rolling qerr over time
    fig, ax = plt.subplots(figsize=(10, 5))
    window = 20
    rolling_qerr = []
    for i in range(len(all_qerrs)):
        start = max(0, i - window + 1)
        rolling_qerr.append(np.mean(all_qerrs[start:i + 1]))

    ax.plot(episodes, rolling_qerr, color=COLORS["rm"], linewidth=1.5, label="Rolling qerr (w=20)")
    ax.axvline(x=len(phase1_qerrs), color=COLORS["dense"], linestyle="--", linewidth=2,
               label=f"Domain shift (ep {len(phase1_qerrs)})")
    if alarm_episodes:
        for ae in alarm_episodes[:3]:  # show first 3
            ax.axvline(x=ae, color=COLORS["accent2"], linestyle=":", alpha=0.7)
        ax.axvline(x=alarm_episodes[0], color=COLORS["accent2"], linestyle=":", linewidth=1.5,
                   label=f"First alarm (latency={first_alarm_latency})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Quantization Error (qerr)")
    ax.set_title("H5: Rolling qerr — Distribution Shift Detection")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h5_fig1_rolling_qerr.png")
    print("  ->h5_fig1_rolling_qerr.png")

    # Fig 2: K over time (splits)
    fig, ax = plt.subplots(figsize=(8, 4))
    k_episodes = [0] + [len(phase1_qerrs) + (i + 1) * 50 for i in range(len(k_trajectory) - 1)]
    ax.step(k_episodes, k_trajectory, where="post", color=COLORS["rm"], linewidth=2)
    ax.axvline(x=len(phase1_qerrs), color=COLORS["dense"], linestyle="--", linewidth=2, label="Domain shift")
    ax.set_xlabel("Episode")
    ax.set_ylabel("K (centroids)")
    ax.set_title("H5: Codebook Size Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, FIGURES_DIR, "h5_fig2_k_over_time.png")
    print("  ->h5_fig2_k_over_time.png")

    # Fig 3: Recall recovery
    fig, ax = plt.subplots(figsize=(6, 5))
    phases = ["Pre-drift\n(Domain A)", "Post-drift\n(After refit)"]
    recalls_bar = [pre_drift_recall, post_drift_recall]
    colors_bar = [COLORS["rm"], COLORS["accent1"]]
    bars = ax.bar(phases, recalls_bar, color=colors_bar, edgecolor="black", linewidth=0.5, width=0.5)
    for bar, val in zip(bars, recalls_bar):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Recall@5")
    ax.set_title("H5: Recall Recovery After Drift")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "h5_fig3_recall_recovery.png")
    print("  ->h5_fig3_recall_recovery.png")

    # ── Save metrics ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "H5_Drift_Detection",
        "domain_a": DOMAIN_A,
        "domain_b": DOMAIN_B,
        "n_domain_a": N_DOMAIN_A,
        "n_domain_b": N_DOMAIN_B,
        "n_queries_per_phase": N_QUERIES_PER_PHASE,
        "phase1": {
            "mean_qerr": round(float(np.mean(phase1_qerrs)), 4),
            "std_qerr": round(float(np.std(phase1_qerrs)), 4),
            "recall_at5": round(pre_drift_recall, 4),
        },
        "phase2": {
            "mean_qerr": round(float(np.mean(phase2_qerrs)), 4),
            "std_qerr": round(float(np.std(phase2_qerrs)), 4),
            "alarm_count": len(alarm_episodes),
            "first_alarm_latency": first_alarm_latency,
        },
        "recovery": {
            "recall_at5_post_refit": round(post_drift_recall, 4),
            "k_after_inject": k_after_inject,
            "k_trajectory": k_trajectory,
        },
        "drift_stats": drift_monitor.get_stats(),
        "seed": EXP_SEED,
    }
    # Convert any non-serializable
    bq = metrics["drift_stats"]["baseline_qerr"]
    metrics["drift_stats"]["baseline_qerr"] = float(bq) if bq is not None else None

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    print("\n" + "=" * 60)
    print(f"Pre-drift  qerr: {metrics['phase1']['mean_qerr']:.4f} +/-{metrics['phase1']['std_qerr']:.4f}")
    print(f"Post-shift qerr: {metrics['phase2']['mean_qerr']:.4f} +/-{metrics['phase2']['std_qerr']:.4f}")
    print(f"Alarm latency:   {first_alarm_latency} episodes")
    print(f"Pre-drift  R@5:  {pre_drift_recall:.4f}")
    print(f"Post-refit R@5:  {post_drift_recall:.4f}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    run()
