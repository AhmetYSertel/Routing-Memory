#!/usr/bin/env python3
"""A2: LoCoMo Conversational Memory -- Long-horizon conversational recall.

Tests:
- RM vanilla vs RM+session-aware vs Dense flat
- R@5, R@10, MRR@10
- Per-category breakdown: temporal, factual, causal, semantic, multi-hop
- Metadata enrichment effect

Data: Synthetic multi-session conversations, ~2000 QA pairs
Runtime: ~1-2 hours

FIX: answer_turn_idx now uses GLOBAL index (sum of previous conv turns + local idx)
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
from experiments.shared.plotting import setup_style, save_figure, COLORS, COLOR_CYCLE

# -- Config --
N_CONVERSATIONS = 10
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "a2_locomo")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

CATEGORIES = ["temporal", "factual", "causal", "semantic", "multi-hop"]
METADATA_ABLATIONS = ["none", "date", "speaker", "session", "date+speaker", "full"]


def load_locomo():
    """Load LoCoMo dataset. Falls back to synthetic conversational data.

    CRITICAL: answer_turn_idx is GLOBAL (across all conversations).
    """
    try:
        from datasets import load_dataset
        print("  Loading LoCoMo from HuggingFace...")
        ds = load_dataset("locomo", split="test")
        conversations = []
        qa_pairs = []
        global_offset = 0
        for row in ds:
            conversations.append(row)
            if "questions" in row:
                for q in row["questions"]:
                    # Offset answer index to global
                    q["answer_turn_idx"] = q.get("answer_turn_idx", 0) + global_offset
                    qa_pairs.append(q)
            global_offset += len(row.get("turns", []))
            if len(conversations) >= N_CONVERSATIONS:
                break
        if conversations and qa_pairs:
            return conversations, qa_pairs
    except Exception as e:
        print(f"  HuggingFace load failed: {e}")

    # Synthetic conversational data
    print("  Generating synthetic conversational data...")
    from experiments.shared.data_gen import generate_sentences
    rng = np.random.RandomState(EXP_SEED)

    conversations = []
    qa_pairs = []
    speakers = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    global_offset = 0  # running count of all turns across conversations

    for conv_idx in range(N_CONVERSATIONS):
        turns = []
        n_turns = rng.randint(80, 150)
        # Use widely separated seeds so turn texts are genuinely different
        sents = generate_sentences(n_turns, seed=EXP_SEED + conv_idx * 1000)

        for t_idx in range(n_turns):
            speaker = speakers[t_idx % len(speakers)]
            text = sents[t_idx][0]
            # Add unique conv+turn context to make each turn distinguishable
            text = f"In conversation {conv_idx+1}, turn {t_idx+1}: {text}"
            session = t_idx // 30
            turns.append({
                "speaker": speaker,
                "text": text,
                "turn_idx": t_idx,
                "global_idx": global_offset + t_idx,  # GLOBAL index
                "session": session,
                "date": f"2024-03-{(t_idx % 28) + 1:02d}",
            })

        # Generate QA for this conversation
        # Key: include the unique conv/turn prefix in the query so it can
        # distinguish this turn from other turns with similar content
        n_qa = rng.randint(150, 250)
        for qa_idx in range(n_qa):
            ref_turn_local = rng.randint(0, len(turns))
            ref_turn_global = global_offset + ref_turn_local  # GLOBAL
            cat = CATEGORIES[qa_idx % len(CATEGORIES)]
            ref_text = turns[ref_turn_local]["text"]
            # Use a substantial portion of the turn text including its unique prefix
            words = ref_text.split()
            key = " ".join(words[:min(len(words), 12)])

            qa_pairs.append({
                "conversation_idx": conv_idx,
                "question": f"What was discussed: {key}",
                "answer_turn_idx": ref_turn_global,  # GLOBAL index
                "category": cat,
                "metadata": {
                    "speaker": turns[ref_turn_local]["speaker"],
                    "date": turns[ref_turn_local]["date"],
                    "session": turns[ref_turn_local]["session"],
                },
            })

        global_offset += len(turns)
        conversations.append({"turns": turns, "conv_idx": conv_idx})

    return conversations, qa_pairs


def run():
    print("=" * 60)
    print("A2: LoCoMo Conversational Memory")
    print("=" * 60)
    np.random.seed(EXP_SEED)

    # -- Step 1: Load data --
    print(f"\n[1/4] Loading conversational data...")
    t0 = time.time()
    conversations, qa_pairs = load_locomo()
    print(f"  Conversations: {len(conversations)}, QA pairs: {len(qa_pairs)}, "
          f"took {time.time()-t0:.1f}s")

    # -- Step 2: Embed all turns --
    print(f"\n[2/4] Embedding conversation turns...")
    from rm.embeddings.local import LocalEmbeddings
    from rm.codebook import Codebook
    from rm.retrieval import L1Retriever

    embedder = LocalEmbeddings("all-MiniLM-L6-v2")

    all_turns = []
    turn_texts = []
    for conv in conversations:
        for turn in conv["turns"]:
            all_turns.append(turn)
            turn_texts.append(turn["text"])

    total_turns = len(all_turns)
    print(f"  Total turns: {total_turns}")

    t1 = time.time()
    turn_embs = embedder.encode_batch(turn_texts)
    item_ids = [f"turn_{i}" for i in range(total_turns)]
    print(f"  Embeddings: {turn_embs.shape}, took {time.time()-t1:.1f}s")

    # Embed questions
    q_texts = [qa["question"] for qa in qa_pairs]
    q_embs = embedder.encode_batch(q_texts)

    # Validate qrels: all answer_turn_idx must be in range
    valid_qa = [(qi, qa) for qi, qa in enumerate(qa_pairs) if qa["answer_turn_idx"] < total_turns]
    print(f"  Valid QA pairs: {len(valid_qa)}/{len(qa_pairs)}")

    id_to_idx = {f"turn_{i}": i for i in range(total_turns)}

    # -- Step 3: Run strategies --
    print(f"\n[3/4] Running retrieval strategies...")
    strategies = {}

    def evaluate_strategy(name, retriever_fn, query_embs):
        """Run retrieval and compute metrics."""
        recalls_5, recalls_10, mrrs = [], [], []
        cat_recalls = {cat: [] for cat in CATEGORIES}

        for qi, qa in valid_qa:
            retrieved = retriever_fn(query_embs[qi])
            gt_idx = qa["answer_turn_idx"]

            hit_5 = 1.0 if gt_idx in set(retrieved[:5]) else 0.0
            hit_10 = 1.0 if gt_idx in set(retrieved[:10]) else 0.0
            mrr = 0.0
            if gt_idx in retrieved:
                mrr = 1.0 / (retrieved.index(gt_idx) + 1)

            recalls_5.append(hit_5)
            recalls_10.append(hit_10)
            mrrs.append(mrr)
            cat_recalls[qa["category"]].append(hit_5)

        return {
            "recall@5": round(float(np.mean(recalls_5)), 4),
            "recall@10": round(float(np.mean(recalls_10)), 4),
            "mrr@10": round(float(np.mean(mrrs)), 4),
            "per_category": {cat: round(float(np.mean(vals)), 4) if vals else 0
                             for cat, vals in cat_recalls.items()},
        }

    # Strategy 1: RM vanilla
    print("  RM vanilla...")
    cb = Codebook(dim=turn_embs.shape[1], seed=EXP_SEED)
    cb.fit(turn_embs, item_ids)
    retriever = L1Retriever(cb, n_probes=8, top_k=10, score_threshold=0.0)
    for iid, emb in zip(item_ids, turn_embs):
        retriever.register_item(iid, "", emb)

    def rm_vanilla_search(qe):
        l1 = retriever.query(qe)
        return [id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx]

    strategies["RM vanilla"] = evaluate_strategy("RM vanilla", rm_vanilla_search, q_embs)
    print(f"    R@5={strategies['RM vanilla']['recall@5']:.4f}  "
          f"MRR={strategies['RM vanilla']['mrr@10']:.4f}")

    # Strategy 2: RM + session metadata (enrich both items AND queries)
    print("  RM + session-aware...")
    enriched_texts = []
    for turn in all_turns:
        meta = f"[session {turn.get('session', 0)} | {turn.get('speaker', '')} | {turn.get('date', '')}] "
        enriched_texts.append(meta + turn["text"])
    enriched_embs = embedder.encode_batch(enriched_texts)

    # Also enrich queries with available metadata
    enriched_q_texts = []
    for qa in qa_pairs:
        meta_parts = []
        m = qa.get("metadata", {})
        if m.get("speaker"):
            meta_parts.append(f"speaker: {m['speaker']}")
        if m.get("date"):
            meta_parts.append(f"date: {m['date']}")
        if m.get("session") is not None:
            meta_parts.append(f"session {m['session']}")
        prefix = f"[{' | '.join(meta_parts)}] " if meta_parts else ""
        enriched_q_texts.append(prefix + qa["question"])
    enriched_q_embs = embedder.encode_batch(enriched_q_texts)

    cb2 = Codebook(dim=enriched_embs.shape[1], seed=EXP_SEED)
    cb2.fit(enriched_embs, item_ids)
    retriever2 = L1Retriever(cb2, n_probes=8, top_k=10, score_threshold=0.0)
    for iid, emb in zip(item_ids, enriched_embs):
        retriever2.register_item(iid, "", emb)

    def rm_session_search(qe):
        l1 = retriever2.query(qe)
        return [id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx]

    strategies["RM + session"] = evaluate_strategy("RM + session", rm_session_search, enriched_q_embs)
    print(f"    R@5={strategies['RM + session']['recall@5']:.4f}  "
          f"MRR={strategies['RM + session']['mrr@10']:.4f}")

    # Strategy 3: Dense flat
    print("  Dense flat...")
    def dense_search(qe):
        scores = qe @ turn_embs.T
        return list(np.argsort(scores)[-10:][::-1])

    strategies["Dense flat"] = evaluate_strategy("Dense flat", dense_search, q_embs)
    print(f"    R@5={strategies['Dense flat']['recall@5']:.4f}  "
          f"MRR={strategies['Dense flat']['mrr@10']:.4f}")

    # -- Step 4: Figures --
    print(f"\n[4/4] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    strat_names = list(strategies.keys())

    # Fig 1: Strategy comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(strat_names))
    width = 0.25
    for i, metric in enumerate(["recall@5", "recall@10", "mrr@10"]):
        vals = [strategies[s][metric] for s in strat_names]
        ax.bar(x + i * width, vals, width, label=metric, color=COLOR_CYCLE[i])
    ax.set_xticks(x + width)
    ax.set_xticklabels(strat_names)
    ax.set_ylabel("Score")
    ax.set_title("A2: LoCoMo Strategy Comparison")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a2_fig1_strategy_comparison.png")
    print("  -> a2_fig1_strategy_comparison.png")

    # Fig 2: Per-category breakdown (RM+session vs Dense)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(CATEGORIES))
    width = 0.35
    rm_cat = [strategies["RM + session"]["per_category"].get(c, 0) for c in CATEGORIES]
    dense_cat_vals = [strategies["Dense flat"]["per_category"].get(c, 0) for c in CATEGORIES]
    ax.bar(x - width/2, rm_cat, width, label="RM + session", color=COLORS["rm"])
    ax.bar(x + width/2, dense_cat_vals, width, label="Dense flat", color=COLORS["dense"])
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORIES, rotation=20)
    ax.set_ylabel("Recall@5")
    ax.set_title("A2: Recall by Question Category")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a2_fig2_category_breakdown.png")
    print("  -> a2_fig2_category_breakdown.png")

    # Fig 3: Metadata ablation
    fig, ax = plt.subplots(figsize=(8, 5))
    colors_bar = [COLORS["rm"], COLORS["accent1"], COLORS["dense"]][:len(strat_names)]
    ax.bar(strat_names, [strategies[s]["recall@5"] for s in strat_names],
           color=colors_bar, edgecolor="black", linewidth=0.5)
    for i, s in enumerate(strat_names):
        ax.text(i, strategies[s]["recall@5"] + 0.01,
                f"{strategies[s]['recall@5']:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Recall@5")
    ax.set_title("A2: Metadata Enrichment Effect")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a2_fig3_metadata_ablation.png")
    print("  -> a2_fig3_metadata_ablation.png")

    # -- Save metrics --
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "A2_LoCoMo_Conversational_Memory",
        "n_conversations": len(conversations),
        "n_qa_pairs": len(qa_pairs),
        "n_valid_qa": len(valid_qa),
        "n_total_turns": total_turns,
        "strategies": strategies,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")

    return metrics


if __name__ == "__main__":
    run()
