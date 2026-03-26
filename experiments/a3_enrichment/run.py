#!/usr/bin/env python3
"""A3: Enrichment Generalization -- Enrichment benefit across encoders.

Tests:
- Per encoder: RM enriched, Dense enriched, delta_RM, delta_Dense
- Enrichment benefit comparison

FIX: Use hard retrieval scenario where many items share similar base text
but differ by category. Category-enrichment helps disambiguate.

Data: 3K items with deliberate cross-category ambiguity, 3 encoders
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
from experiments.shared.plotting import setup_style, save_figure, COLORS, COLOR_CYCLE

# -- Config --
ENCODERS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-MiniLM-L6-v2",
]
N_BASE_ITEMS = 500     # base items
N_CATEGORIES = 6       # each base item duplicated across categories
N_QUERIES = 300
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "a3_enrichment")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# Categories that create genuine ambiguity
CATEGORIES = ["technology", "science", "business", "health", "education", "sports"]


def generate_ambiguous_corpus(n_base: int, categories: list, seed: int, n_queries: int = 300):
    """Generate corpus where the SAME base sentence appears in multiple categories.

    This forces enrichment to matter: without category prefix, retrieval
    can't distinguish "growth in technology sector" from "growth in health sector".
    """
    rng = np.random.RandomState(seed)

    base_templates = [
        "The recent {adj} developments in {topic} show significant progress",
        "Experts predict {adj} growth in the {topic} sector this year",
        "A new {adj} study reveals important findings about {topic}",
        "The {adj} approach to {topic} has gained widespread attention",
        "Researchers have made {adj} breakthroughs in {topic} applications",
        "The impact of {adj} changes on {topic} cannot be understated",
        "Leading organizations are adopting {adj} strategies for {topic}",
        "A {adj} analysis of {topic} trends reveals surprising patterns",
        "The {adj} transformation of {topic} practices continues to evolve",
        "New {adj} evidence supports the importance of {topic} innovation",
    ]

    adjs = ["remarkable", "significant", "notable", "groundbreaking", "promising",
            "innovative", "comprehensive", "emerging", "strategic", "unprecedented"]

    topics = ["data analysis", "process optimization", "resource management",
              "performance metrics", "quality assurance", "risk assessment",
              "development methodology", "sustainability practices",
              "collaboration frameworks", "decision-making processes"]

    texts_plain = []
    texts_enriched = []
    item_categories = []  # which category each item belongs to
    item_base_ids = []    # which base item each is derived from

    for base_idx in range(n_base):
        template = base_templates[base_idx % len(base_templates)]
        adj = adjs[base_idx % len(adjs)]
        topic = topics[base_idx % len(topics)]
        base_text = template.format(adj=adj, topic=topic)

        # Create one version per category
        for cat_idx, cat in enumerate(categories):
            texts_plain.append(base_text)
            texts_enriched.append(f"[{cat}] {base_text}")
            item_categories.append(cat)
            item_base_ids.append(base_idx)

    n_items = len(texts_plain)

    # Generate queries: query asks for specific category + base content
    queries_plain = []
    queries_enriched = []
    gt_indices = []  # ground truth item index

    for q_idx in range(n_queries):
        # Pick a random item as target
        target_idx = rng.randint(0, n_items)
        target_cat = item_categories[target_idx]
        target_base = item_base_ids[target_idx]
        target_text = texts_plain[target_idx]

        # Query without category (ambiguous)
        words = target_text.split()
        key = " ".join(words[2:min(8, len(words))])
        queries_plain.append(f"Find information about {key}")

        # Query WITH category (should help)
        queries_enriched.append(f"[{target_cat}] Find information about {key}")

        gt_indices.append(target_idx)

    return {
        "texts_plain": texts_plain,
        "texts_enriched": texts_enriched,
        "categories": item_categories,
        "base_ids": item_base_ids,
        "queries_plain": queries_plain,
        "queries_enriched": queries_enriched,
        "gt_indices": gt_indices,
        "n_items": n_items,
        "n_categories": len(categories),
        "n_base": n_base,
    }


def run():
    print("=" * 60)
    print("A3: Enrichment Generalization")
    print("=" * 60)
    np.random.seed(EXP_SEED)

    # Generate ambiguous corpus
    print(f"\n[1/3] Generating ambiguous corpus...")
    data = generate_ambiguous_corpus(N_BASE_ITEMS, CATEGORIES, EXP_SEED, n_queries=N_QUERIES)
    n_items = data["n_items"]
    print(f"  {n_items} items ({data['n_base']} base x {data['n_categories']} categories)")
    print(f"  {N_QUERIES} queries")

    item_ids = [f"item_{i}" for i in range(n_items)]
    id_to_idx = {f"item_{i}": i for i in range(n_items)}

    # Run per encoder
    print(f"\n[2/3] Running {len(ENCODERS)} encoders...")
    from rm.codebook import Codebook
    from rm.retrieval import L1Retriever

    encoder_results = []

    for enc_name in ENCODERS:
        print(f"\n  === {enc_name} ===")
        import rm.embeddings.local as _local_mod
        _local_mod._model_instance = None
        from rm.embeddings.local import LocalEmbeddings
        embedder = LocalEmbeddings(enc_name)

        # Embed all 4 variants: items plain/enriched, queries plain/enriched
        embs_plain = embedder.encode_batch(data["texts_plain"])
        embs_enriched = embedder.encode_batch(data["texts_enriched"])
        q_embs_plain = embedder.encode_batch(data["queries_plain"])
        q_embs_enriched = embedder.encode_batch(data["queries_enriched"])
        dim = embs_plain.shape[1]

        # Dense plain: plain queries vs plain items
        dense_plain_hits = []
        for qi in range(N_QUERIES):
            scores = q_embs_plain[qi] @ embs_plain.T
            top5 = set(np.argsort(scores)[-5:][::-1])
            dense_plain_hits.append(1.0 if data["gt_indices"][qi] in top5 else 0.0)

        # Dense enriched: enriched queries vs enriched items
        dense_enriched_hits = []
        for qi in range(N_QUERIES):
            scores = q_embs_enriched[qi] @ embs_enriched.T
            top5 = set(np.argsort(scores)[-5:][::-1])
            dense_enriched_hits.append(1.0 if data["gt_indices"][qi] in top5 else 0.0)

        # RM plain
        cb1 = Codebook(dim=dim, seed=EXP_SEED)
        cb1.fit(embs_plain, item_ids)
        ret1 = L1Retriever(cb1, n_probes=8, top_k=5, score_threshold=0.0)
        for iid, emb in zip(item_ids, embs_plain):
            ret1.register_item(iid, "", emb)

        rm_plain_hits = []
        for qi in range(N_QUERIES):
            l1 = ret1.query(q_embs_plain[qi])
            retrieved = set(id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx)
            rm_plain_hits.append(1.0 if data["gt_indices"][qi] in retrieved else 0.0)

        # RM enriched
        cb2 = Codebook(dim=dim, seed=EXP_SEED)
        cb2.fit(embs_enriched, item_ids)
        ret2 = L1Retriever(cb2, n_probes=8, top_k=5, score_threshold=0.0)
        for iid, emb in zip(item_ids, embs_enriched):
            ret2.register_item(iid, "", emb)

        rm_enriched_hits = []
        for qi in range(N_QUERIES):
            l1 = ret2.query(q_embs_enriched[qi])
            retrieved = set(id_to_idx[r.item_id] for r in l1.results if r.item_id in id_to_idx)
            rm_enriched_hits.append(1.0 if data["gt_indices"][qi] in retrieved else 0.0)

        result = {
            "encoder": enc_name,
            "dim": dim,
            "rm_plain": round(float(np.mean(rm_plain_hits)), 4),
            "rm_enriched": round(float(np.mean(rm_enriched_hits)), 4),
            "dense_plain": round(float(np.mean(dense_plain_hits)), 4),
            "dense_enriched": round(float(np.mean(dense_enriched_hits)), 4),
            "delta_rm": round(float(np.mean(rm_enriched_hits)) - float(np.mean(rm_plain_hits)), 4),
            "delta_dense": round(float(np.mean(dense_enriched_hits)) - float(np.mean(dense_plain_hits)), 4),
        }
        encoder_results.append(result)
        print(f"    RM: {result['rm_plain']:.4f} -> {result['rm_enriched']:.4f} (delta={result['delta_rm']:+.4f})")
        print(f"    Dense: {result['dense_plain']:.4f} -> {result['dense_enriched']:.4f} (delta={result['delta_dense']:+.4f})")

    # Reset singleton
    import rm.embeddings.local as _local_mod
    _local_mod._model_instance = None

    # -- Figures --
    print(f"\n[3/3] Generating figures...")
    setup_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    enc_labels = [r["encoder"].replace("all-", "").replace("paraphrase-", "para-") for r in encoder_results]

    # Fig 1: Enrichment table (4 bars per encoder)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(enc_labels))
    width = 0.2
    ax.bar(x - 1.5*width, [r["rm_plain"] for r in encoder_results], width,
           label="RM plain", color=COLORS["rm_light"])
    ax.bar(x - 0.5*width, [r["rm_enriched"] for r in encoder_results], width,
           label="RM enriched", color=COLORS["rm"])
    ax.bar(x + 0.5*width, [r["dense_plain"] for r in encoder_results], width,
           label="Dense plain", color=COLORS["dense_light"])
    ax.bar(x + 1.5*width, [r["dense_enriched"] for r in encoder_results], width,
           label="Dense enriched", color=COLORS["dense"])
    ax.set_xticks(x)
    ax.set_xticklabels(enc_labels)
    ax.set_ylabel("Recall@5")
    ax.set_title(f"A3: Enrichment Generalization ({N_BASE_ITEMS} base x {len(CATEGORIES)} categories)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    save_figure(fig, FIGURES_DIR, "a3_fig1_enrichment_table.png")
    print("  -> a3_fig1_enrichment_table.png")

    # Fig 2: Delta comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(enc_labels))
    width = 0.35
    ax.bar(x - width/2, [r["delta_rm"] for r in encoder_results], width,
           label="Delta RM", color=COLORS["rm"])
    ax.bar(x + width/2, [r["delta_dense"] for r in encoder_results], width,
           label="Delta Dense", color=COLORS["dense"])
    ax.set_xticks(x)
    ax.set_xticklabels(enc_labels)
    ax.set_ylabel("Recall@5 Delta (enriched - plain)")
    ax.set_title("A3: Enrichment Benefit by Encoder")
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")
    for i, r in enumerate(encoder_results):
        ax.text(i - width/2, r["delta_rm"] + 0.005, f"{r['delta_rm']:+.3f}",
                ha="center", fontsize=9)
        ax.text(i + width/2, r["delta_dense"] + 0.005, f"{r['delta_dense']:+.3f}",
                ha="center", fontsize=9)
    save_figure(fig, FIGURES_DIR, "a3_fig2_delta_comparison.png")
    print("  -> a3_fig2_delta_comparison.png")

    # -- Save --
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "experiment": "A3_Enrichment_Generalization",
        "encoders": ENCODERS,
        "n_base_items": N_BASE_ITEMS,
        "n_categories": len(CATEGORIES),
        "n_total_items": N_BASE_ITEMS * len(CATEGORIES),
        "n_queries": N_QUERIES,
        "encoder_results": encoder_results,
        "seed": EXP_SEED,
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[OK] Metrics saved to {RESULTS_DIR}/metrics.json")
    return metrics


if __name__ == "__main__":
    run()
