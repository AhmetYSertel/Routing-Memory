#!/usr/bin/env python3
"""Real-dataset preparation for the tiered RM benchmark.

Downloads REAL corpora, embeds passages/turns/queries with all-MiniLM-L6-v2,
and caches position-indexed float32 arrays + ground-truth maps to disk. The
tiered benchmark (tiered_real_bench.py) then reads these caches without ever
re-touching HuggingFace or the encoder.

Datasets
--------
  msmarco : mteb/msmarco passage corpus. We place every dev-relevant passage
            first (positions 0..R-1) and random-fill to N_MAX, so ground truth
            is always present and scale only adds distractors. Verified
            property: corpus `_id` == Arrow row index -> O(1) text lookup.
  locomo  : official snap-research locomo10.json. Corpus = all conversation
            turns; queries = QA questions; GT = turns whose dia_id is cited in
            the QA `evidence` field.

Cache layout (per dataset, under _real_data/<name>/):
  passages.npy   (N, 384) float32   position-indexed embeddings
  queries.npy    (Q, 384) float32
  query_rel.json [[pos, ...], ...]  relevant positions per query (parallel to queries.npy)
  meta.json      {n_items, n_queries, dim, n_relevant, ...}

Run:
  python real_data.py --dataset msmarco [--n-max 1000000]
  python real_data.py --dataset locomo
"""
import os, sys, json, time, argparse, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(HERE, "_real_data")
MODEL = "all-MiniLM-L6-v2"
DIM = 384
SEED = 42
ENCODE_CHUNK = 10_000

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"


def _cache_dir(name):
    d = os.path.join(DATA, name)
    os.makedirs(d, exist_ok=True)
    return d


def _get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL)


def _embed_into(model, texts, out, start):
    """Encode `texts` and write rows into preallocated `out` at offset `start`."""
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64,
                        show_progress_bar=False)
    out[start:start + len(texts)] = np.asarray(vecs, dtype=np.float32)


def _embed_all(model, texts, dim, label):
    """Embed a list of texts in chunks into a preallocated array, with progress."""
    n = len(texts)
    out = np.empty((n, dim), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, ENCODE_CHUNK):
        chunk = texts[s:s + ENCODE_CHUNK]
        _embed_into(model, chunk, out, s)
        done = s + len(chunk)
        el = time.time() - t0
        rate = done / max(el, 1e-9)
        eta = (n - done) / max(rate, 1e-9)
        print(f"  [{label}] {done}/{n}  {rate:.0f}/s  elapsed={el/60:.1f}m  eta={eta/60:.1f}m",
              flush=True)
    return out


# ───────────────────────── MS-MARCO ─────────────────────────
def prep_msmarco(n_max=1_000_000):
    from datasets import load_dataset
    out = _cache_dir("msmarco")
    print(f"[msmarco] loading corpus (memory-mapped) ...", flush=True)
    corpus = load_dataset("mteb/msmarco", "corpus", split="corpus")
    corpus_size = len(corpus)
    print(f"[msmarco] corpus rows = {corpus_size}", flush=True)

    print("[msmarco] loading dev qrels ...", flush=True)
    qrels = load_dataset("mteb/msmarco", "default", split="dev")
    # query-id -> set(corpus original index); collect relevant corpus indices
    q2rel = {}
    rel_set = set()
    for r in qrels:
        qid = str(r["query-id"])
        cid = int(r["corpus-id"])
        if cid >= corpus_size:
            continue
        q2rel.setdefault(qid, set()).add(cid)
        rel_set.add(cid)
    rel_idx = sorted(rel_set)
    R = len(rel_idx)
    print(f"[msmarco] dev queries with qrels = {len(q2rel)}, unique relevant passages = {R}",
          flush=True)

    n_max = min(n_max, corpus_size)
    if R > n_max:
        raise RuntimeError(f"relevant passages ({R}) exceed n_max ({n_max})")

    # relevant-first sampling: rel block, then random fill (excluding rel)
    rng = np.random.RandomState(SEED)
    rel_mask = np.zeros(corpus_size, dtype=bool)
    rel_mask[rel_idx] = True
    pool = np.flatnonzero(~rel_mask)
    n_fill = n_max - R
    fill = rng.choice(pool, size=n_fill, replace=False)
    positions = np.concatenate([np.asarray(rel_idx, dtype=np.int64), fill.astype(np.int64)])
    assert len(positions) == n_max
    orig_to_pos = {int(o): p for p, o in enumerate(positions)}

    # query relevance in NEW position space (all relevant are present)
    queries_needed = sorted(q2rel.keys())
    query_rel = []          # parallel to kept queries
    kept_qids = []
    for qid in queries_needed:
        rel_pos = [orig_to_pos[c] for c in q2rel[qid] if c in orig_to_pos]
        if rel_pos:
            kept_qids.append(qid)
            query_rel.append(sorted(rel_pos))
    print(f"[msmarco] kept queries = {len(kept_qids)}", flush=True)

    # query texts: stream queries config, keep needed ids
    print("[msmarco] loading query texts ...", flush=True)
    qid_set = set(kept_qids)
    qtext = {}
    qstream = load_dataset("mteb/msmarco", "queries", split="queries", streaming=True)
    for r in qstream:
        qi = str(r["_id"])
        if qi in qid_set:
            qtext[qi] = r["text"]
            if len(qtext) == len(qid_set):
                break
    # drop queries with no text found
    final_qids, final_rel, final_qtexts = [], [], []
    for qid, rel in zip(kept_qids, query_rel):
        if qid in qtext:
            final_qids.append(qid); final_rel.append(rel); final_qtexts.append(qtext[qid])
    print(f"[msmarco] queries with text = {len(final_qids)}", flush=True)

    # passage texts in position order
    print(f"[msmarco] selecting {n_max} passages in position order ...", flush=True)
    sub = corpus.select(positions.tolist())
    passage_texts = sub["text"]   # list of N strings (Arrow column -> python list)

    model = _get_model()
    print(f"[msmarco] embedding {n_max} passages ...", flush=True)
    pemb = _embed_all(model, passage_texts, DIM, "passages")
    print(f"[msmarco] embedding {len(final_qtexts)} queries ...", flush=True)
    qemb = _embed_all(model, final_qtexts, DIM, "queries")

    np.save(os.path.join(out, "passages.npy"), pemb)
    np.save(os.path.join(out, "queries.npy"), qemb)
    with open(os.path.join(out, "query_rel.json"), "w") as f:
        json.dump(final_rel, f)
    meta = {"dataset": "msmarco", "n_items": int(n_max), "n_queries": len(final_qids),
            "dim": DIM, "n_relevant": R, "corpus_size": corpus_size, "seed": SEED,
            "model": MODEL}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[msmarco] DONE  {meta}", flush=True)


# ───────────────────────── LoCoMo ─────────────────────────
def prep_locomo():
    out = _cache_dir("locomo")
    raw_path = os.path.join(out, "locomo10.json")
    if not os.path.exists(raw_path):
        print(f"[locomo] downloading {LOCOMO_URL} ...", flush=True)
        urllib.request.urlretrieve(LOCOMO_URL, raw_path)
    with open(raw_path, encoding="utf-8") as f:
        convs = json.load(f)
    print(f"[locomo] conversations = {len(convs)}", flush=True)

    # corpus = all turns across all conversations; dia_id is globally unique
    turn_texts = []
    dia_to_pos = {}
    for conv in convs:
        conversation = conv["conversation"]
        for key, val in conversation.items():
            if not key.startswith("session") or not isinstance(val, list):
                continue
            for turn in val:
                dia = turn.get("dia_id")
                if dia is None:
                    continue
                spk = turn.get("speaker", "")
                txt = turn.get("text", "")
                dia_to_pos[dia] = len(turn_texts)
                turn_texts.append(f"{spk}: {txt}")
    print(f"[locomo] turns (corpus items) = {len(turn_texts)}", flush=True)

    # queries from QA; GT = positions of evidence dia_ids
    q_texts, q_rel = [], []
    skipped = 0
    for conv in convs:
        for qa in conv.get("qa", []):
            q = qa.get("question")
            ev = qa.get("evidence")
            if q is None or ev is None:
                skipped += 1
                continue
            if isinstance(ev, str):
                try:
                    ev = json.loads(ev.replace("'", '"'))
                except Exception:
                    ev = [e.strip().strip("[]'\" ") for e in ev.split(",")]
            if not isinstance(ev, list):
                ev = [ev]
            rel = []
            for e in ev:
                # evidence entries may be dia_ids or nested; keep ones we can map
                if isinstance(e, str) and e in dia_to_pos:
                    rel.append(dia_to_pos[e])
            if rel:
                q_texts.append(q)
                q_rel.append(sorted(set(rel)))
            else:
                skipped += 1
    print(f"[locomo] queries with mappable evidence = {len(q_texts)} (skipped {skipped})",
          flush=True)

    model = _get_model()
    print("[locomo] embedding turns ...", flush=True)
    pemb = _embed_all(model, turn_texts, DIM, "turns")
    print("[locomo] embedding queries ...", flush=True)
    qemb = _embed_all(model, q_texts, DIM, "queries")

    np.save(os.path.join(out, "passages.npy"), pemb)
    np.save(os.path.join(out, "queries.npy"), qemb)
    with open(os.path.join(out, "query_rel.json"), "w") as f:
        json.dump(q_rel, f)
    meta = {"dataset": "locomo", "n_items": len(turn_texts), "n_queries": len(q_texts),
            "dim": DIM, "seed": SEED, "model": MODEL}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[locomo] DONE  {meta}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["msmarco", "locomo"])
    ap.add_argument("--n-max", type=int, default=1_000_000)
    args = ap.parse_args()
    if args.dataset == "msmarco":
        prep_msmarco(args.n_max)
    else:
        prep_locomo()


if __name__ == "__main__":
    main()
