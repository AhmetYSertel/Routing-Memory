#!/usr/bin/env python3
"""Tiered RM benchmark — honest RAM / latency / recall across three systems.

Systems compared at equal recall target:
  - dense    : full embedding matrix resident in RAM, brute-force rerank
  - ram_rm   : original L1Retriever, embeddings resident in RAM (paper's measured system)
  - tiered_rm: TieredL1Retriever, embeddings in cold SQLite, fetched per probed bucket

Each system is measured in its OWN subprocess so that resident-set size (RSS)
reflects only that system's structures. RSS is reported as delta over a
baseline captured after imports but before building any index.

Run: python tiered_bench.py            (orchestrates all roles)
     python tiered_bench.py --role X   (internal)
"""
import os, sys, json, time, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

DATA = os.path.join(HERE, "_tiered_data")
DB = os.path.join(DATA, "cold.db")
NPZ = os.path.join(DATA, "arrays.npz")
OUT = os.path.join(DATA, "results.json")

N_ITEMS = 50_000
N_QUERIES = 2_000
N_PROBES = 6
TOP_K = 5
N_WARMUP = 100
DIM = 384
N_CLUSTERS = 120          # latent semantic regions in synthetic data
ITEM_NOISE = 0.05         # spread of items around their cluster center
QUERY_NOISE = 0.04        # query = lightly-noised copy of a known item
SEED = 42


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / (1024 * 1024)


# ───────────────────────── setup ─────────────────────────
def make_data():
    """Clustered unit-norm embeddings (mimics sentence-transformer geometry).
    Each query is a noised copy of a known item -> ground truth = that item.
    Also fits the codebook ONCE and persists centroids+assignments, so the
    tiered role can load routing state without ever touching embeddings."""
    os.makedirs(DATA, exist_ok=True)
    rng = np.random.RandomState(SEED)

    centers = rng.randn(N_CLUSTERS, DIM).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    cluster_of = rng.randint(0, N_CLUSTERS, N_ITEMS)
    embs = centers[cluster_of] + ITEM_NOISE * rng.randn(N_ITEMS, DIM).astype(np.float32)
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs.astype(np.float32)
    item_ids = [f"item_{i}" for i in range(N_ITEMS)]

    q_idx = rng.choice(N_ITEMS, N_QUERIES + N_WARMUP, replace=False)
    q = embs[q_idx] + QUERY_NOISE * rng.randn(len(q_idx), DIM).astype(np.float32)
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    gt = q_idx

    np.savez(NPZ, embs=embs, q=q, gt=gt)

    if os.path.exists(DB):
        os.remove(DB)
    from rm.storage.sqlite import RMSQLiteBackend
    st = RMSQLiteBackend(DB)
    st.conn.executemany(
        "INSERT OR REPLACE INTO rm_items (id, text, embedding, metadata) VALUES (?,?,?,?)",
        [(item_ids[i], "", embs[i].tobytes(), "{}") for i in range(N_ITEMS)],
    )
    st.conn.commit()

    # fit once, persist routing state (centroids + assignments)
    cb = fit_codebook(embs)
    centroids, assignments = cb.get_state()
    st.save_codebook(centroids, assignments)
    # also persist assignments as json sidecar (load_codebook flattens centroids)
    import json as _j
    np.save(os.path.join(DATA, "centroids.npy"), centroids)
    with open(os.path.join(DATA, "assign.json"), "w") as f:
        _j.dump({str(k): v for k, v in assignments.items()}, f)
    st.close()
    print(f"[setup] {N_ITEMS} items, {N_QUERIES} queries, dim={DIM}, "
          f"clusters={N_CLUSTERS}, K={cb.K}, db={os.path.getsize(DB)/1e6:.1f}MB")


def load_routing_state(with_embeddings=False, storage=None):
    """Load codebook routing state. If with_embeddings, also populate
    bucket.embeddings from cold storage (for the RAM-resident baseline),
    so both systems share the IDENTICAL codebook and differ only in residency."""
    import json as _j
    from rm.codebook import Codebook, CentroidBucket
    centroids = np.load(os.path.join(DATA, "centroids.npy"))
    with open(os.path.join(DATA, "assign.json")) as f:
        assign = _j.load(f)
    cb = Codebook(dim=centroids.shape[1], seed=SEED)
    cb.centroids = centroids.astype(np.float32)
    cb._fitted = True
    cb.buckets = {}
    for k, v in assign.items():
        ids = list(v)
        bucket = CentroidBucket(item_ids=ids)
        if with_embeddings and storage is not None:
            fids, embs = storage.get_embeddings_for(ids)
            bucket.embeddings = [embs[i] for i in range(len(fids))]
        cb.buckets[int(k)] = bucket
    return cb


def load():
    d = np.load(NPZ)
    return d["embs"], d["q"], d["gt"]


def load_queries():
    """Load ONLY queries + ground truth (no embedding matrix into RAM)."""
    d = np.load(NPZ)
    return None, d["q"], d["gt"]


def fit_codebook(embs):
    from rm.codebook import Codebook
    ids = [f"item_{i}" for i in range(embs.shape[0])]
    cb = Codebook(dim=embs.shape[1], seed=SEED)
    cb.fit(embs, ids)
    return cb


def latency_stats(lat):
    a = np.array(lat)
    return {
        "p50_us": round(float(np.percentile(a, 50)), 1),
        "p95_us": round(float(np.percentile(a, 95)), 1),
        "p99_us": round(float(np.percentile(a, 99)), 1),
        "mean_us": round(float(np.mean(a)), 1),
        "qps": round(1e6 / max(float(np.mean(a)), 1e-9), 0),
    }


def recall_at_k(hits):
    return round(float(np.mean(hits)), 4)


# ───────────────────────── roles ─────────────────────────
def role_dense():
    base = rss_mb()
    embs, q, gt = load()
    embs = np.ascontiguousarray(embs)          # resident matrix
    built = rss_mb()
    warm, test = q[:N_WARMUP], q[N_WARMUP:]
    gt_test = gt[N_WARMUP:]
    for v in warm:
        _ = np.argsort(embs @ v)[-TOP_K:]
    lat, hits = [], []
    for v, g in zip(test, gt_test):
        t0 = time.perf_counter()
        top = np.argsort(embs @ v)[-TOP_K:][::-1]
        lat.append((time.perf_counter() - t0) * 1e6)
        hits.append(g in top)
    return {"system": "dense", "rss_delta_mb": round(built - base, 1),
            "recall@5": recall_at_k(hits), **latency_stats(lat)}


def role_ram_rm():
    """Original L1Retriever: routing state + ALL embeddings resident in RAM.
    Shares the SAME codebook as tiered (loaded from disk), embeddings filled
    from cold store, so any recall difference vs tiered is purely residency."""
    from rm.retrieval import L1Retriever
    from rm.storage.sqlite import RMSQLiteBackend
    base = rss_mb()
    st = RMSQLiteBackend(DB)
    cb = load_routing_state(with_embeddings=True, storage=st)
    _, q, gt = load_queries()
    r = L1Retriever(cb, n_probes=N_PROBES, top_k=TOP_K, score_threshold=0.0)
    # register_item populates _item_store (id membership check in query)
    for cid, bucket in cb.buckets.items():
        for j, iid in enumerate(bucket.item_ids):
            r.register_item(iid, "", bucket.embeddings[j])
    st.close()
    built = rss_mb()
    warm, test = q[:N_WARMUP], q[N_WARMUP:]
    gt_test = gt[N_WARMUP:]
    for v in warm:
        r.query(v)
    lat, hits = [], []
    for v, g in zip(test, gt_test):
        t0 = time.perf_counter()
        res = r.query(v)
        lat.append((time.perf_counter() - t0) * 1e6)
        ids = {int(x.item_id.split("_")[1]) for x in res.results}
        hits.append(g in ids)
    return {"system": "ram_rm", "rss_delta_mb": round(built - base, 1),
            "recall@5": recall_at_k(hits), **latency_stats(lat)}


def role_tiered_rm():
    """TieredL1Retriever: only centroids + item_id index in RAM; embeddings cold."""
    from rm.retrieval_tiered import TieredL1Retriever
    from rm.storage.sqlite import RMSQLiteBackend
    base = rss_mb()
    cb = load_routing_state()                 # NO embeddings loaded
    st = RMSQLiteBackend(DB)
    r = TieredL1Retriever(cb, st, n_probes=N_PROBES, top_k=TOP_K, score_threshold=0.0)
    built = rss_mb()                          # hot-tier footprint measured here
    _, q, gt = load_queries()                 # queries only, no embedding matrix
    warm, test = q[:N_WARMUP], q[N_WARMUP:]
    gt_test = gt[N_WARMUP:]
    for v in warm:
        r.query(v)
    lat, hits, fetch, cand = [], [], [], []
    for v, g in zip(test, gt_test):
        t0 = time.perf_counter()
        res = r.query(v)
        lat.append((time.perf_counter() - t0) * 1e6)
        fetch.append(r.last_fetch_us)
        cand.append(r.last_n_candidates)
        ids = {int(x.item_id.split("_")[1]) for x in res.results}
        hits.append(g in ids)
    st.close()
    s = {"system": "tiered_rm", "rss_delta_mb": round(built - base, 1),
         "recall@5": recall_at_k(hits), **latency_stats(lat)}
    s["fetch_p50_us"] = round(float(np.percentile(fetch, 50)), 1)
    s["fetch_p95_us"] = round(float(np.percentile(fetch, 95)), 1)
    s["mean_candidates"] = round(float(np.mean(cand)), 0)
    return s


ROLES = {"dense": role_dense, "ram_rm": role_ram_rm, "tiered_rm": role_tiered_rm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default=None)
    args = ap.parse_args()

    if args.role:
        res = ROLES[args.role]()
        print("RESULT_JSON " + json.dumps(res))
        return

    make_data()
    results = []
    for role in ["dense", "ram_rm", "tiered_rm"]:
        p = subprocess.run([sys.executable, __file__, "--role", role],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if not line:
            print(f"[{role}] FAILED\n{p.stdout}\n{p.stderr}")
            continue
        results.append(json.loads(line[0][len("RESULT_JSON "):]))
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)

    # table
    print("\n" + "=" * 78)
    hdr = f"{'system':<11}{'RAM ΔMB':>9}{'R@5':>8}{'p50 µs':>9}{'p95 µs':>9}{'p99 µs':>9}{'qps':>9}"
    print(hdr); print("-" * 78)
    for r in results:
        print(f"{r['system']:<11}{r['rss_delta_mb']:>9}{r['recall@5']:>8}"
              f"{r['p50_us']:>9}{r['p95_us']:>9}{r['p99_us']:>9}{int(r['qps']):>9}")
    print("=" * 78)
    t = next((r for r in results if r["system"] == "tiered_rm"), None)
    if t:
        print(f"tiered cold-fetch: p50={t['fetch_p50_us']}µs p95={t['fetch_p95_us']}µs "
              f"| mean candidates reranked={int(t['mean_candidates'])}")


if __name__ == "__main__":
    main()
