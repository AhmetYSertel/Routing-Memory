#!/usr/bin/env python3
"""Tiered RM benchmark on REAL encoder embeddings, across a scale curve.

Same honest methodology as tiered_bench.py (RAM / latency / recall measured per
system in its OWN subprocess so RSS reflects only that system), but the corpus
is REAL all-MiniLM-L6-v2 embeddings of MS-MARCO passages / LoCoMo turns prepared
by real_data.py, not synthetic Gaussian clusters.

Systems (identical codebook, differ only in embedding residency):
  dense     : full embedding matrix resident in RAM, brute-force rerank
  ram_rm    : routing state + ALL embeddings resident in RAM (L1Retriever)
  tiered_rm : routing state in RAM, embeddings in cold SQLite, fetched per probe

The codebook uses adaptive K = min(ceil(2*sqrt(N)), 4096) via direct
MiniBatchKMeans (bypassing Codebook.K_MAX) and n_probes = max(8,min(128,
ceil(K*0.05))) — mirroring the million-scale experiment (A4), so recall is
measured under realistic large-K routing rather than the toy 50K regime.

Recall is SET-based (a query may have multiple relevant items): a hit means any
relevant item appears in the top-K reranked results.

Run:
  python tiered_real_bench.py --dataset locomo
  python tiered_real_bench.py --dataset msmarco                 (full curve)
  python tiered_real_bench.py --dataset msmarco --scales 100000 1000000
  python tiered_real_bench.py --role X --state DIR              (internal)
"""
import os, sys, json, time, math, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

REAL = os.path.join(HERE, "_real_data")
WORK = os.path.join(HERE, "_tiered_real")

N_QUERIES = 2_000
N_WARMUP = 100
TOP_K = 10
SEED = 42
MSMARCO_SCALES = [100_000, 300_000, 500_000, 1_000_000]


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / (1024 * 1024)


def adaptive_k_for_scale(n):
    return min(int(math.ceil(2 * math.sqrt(n))), 4096)


def n_probes_for_k(k):
    return max(8, min(128, int(math.ceil(k * 0.05))))


# ───────────────────────── setup (per dataset+scale) ─────────────────────────
def make_data(dataset, scale):
    """Build per-(dataset,scale) state: queries subset + GT, cold SQLite, and a
    persisted codebook (centroids + assignments) shared by all three roles."""
    src = os.path.join(REAL, dataset)
    passages = np.load(os.path.join(src, "passages.npy"), mmap_mode="r")
    with open(os.path.join(src, "query_rel.json")) as f:
        query_rel = json.load(f)
    qemb_all = np.load(os.path.join(src, "queries.npy"), mmap_mode="r")

    n_total = passages.shape[0]
    scale = min(scale, n_total)
    state = os.path.join(WORK, f"{dataset}_{scale}")
    os.makedirs(state, exist_ok=True)

    embs = np.ascontiguousarray(passages[:scale]).astype(np.float32)
    dim = embs.shape[1]

    # queries whose relevant items survive the prefix
    valid = []
    for qi, rel in enumerate(query_rel):
        rel_in = [p for p in rel if p < scale]
        if rel_in:
            valid.append((qi, rel_in))
    rng = np.random.RandomState(SEED)
    take = min(N_QUERIES + N_WARMUP, len(valid))
    sel = rng.choice(len(valid), size=take, replace=False)
    q_idx = [valid[i][0] for i in sel]
    q_rel = [valid[i][1] for i in sel]
    q_vecs = np.ascontiguousarray(qemb_all[q_idx]).astype(np.float32)
    np.savez(os.path.join(state, "queries.npz"),
             q=q_vecs, rel=np.array(q_rel, dtype=object))

    # cold SQLite store (embeddings only needed by tiered role)
    db = os.path.join(state, "cold.db")
    if os.path.exists(db):
        os.remove(db)
    from rm.storage.sqlite import RMSQLiteBackend
    st = RMSQLiteBackend(db)
    BATCH = 50_000
    for s in range(0, scale, BATCH):
        rows = [(f"item_{i}", "", embs[i].tobytes(), "{}")
                for i in range(s, min(s + BATCH, scale))]
        st.conn.executemany(
            "INSERT OR REPLACE INTO rm_items (id, text, embedding, metadata) VALUES (?,?,?,?)",
            rows)
    st.conn.commit()
    st.close()

    # fit codebook (A4-style direct MiniBatchKMeans, K override)
    k = min(adaptive_k_for_scale(scale), scale)
    from sklearn.cluster import MiniBatchKMeans
    t0 = time.time()
    km = MiniBatchKMeans(n_clusters=k, random_state=SEED,
                         batch_size=min(1024, scale), n_init=3)
    labels = km.fit_predict(embs)
    norms = np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    centroids = (km.cluster_centers_ / np.maximum(norms, 1e-10)).astype(np.float32)
    assign = {}
    for idx, lab in enumerate(labels):
        assign.setdefault(int(lab), []).append(f"item_{idx}")
    np.save(os.path.join(state, "centroids.npy"), centroids)
    with open(os.path.join(state, "assign.json"), "w") as f:
        json.dump({str(kk): v for kk, v in assign.items()}, f)
    n_probes = n_probes_for_k(centroids.shape[0])
    meta = {"dataset": dataset, "scale": scale, "dim": dim,
            "K": int(centroids.shape[0]), "n_probes": n_probes,
            "top_k": TOP_K, "n_queries": int(take - N_WARMUP),
            "fit_sec": round(time.time() - t0, 1)}
    with open(os.path.join(state, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[setup] {dataset} scale={scale} K={meta['K']} n_probes={n_probes} "
          f"queries={meta['n_queries']} db={os.path.getsize(db)/1e6:.0f}MB "
          f"fit={meta['fit_sec']}s", flush=True)
    return state


def load_codebook(state, with_embeddings=False):
    from rm.codebook import Codebook, CentroidBucket
    centroids = np.load(os.path.join(state, "centroids.npy"))
    with open(os.path.join(state, "assign.json")) as f:
        assign = json.load(f)
    cb = Codebook(dim=centroids.shape[1], seed=SEED)
    cb.centroids = centroids.astype(np.float32)
    cb._fitted = True
    cb.buckets = {}
    prefix = None
    if with_embeddings:
        prefix = load_prefix(state)
    for k, ids in assign.items():
        bucket = CentroidBucket(item_ids=list(ids))
        if with_embeddings:
            bucket.embeddings = [prefix[int(i.split("_")[1])] for i in ids]
        cb.buckets[int(k)] = bucket
    return cb


def load_prefix(state):
    """Materialize the scale-prefix embedding matrix from the real cache."""
    meta = json.load(open(os.path.join(state, "meta.json")))
    src = os.path.join(REAL, meta["dataset"])
    passages = np.load(os.path.join(src, "passages.npy"), mmap_mode="r")
    return np.ascontiguousarray(passages[:meta["scale"]]).astype(np.float32)


def load_queries(state):
    d = np.load(os.path.join(state, "queries.npz"), allow_pickle=True)
    return d["q"], list(d["rel"])


def latency_stats(lat):
    a = np.array(lat)
    return {"p50_us": round(float(np.percentile(a, 50)), 1),
            "p95_us": round(float(np.percentile(a, 95)), 1),
            "p99_us": round(float(np.percentile(a, 99)), 1),
            "mean_us": round(float(np.mean(a)), 1),
            "qps": round(1e6 / max(float(np.mean(a)), 1e-9), 0)}


def recall(hits):
    return round(float(np.mean(hits)), 4)


# ───────────────────────── roles ─────────────────────────
def role_dense(state):
    base = rss_mb()
    embs = load_prefix(state)
    built = rss_mb()
    q, rel = load_queries(state)
    warm, test = q[:N_WARMUP], q[N_WARMUP:]
    rel_test = rel[N_WARMUP:]
    for v in warm:
        _ = np.argpartition(embs @ v, -TOP_K)[-TOP_K:]
    lat, hits = [], []
    for v, rset in zip(test, rel_test):
        rs = set(rset)
        t0 = time.perf_counter()
        top = np.argpartition(embs @ v, -TOP_K)[-TOP_K:]
        lat.append((time.perf_counter() - t0) * 1e6)
        hits.append(bool(rs & set(int(x) for x in top)))
    return {"system": "dense", "rss_delta_mb": round(built - base, 1),
            f"recall@{TOP_K}": recall(hits), **latency_stats(lat)}


def role_ram_rm(state):
    from rm.retrieval import L1Retriever
    base = rss_mb()
    meta = json.load(open(os.path.join(state, "meta.json")))
    cb = load_codebook(state, with_embeddings=True)
    r = L1Retriever(cb, n_probes=meta["n_probes"], top_k=TOP_K, score_threshold=0.0)
    for cid, bucket in cb.buckets.items():
        for j, iid in enumerate(bucket.item_ids):
            r.register_item(iid, "", bucket.embeddings[j])
    built = rss_mb()
    q, rel = load_queries(state)
    warm, test = q[:N_WARMUP], q[N_WARMUP:]
    rel_test = rel[N_WARMUP:]
    for v in warm:
        r.query(v)
    lat, hits = [], []
    for v, rset in zip(test, rel_test):
        rs = set(rset)
        t0 = time.perf_counter()
        res = r.query(v)
        lat.append((time.perf_counter() - t0) * 1e6)
        ids = {int(x.item_id.split("_")[1]) for x in res.results}
        hits.append(bool(rs & ids))
    return {"system": "ram_rm", "rss_delta_mb": round(built - base, 1),
            f"recall@{TOP_K}": recall(hits), **latency_stats(lat)}


def role_tiered_rm(state):
    from rm.retrieval_tiered import TieredL1Retriever
    from rm.storage.sqlite import RMSQLiteBackend
    base = rss_mb()
    meta = json.load(open(os.path.join(state, "meta.json")))
    cb = load_codebook(state, with_embeddings=False)
    st = RMSQLiteBackend(os.path.join(state, "cold.db"))
    r = TieredL1Retriever(cb, st, n_probes=meta["n_probes"], top_k=TOP_K,
                          score_threshold=0.0)
    built = rss_mb()
    q, rel = load_queries(state)
    warm, test = q[:N_WARMUP], q[N_WARMUP:]
    rel_test = rel[N_WARMUP:]
    for v in warm:
        r.query(v)
    lat, hits, fetch, cand = [], [], [], []
    for v, rset in zip(test, rel_test):
        rs = set(rset)
        t0 = time.perf_counter()
        res = r.query(v)
        lat.append((time.perf_counter() - t0) * 1e6)
        fetch.append(r.last_fetch_us)
        cand.append(r.last_n_candidates)
        ids = {int(x.item_id.split("_")[1]) for x in res.results}
        hits.append(bool(rs & ids))
    st.close()
    s = {"system": "tiered_rm", "rss_delta_mb": round(built - base, 1),
         f"recall@{TOP_K}": recall(hits), **latency_stats(lat)}
    s["fetch_p50_us"] = round(float(np.percentile(fetch, 50)), 1)
    s["fetch_p95_us"] = round(float(np.percentile(fetch, 95)), 1)
    s["mean_candidates"] = round(float(np.mean(cand)), 0)
    return s


ROLES = {"dense": role_dense, "ram_rm": role_ram_rm, "tiered_rm": role_tiered_rm}


def run_scale(dataset, scale):
    state = make_data(dataset, scale)
    results = []
    for role in ["dense", "ram_rm", "tiered_rm"]:
        p = subprocess.run([sys.executable, __file__, "--role", role, "--state", state],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if not line:
            print(f"[{role}] FAILED\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
            continue
        results.append(json.loads(line[0][len("RESULT_JSON "):]))
    meta = json.load(open(os.path.join(state, "meta.json")))
    return {"meta": meta, "results": results}


def print_table(block):
    meta, results = block["meta"], block["results"]
    rk = f"recall@{meta['top_k']}"
    print("\n" + "=" * 84)
    print(f"{meta['dataset']}  N={meta['scale']}  K={meta['K']}  n_probes={meta['n_probes']}"
          f"  queries={meta['n_queries']}")
    print("-" * 84)
    hdr = f"{'system':<11}{'RAM dMB':>9}{rk:>10}{'p50 us':>9}{'p95 us':>9}{'p99 us':>9}{'qps':>9}"
    print(hdr); print("-" * 84)
    for r in results:
        print(f"{r['system']:<11}{r['rss_delta_mb']:>9}{r[rk]:>10}"
              f"{r['p50_us']:>9}{r['p95_us']:>9}{r['p99_us']:>9}{int(r['qps']):>9}")
    t = next((r for r in results if r["system"] == "tiered_rm"), None)
    d = next((r for r in results if r["system"] == "dense"), None)
    if t:
        print(f"tiered cold-fetch: p50={t['fetch_p50_us']}us p95={t['fetch_p95_us']}us "
              f"| mean candidates reranked={int(t['mean_candidates'])}")
    if t and d and t["rss_delta_mb"] > 0:
        print(f"RAM reduction vs dense: {d['rss_delta_mb']/t['rss_delta_mb']:.1f}x")
    print("=" * 84)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["msmarco", "locomo"])
    ap.add_argument("--scales", type=int, nargs="*", default=None)
    ap.add_argument("--role", default=None)
    ap.add_argument("--state", default=None)
    args = ap.parse_args()

    if args.role:
        res = ROLES[args.role](args.state)
        print("RESULT_JSON " + json.dumps(res))
        return

    os.makedirs(WORK, exist_ok=True)
    if args.dataset == "locomo":
        scales = [10 ** 9]  # clamps to native size
    else:
        scales = args.scales or MSMARCO_SCALES

    all_blocks = []
    for sc in scales:
        block = run_scale(args.dataset, sc)
        all_blocks.append(block)
        print_table(block)

    out = os.path.join(WORK, f"results_{args.dataset}.json")
    with open(out, "w") as f:
        json.dump(all_blocks, f, indent=2)
    print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    main()
