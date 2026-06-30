#!/usr/bin/env python3
"""Experiment 1 — cold-tier fetch latency: np.memmap vs SQLite.

Turns the speculative caption of Figure 4 ("An mmap- or RocksDB-backed cold tier
could lower this component further") into a measured number. RocksDB is excluded
on purpose -- it would break the zero-dependency claim; only saf NumPy np.memmap
is compared against the existing SQLite cold tier.

Fair-comparison invariants (only the cold-read backend changes):
  * SAME cold contents : both backends hold the identical N x d float32 prefix.
  * SAME codebook      : the flat centroids/assignments already fit for the curve.
  * SAME query set      : the queries.npz already drawn for this scale.
  * SAME n_probes / top_k.
  * SAME warmup         : each backend is warmed with N_WARMUP queries before the
                          measured window, so both are read warm (steady state),
                          not one cold + one warm. Identical treatment.

Recall@10 is re-reported only as a correctness check: it MUST be identical across
backends (the cold read reranks the same vectors from a different source). A
mismatch means a bug, not a finding.

Each backend runs in its OWN subprocess (RSS isolation, same convention as the
curve). Reuses _tiered_real/msmarco_<scale>/ built by tiered_real_bench.py:
nothing is re-fit or re-encoded here.

Run:
  python mmap_vs_sqlite_bench.py                       (default scale 300000)
  python mmap_vs_sqlite_bench.py --scale 300000
  python mmap_vs_sqlite_bench.py --role mmap --state DIR   (internal)
"""
import os, sys, json, time, argparse, subprocess, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

REAL = os.path.join(HERE, "_real_data")
WORK = os.path.join(HERE, "_tiered_real")
TOP_K = 10
N_WARMUP = 100
N_QUERIES = int(os.environ.get("RM_NQ", "2000"))   # test queries after warmup
SEED = 42
COLD_F32 = "cold.f32"          # dedicated raw float32 mmap store (one per scale)


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / (1024 * 1024)


# ───────────────────────── mmap cold-tier backend ─────────────────────────
class MmapBackend:
    """Cold tier as a raw float32 file opened read-only with np.memmap.

    item_id "item_<row>" maps directly to row <row> of the prefix matrix (items
    were inserted in row order when the SQLite store was built), so the fetch is
    a single fancy-index read -- the mmap analogue of SQLite's batched SELECT.
    """

    def __init__(self, path: str, n: int, dim: int):
        self.mm = np.memmap(path, dtype=np.float32, mode="r", shape=(n, dim))

    def get_embeddings_for(self, item_ids):
        if not item_ids:
            return [], np.empty((0, 0), dtype=np.float32)
        idx = np.fromiter((int(s.split("_")[1]) for s in item_ids),
                          dtype=np.int64, count=len(item_ids))
        embs = np.array(self.mm[idx], dtype=np.float32)   # copy of selected rows
        return list(item_ids), embs

    def close(self):
        self.mm = None


def ensure_cold_f32(state):
    """Materialize the raw float32 mmap store for this scale (once).

    Byte-for-byte the same prefix that was written into the SQLite cold store, so
    the two backends differ only in access mechanism, never in contents.
    """
    meta = json.load(open(os.path.join(state, "meta.json")))
    path = os.path.join(state, COLD_F32)
    n, dim = meta["scale"], meta["dim"]
    expect = n * dim * 4
    if os.path.exists(path) and os.path.getsize(path) == expect:
        return path, n, dim
    src = os.path.join(REAL, meta["dataset"], "passages.npy")
    passages = np.load(src, mmap_mode="r")
    out = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, dim))
    BATCH = 50_000
    for s in range(0, n, BATCH):
        e = min(s + BATCH, n)
        out[s:e] = passages[s:e]
    out.flush()
    out = None
    return path, n, dim


# ───────────────────────── shared measurement ─────────────────────────
def load_codebook(state):
    from rm.codebook import Codebook, CentroidBucket
    centroids = np.load(os.path.join(state, "centroids.npy"))
    assign = json.load(open(os.path.join(state, "assign.json")))
    cb = Codebook(dim=centroids.shape[1], seed=SEED)
    cb.centroids = centroids.astype(np.float32)
    cb._fitted = True
    cb.buckets = {}
    for k, ids in assign.items():
        cb.buckets[int(k)] = CentroidBucket(item_ids=list(ids))
    return cb


def load_queries(state):
    d = np.load(os.path.join(state, "queries.npz"), allow_pickle=True)
    return d["q"], list(d["rel"])


def measure(backend_name, state):
    from rm.retrieval_tiered import TieredL1Retriever
    meta = json.load(open(os.path.join(state, "meta.json")))

    base = rss_mb()
    if backend_name == "sqlite":
        from rm.storage.sqlite import RMSQLiteBackend
        stg = RMSQLiteBackend(os.path.join(state, "cold.db"))
    elif backend_name == "mmap":
        path, n, dim = ensure_cold_f32(state)
        stg = MmapBackend(path, n, dim)
    else:
        raise ValueError(backend_name)

    cb = load_codebook(state)
    r = TieredL1Retriever(cb, stg, n_probes=meta["n_probes"], top_k=TOP_K,
                          score_threshold=0.0)
    built = rss_mb()

    q, rel = load_queries(state)
    warm = q[:N_WARMUP]
    test = q[N_WARMUP:N_WARMUP + N_QUERIES]
    rel_test = rel[N_WARMUP:N_WARMUP + N_QUERIES]

    # identical warmup for both backends -> both read warm (steady state)
    for v in warm:
        r.query(v)

    lat, fetch, cand, hits = [], [], [], []
    for v, rset in zip(test, rel_test):
        rs = set(rset)
        t0 = time.perf_counter()
        res = r.query(v)
        lat.append((time.perf_counter() - t0) * 1e6)
        fetch.append(r.last_fetch_us)
        cand.append(r.last_n_candidates)
        ids = {int(x.item_id.split("_")[1]) for x in res.results}
        hits.append(bool(rs & ids))
    stg.close()

    lat = np.array(lat); fetch = np.array(fetch)
    return {
        "backend": backend_name,
        "rss_delta_mb": round(built - base, 1),
        f"recall@{TOP_K}": round(float(np.mean(hits)), 4),
        "fetch_p50_us": round(float(np.percentile(fetch, 50)), 1),
        "fetch_p95_us": round(float(np.percentile(fetch, 95)), 1),
        "fetch_mean_us": round(float(np.mean(fetch)), 1),
        "query_p50_us": round(float(np.percentile(lat, 50)), 1),
        "query_p95_us": round(float(np.percentile(lat, 95)), 1),
        "mean_candidates": round(float(np.mean(cand)), 0),
        "n_test": int(len(test)),
    }


def hardware():
    import psutil
    info = {
        "cpu": platform.processor() or "unknown",
        "machine": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        # filled in by the operator; this machine = NVMe SSD (KIOXIA EXCERIA PRO)
        "disk": os.environ.get("RM_DISK", "NVMe SSD (KIOXIA EXCERIA PRO, drive C)"),
    }
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=300_000)
    ap.add_argument("--dataset", default="msmarco")
    ap.add_argument("--role", default=None)
    ap.add_argument("--state", default=None)
    args = ap.parse_args()

    if args.role:
        print("RESULT_JSON " + json.dumps(measure(args.role, args.state)))
        return

    state = os.path.join(WORK, f"{args.dataset}_{args.scale}")
    if not os.path.isdir(state) or not os.path.exists(os.path.join(state, "cold.db")):
        print(f"[error] {state} missing — run tiered_real_bench.py for this scale first")
        sys.exit(1)

    # build the mmap store up front (in the parent) so neither subprocess pays
    # the one-time write inside its measured window
    ensure_cold_f32(state)

    meta = json.load(open(os.path.join(state, "meta.json")))
    hw = hardware()
    print(f"[hw] {hw['cpu']} | {hw['ram_gb']}GB RAM | disk={hw['disk']} | "
          f"py{hw['python']} np{hw['numpy']}", flush=True)
    print(f"[setup] {args.dataset} N={meta['scale']} d={meta['dim']} K={meta['K']} "
          f"n_probes={meta['n_probes']} queries={meta['n_queries']} "
          f"seed={SEED} | cold.db={os.path.getsize(os.path.join(state,'cold.db'))/1e6:.0f}MB "
          f"cold.f32={os.path.getsize(os.path.join(state,COLD_F32))/1e6:.0f}MB", flush=True)

    results = []
    for role in ["sqlite", "mmap"]:
        p = subprocess.run([sys.executable, __file__, "--role", role, "--state", state],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if not line:
            print(f"[{role}] FAILED\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
            continue
        results.append(json.loads(line[0][len("RESULT_JSON "):]))

    # table
    print("\n" + "=" * 86)
    print(f"Cold-tier fetch latency — mmap vs SQLite   ({args.dataset} N={meta['scale']})")
    print("-" * 86)
    hdr = (f"{'backend':<9}{'recall@10':>10}{'fetch p50':>11}{'fetch p95':>11}"
           f"{'query p50':>11}{'cands':>8}{'RAM dMB':>9}")
    print(hdr + "   (us)"); print("-" * 86)
    for r in results:
        print(f"{r['backend']:<9}{r['recall@10']:>10}{r['fetch_p50_us']:>11}"
              f"{r['fetch_p95_us']:>11}{r['query_p50_us']:>11}"
              f"{int(r['mean_candidates']):>8}{r['rss_delta_mb']:>9}")
    sq = next((r for r in results if r["backend"] == "sqlite"), None)
    mm = next((r for r in results if r["backend"] == "mmap"), None)
    if sq and mm:
        print("-" * 86)
        spd = sq["fetch_p50_us"] / max(mm["fetch_p50_us"], 1e-9)
        same = abs(sq["recall@10"] - mm["recall@10"]) < 1e-9
        print(f"fetch p50: sqlite {sq['fetch_p50_us']}us -> mmap {mm['fetch_p50_us']}us "
              f"({spd:.2f}x)  |  recall identical: {same} "
              f"({sq['recall@10']} vs {mm['recall@10']})")
    print("=" * 86)

    out = {"experiment": "mmap_vs_sqlite_fetch_latency", "hardware": hw,
           "meta": meta, "seed": SEED, "n_warmup": N_WARMUP, "results": results}
    out_path = os.path.join(WORK, f"results_mmap_vs_sqlite_{args.dataset}_{args.scale}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
