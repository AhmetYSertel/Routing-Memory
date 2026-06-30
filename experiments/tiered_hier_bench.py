#!/usr/bin/env python3
"""Hierarchical vs flat tiered routing, head-to-head at matched scale.

Reuses the per-scale state that tiered_real_bench.py already built
(_tiered_real/msmarco_<scale>/: cold.db, queries.npz, flat centroids/assign),
so both systems rerank against the IDENTICAL cold store and query set. The flat
system is the paper's tiered_rm; the hier system swaps the flat codebook for a
two-level one (HierCodebook) to bound the reranked candidate count as N grows.

Each system runs in its OWN subprocess (RSS isolation), same as the curve.
Recall is set-based (a hit = any relevant item in the top-K).

Run AFTER the curve so it does not contend for CPU/IO with in-flight latency
measurements:
  python tiered_hier_bench.py --dataset msmarco
  python tiered_hier_bench.py --role hier --state DIR     (internal)
"""
import os, sys, json, time, argparse, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

REAL = os.path.join(HERE, "_real_data")
WORK = os.path.join(HERE, "_tiered_real")
TOP_K = 10
N_WARMUP = 100
N_QUERIES_CMP = 500          # fewer than the curve: this is a relative comparison
SEED = 42
MSMARCO_SCALES = [100_000, 300_000, 500_000, 1_000_000]


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / (1024 * 1024)


def load_prefix(dataset, scale):
    passages = np.load(os.path.join(REAL, dataset, "passages.npy"), mmap_mode="r")
    return np.ascontiguousarray(passages[:scale]).astype(np.float32)


def load_queries(state, limit):
    d = np.load(os.path.join(state, "queries.npz"), allow_pickle=True)
    q = d["q"]; rel = list(d["rel"])
    keep = N_WARMUP + limit
    return q[:keep], rel[:keep]


def latency_stats(lat):
    a = np.array(lat)
    return {"p50_us": round(float(np.percentile(a, 50)), 1),
            "p95_us": round(float(np.percentile(a, 95)), 1),
            "p99_us": round(float(np.percentile(a, 99)), 1),
            "mean_us": round(float(np.mean(a)), 1),
            "qps": round(1e6 / max(float(np.mean(a)), 1e-9), 0)}


def recall(hits):
    return round(float(np.mean(hits)), 4)


HIER_STATE = "hier_state.npz"


def build_hier(state):
    """Fit a two-level codebook on the scale prefix and persist its state."""
    from rm.codebook_hier import HierCodebook
    meta = json.load(open(os.path.join(state, "meta.json")))
    embs = load_prefix(meta["dataset"], meta["scale"])
    ids = [f"item_{i}" for i in range(meta["scale"])]
    cb = HierCodebook(dim=embs.shape[1], seed=SEED)
    kc, kf = HierCodebook.default_geometry(meta["scale"])
    t0 = time.time()
    cb.fit(embs, ids, k_coarse=kc, k_fine=kf)
    pc, pf = HierCodebook.default_probes(cb.Kc, cb.Kf)
    st = cb.get_state()
    np.savez(os.path.join(state, HIER_STATE),
             coarse=st["coarse_centroids"], fine=st["fine_centroids"],
             fine_region=st["fine_region"],
             region_fine=json.dumps({str(k): v for k, v in st["region_fine"].items()}),
             buckets=json.dumps({str(k): v for k, v in st["buckets"].items()}),
             p_coarse=pc, p_fine=pf, dim=embs.shape[1])
    return {"Kc": cb.Kc, "Kf": cb.Kf, "p_coarse": pc, "p_fine": pf,
            "fit_sec": round(time.time() - t0, 1)}


def load_hier(state):
    from rm.codebook_hier import HierCodebook
    d = np.load(os.path.join(state, HIER_STATE), allow_pickle=True)
    region_fine = {int(k): v for k, v in json.loads(str(d["region_fine"])).items()}
    buckets = {int(k): v for k, v in json.loads(str(d["buckets"])).items()}
    st = {"coarse_centroids": d["coarse"], "fine_centroids": d["fine"],
          "fine_region": d["fine_region"], "region_fine": region_fine,
          "buckets": buckets}
    cb = HierCodebook.from_state(st, int(d["dim"]), seed=SEED)
    return cb, int(d["p_coarse"]), int(d["p_fine"])


# ── roles ──────────────────────────────────────────────────────────────
def role_flat(state):
    from rm.codebook import Codebook, CentroidBucket
    from rm.retrieval_tiered import TieredL1Retriever
    from rm.storage.sqlite import RMSQLiteBackend
    base = rss_mb()
    meta = json.load(open(os.path.join(state, "meta.json")))
    centroids = np.load(os.path.join(state, "centroids.npy"))
    assign = json.load(open(os.path.join(state, "assign.json")))
    cb = Codebook(dim=centroids.shape[1], seed=SEED)
    cb.centroids = centroids.astype(np.float32); cb._fitted = True; cb.buckets = {}
    for k, ids in assign.items():
        cb.buckets[int(k)] = CentroidBucket(item_ids=list(ids))
    stg = RMSQLiteBackend(os.path.join(state, "cold.db"))
    r = TieredL1Retriever(cb, stg, n_probes=meta["n_probes"], top_k=TOP_K,
                          score_threshold=0.0)
    built = rss_mb()
    return _measure(r, state, "flat", built - base, extra={"K": meta["K"],
                    "n_probes": meta["n_probes"]}, storage=stg)


def role_hier(state):
    from rm.retrieval_tiered_hier import TieredHierRetriever
    from rm.storage.sqlite import RMSQLiteBackend
    base = rss_mb()
    cb, pc, pf = load_hier(state)
    stg = RMSQLiteBackend(os.path.join(state, "cold.db"))
    r = TieredHierRetriever(cb, stg, p_coarse=pc, p_fine=pf, top_k=TOP_K,
                            score_threshold=0.0)
    built = rss_mb()
    return _measure(r, state, "hier", built - base,
                    extra={"Kc": cb.Kc, "Kf": cb.Kf, "p_coarse": pc, "p_fine": pf},
                    storage=stg)


def _measure(r, state, name, rss_delta, extra, storage):
    q, rel = load_queries(state, N_QUERIES_CMP)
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
    storage.close()
    s = {"system": name, "rss_delta_mb": round(rss_delta, 1),
         f"recall@{TOP_K}": recall(hits), **latency_stats(lat),
         "fetch_p50_us": round(float(np.percentile(fetch, 50)), 1),
         "fetch_p95_us": round(float(np.percentile(fetch, 95)), 1),
         "mean_candidates": round(float(np.mean(cand)), 0), **extra}
    return s


ROLES = {"flat": role_flat, "hier": role_hier}


def run_scale(dataset, scale):
    state = os.path.join(WORK, f"{dataset}_{scale}")
    if not os.path.isdir(state) or not os.path.exists(os.path.join(state, "cold.db")):
        print(f"[skip] {state} missing (run tiered_real_bench.py first)")
        return None
    info = build_hier(state)
    print(f"[hier-fit] scale={scale} Kc={info['Kc']} Kf={info['Kf']} "
          f"pc={info['p_coarse']} pf={info['p_fine']} fit={info['fit_sec']}s", flush=True)
    results = []
    for role in ["flat", "hier"]:
        p = subprocess.run([sys.executable, __file__, "--role", role, "--state", state],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if not line:
            print(f"[{role}] FAILED\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
            continue
        results.append(json.loads(line[0][len("RESULT_JSON "):]))
    meta = json.load(open(os.path.join(state, "meta.json")))
    return {"meta": meta, "results": results}


def print_table(block):
    meta, results = block["meta"], block["results"]
    rk = f"recall@{TOP_K}"
    print("\n" + "=" * 92)
    print(f"{meta['dataset']}  N={meta['scale']}   (flat vs hierarchical tiered routing)")
    print("-" * 92)
    hdr = (f"{'system':<7}{'RAM dMB':>9}{rk:>10}{'cands':>9}"
           f"{'p50 ms':>9}{'p95 ms':>9}{'fetch p50 ms':>14}")
    print(hdr); print("-" * 92)
    for r in results:
        print(f"{r['system']:<7}{r['rss_delta_mb']:>9}{r[rk]:>10}"
              f"{int(r['mean_candidates']):>9}{r['p50_us']/1000:>9.1f}"
              f"{r['p95_us']/1000:>9.1f}{r['fetch_p50_us']/1000:>14.1f}")
    f = next((r for r in results if r["system"] == "flat"), None)
    h = next((r for r in results if r["system"] == "hier"), None)
    if f and h:
        print("-" * 92)
        print(f"hier vs flat: candidates {int(f['mean_candidates'])}->{int(h['mean_candidates'])} "
              f"({f['mean_candidates']/max(h['mean_candidates'],1):.1f}x fewer)  |  "
              f"p50 {f['p50_us']/1000:.1f}ms->{h['p50_us']/1000:.1f}ms "
              f"({f['p50_us']/max(h['p50_us'],1):.1f}x faster)  |  "
              f"recall {f[rk]:.4f}->{h[rk]:.4f}")
    print("=" * 92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="msmarco")
    ap.add_argument("--scales", type=int, nargs="*", default=None)
    ap.add_argument("--role", default=None)
    ap.add_argument("--state", default=None)
    args = ap.parse_args()

    if args.role:
        res = ROLES[args.role](args.state)
        print("RESULT_JSON " + json.dumps(res))
        return

    scales = args.scales or (MSMARCO_SCALES if args.dataset == "msmarco" else [10 ** 9])
    blocks = []
    for sc in scales:
        b = run_scale(args.dataset, sc)
        if b:
            blocks.append(b); print_table(b)
    out = os.path.join(WORK, f"results_hier_{args.dataset}.json")
    with open(out, "w") as f:
        json.dump(blocks, f, indent=2)
    print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    main()
