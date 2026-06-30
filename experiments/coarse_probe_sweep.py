#!/usr/bin/env python3
"""Experiment 2 — closing the hierarchical recall gap with generous coarse probing.

The worst point in §3.4 is N=1M: flat recall@10 0.820 -> hierarchical 0.734 (a
~9-point loss). The paper conjectures "more generous coarse probing" can recover
it. This sweep measures that directly.

Only ONE variable changes: p_coarse (how many coarse regions are probed). p_fine
is held at its default (32). The claim under test (codebook_hier.default_probes):
raising p_coarse only WIDENS the fine-bucket selection pool, it does NOT add to
the reranked count, because the reranked set is p_fine * mean_occupancy. So if
the conjecture holds we should see recall climb toward the flat 0.820 while the
candidate count (= cold-read size = latency) stays near-flat far below the flat
quantizer's ~59k.

At N=1M, Kc=88, so the sweep {22 (current), 44 (x2), 88 (x4)} runs from the
default up to "probe every coarse region" — the most generous coarse setting
possible. If even p_coarse=Kc cannot reach 0.820, that is itself the finding:
coarse probing alone cannot close the gap and the loss lives in fine assignment
(motivating residual-aware fine assignment instead).

Reuses _tiered_real/msmarco_1000000/ (cold.db + hier_state.npz already built by
tiered_hier_bench.py); nothing is re-fit. Same cold store, same query set, same
500-query/100-warmup protocol as the hier comparison, so the p_coarse=22 row
reproduces the paper's 0.734 reference and validates the harness before the
x2/x4 rows are trusted.

Each p_coarse runs in its OWN subprocess (RSS isolation; same convention).

Run:
  python coarse_probe_sweep.py                          (default 1M)
  python coarse_probe_sweep.py --scale 1000000
  python coarse_probe_sweep.py --role 44 --state DIR    (internal: role = p_coarse)
"""
import os, sys, json, time, argparse, subprocess, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

WORK = os.path.join(HERE, "_tiered_real")
REAL = os.path.join(HERE, "_real_data")
HIER_STATE = "hier_state.npz"
TOP_K = 10
N_WARMUP = 100
N_QUERIES_CMP = 500          # same as tiered_hier_bench, so p_coarse=22 anchors to 0.734
SEED = 42

# flat / hier references already in hand (Table 4, N=1M) for context rows
REF_FLAT_1M = {"routing": "flat", "p_coarse": None, "recall@10": 0.820,
               "mean_candidates": 58932, "p50_ms": 517.3, "p95_ms": 710.0}


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / (1024 * 1024)


def load_hier(state):
    from rm.codebook_hier import HierCodebook
    d = np.load(os.path.join(state, HIER_STATE), allow_pickle=True)
    region_fine = {int(k): v for k, v in json.loads(str(d["region_fine"])).items()}
    buckets = {int(k): v for k, v in json.loads(str(d["buckets"])).items()}
    st = {"coarse_centroids": d["coarse"], "fine_centroids": d["fine"],
          "fine_region": d["fine_region"], "region_fine": region_fine,
          "buckets": buckets}
    cb = HierCodebook.from_state(st, int(d["dim"]), seed=SEED)
    p_coarse_default = int(d["p_coarse"]); p_fine = int(d["p_fine"])
    return cb, p_coarse_default, p_fine


def load_queries(state, limit):
    d = np.load(os.path.join(state, "queries.npz"), allow_pickle=True)
    q = d["q"]; rel = list(d["rel"])
    keep = N_WARMUP + limit
    return q[:keep], rel[:keep]


def measure(state, p_coarse, p_fine_override=None):
    from rm.retrieval_tiered_hier import TieredHierRetriever
    from rm.storage.sqlite import RMSQLiteBackend

    base = rss_mb()
    cb, _pc_default, p_fine = load_hier(state)
    if p_fine_override is not None:
        p_fine = min(p_fine_override, cb.Kf)
    p_coarse = min(p_coarse, cb.Kc)
    stg = RMSQLiteBackend(os.path.join(state, "cold.db"))
    r = TieredHierRetriever(cb, stg, p_coarse=p_coarse, p_fine=p_fine,
                            top_k=TOP_K, score_threshold=0.0)
    built = rss_mb()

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
    stg.close()

    lat = np.array(lat)
    return {
        "routing": "hier",
        "p_coarse": int(p_coarse),
        "p_fine": int(p_fine),
        "Kc": int(cb.Kc),
        "Kf": int(cb.Kf),
        "rss_delta_mb": round(built - base, 1),
        f"recall@{TOP_K}": round(float(np.mean(hits)), 4),
        "mean_candidates": round(float(np.mean(cand)), 0),
        "p50_ms": round(float(np.percentile(lat, 50)) / 1000, 1),
        "p95_ms": round(float(np.percentile(lat, 95)) / 1000, 1),
        "fetch_p50_ms": round(float(np.percentile(fetch, 50)) / 1000, 1),
        "n_test": int(len(test)),
    }


def hardware():
    import psutil
    return {
        "cpu": platform.processor() or "unknown",
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "disk": os.environ.get("RM_DISK", "NVMe SSD (KIOXIA EXCERIA PRO, drive C)"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=1_000_000)
    ap.add_argument("--dataset", default="msmarco")
    ap.add_argument("--multipliers", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--role", type=int, default=None)   # p_coarse value
    ap.add_argument("--pfine", type=int, default=None)  # p_fine override (diagnostic)
    ap.add_argument("--fine-sweep", type=int, nargs="*", default=None,
                    help="diagnostic: sweep p_fine at fixed generous p_coarse=Kc")
    ap.add_argument("--state", default=None)
    args = ap.parse_args()

    if args.role is not None:
        print("RESULT_JSON " + json.dumps(
            measure(args.state, args.role, p_fine_override=args.pfine)))
        return

    if args.fine_sweep is not None:
        run_fine_sweep(args)
        return

    state = os.path.join(WORK, f"{args.dataset}_{args.scale}")
    if not os.path.isdir(state) or not os.path.exists(os.path.join(state, HIER_STATE)):
        print(f"[error] {state}/{HIER_STATE} missing — run tiered_hier_bench.py "
              f"for this scale first")
        sys.exit(1)

    cb, pc_default, p_fine = load_hier(state)
    Kc = cb.Kc
    del cb
    # sweep = default p_coarse * multipliers, clamped to Kc, de-duplicated
    sweep = sorted({min(pc_default * m, Kc) for m in args.multipliers})

    hw = hardware()
    meta = json.load(open(os.path.join(state, "meta.json")))
    print(f"[hw] {hw['cpu']} | {hw['ram_gb']}GB RAM | disk={hw['disk']} | "
          f"py{hw['python']} np{hw['numpy']}", flush=True)
    print(f"[setup] {args.dataset} N={meta['scale']} Kc={Kc} Kf={cb_kf(state)} "
          f"p_fine={p_fine} default p_coarse={pc_default} sweep={sweep} "
          f"queries={N_QUERIES_CMP} warmup={N_WARMUP} seed={SEED}", flush=True)

    results = []
    for pc in sweep:
        p = subprocess.run([sys.executable, __file__, "--role", str(pc), "--state", state],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if not line:
            print(f"[p_coarse={pc}] FAILED\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
            continue
        row = json.loads(line[0][len("RESULT_JSON "):])
        results.append(row)
        tag = " (default, anchors to 0.734)" if pc == pc_default else ""
        print(f"[p_coarse={pc}{tag}] recall@10={row['recall@10']} "
              f"cands={int(row['mean_candidates'])} p50={row['p50_ms']}ms", flush=True)

    # table
    print("\n" + "=" * 80)
    print(f"Coarse-probe sweep — closing the hier recall gap   ({args.dataset} N={meta['scale']})")
    print("-" * 80)
    print(f"{'routing':<12}{'p_coarse':>9}{'recall@10':>11}{'cands':>9}"
          f"{'p50 ms':>9}{'p95 ms':>9}"); print("-" * 80)
    print(f"{'flat (ref)':<12}{'-':>9}{REF_FLAT_1M['recall@10']:>11}"
          f"{REF_FLAT_1M['mean_candidates']:>9}{REF_FLAT_1M['p50_ms']:>9}"
          f"{REF_FLAT_1M['p95_ms']:>9}")
    for r in results:
        print(f"{'hier':<12}{r['p_coarse']:>9}{r['recall@10']:>11}"
              f"{int(r['mean_candidates']):>9}{r['p50_ms']:>9}{r['p95_ms']:>9}")
    print("-" * 80)
    if results:
        lo, hi = results[0], results[-1]
        print(f"recall {lo['recall@10']} (p_coarse={lo['p_coarse']}) -> "
              f"{hi['recall@10']} (p_coarse={hi['p_coarse']})  |  flat ceiling "
              f"{REF_FLAT_1M['recall@10']}  |  candidates {int(lo['mean_candidates'])}->"
              f"{int(hi['mean_candidates'])} (flat={REF_FLAT_1M['mean_candidates']})")
        gap0 = REF_FLAT_1M["recall@10"] - lo["recall@10"]
        gap1 = REF_FLAT_1M["recall@10"] - hi["recall@10"]
        print(f"gap to flat: {gap0:.3f} -> {gap1:.3f}  "
              f"({(1 - gap1/max(gap0,1e-9))*100:.0f}% of the gap closed)")
    print("=" * 80)

    out = {"experiment": "coarse_probe_sweep", "hardware": hw, "meta": meta,
           "seed": SEED, "n_queries": N_QUERIES_CMP, "n_warmup": N_WARMUP,
           "p_fine": p_fine, "ref_flat": REF_FLAT_1M, "results": results}
    out_path = os.path.join(WORK, f"results_coarse_sweep_{args.dataset}_{args.scale}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


def cb_kf(state):
    d = np.load(os.path.join(state, HIER_STATE), allow_pickle=True)
    return int(np.asarray(d["fine"]).shape[0])


def run_fine_sweep(args):
    """Diagnostic addendum: since p_coarse leaves recall flat, the loss must live
    in the fine layer. Hold p_coarse at Kc (every region probed, maximal pool) and
    sweep p_fine to locate the actual recall lever and its candidate/latency cost.
    """
    state = os.path.join(WORK, f"{args.dataset}_{args.scale}")
    if not os.path.isdir(state) or not os.path.exists(os.path.join(state, HIER_STATE)):
        print(f"[error] {state}/{HIER_STATE} missing")
        sys.exit(1)
    cb, pc_default, p_fine_default = load_hier(state)
    Kc, Kf = cb.Kc, cb.Kf
    del cb
    sweep = sorted({min(pf, Kf) for pf in args.fine_sweep})
    meta = json.load(open(os.path.join(state, "meta.json")))
    hw = hardware()
    print(f"[hw] {hw['cpu']} | {hw['ram_gb']}GB RAM | disk={hw['disk']}", flush=True)
    print(f"[fine-sweep] N={meta['scale']} Kc={Kc} Kf={Kf} p_coarse=Kc({Kc}) "
          f"p_fine sweep={sweep} (default {p_fine_default}) queries={N_QUERIES_CMP}",
          flush=True)

    results = []
    for pf in sweep:
        p = subprocess.run([sys.executable, __file__, "--role", str(Kc),
                            "--pfine", str(pf), "--state", state],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
        if not line:
            print(f"[p_fine={pf}] FAILED\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
            continue
        row = json.loads(line[0][len("RESULT_JSON "):])
        results.append(row)
        print(f"[p_fine={pf}] recall@10={row['recall@10']} "
              f"cands={int(row['mean_candidates'])} p50={row['p50_ms']}ms", flush=True)

    print("\n" + "=" * 80)
    print(f"p_fine sweep (p_coarse=Kc fixed) — locating the recall lever  (N={meta['scale']})")
    print("-" * 80)
    print(f"{'p_fine':>8}{'recall@10':>11}{'cands':>9}{'p50 ms':>9}{'p95 ms':>9}")
    print("-" * 80)
    print(f"{'flat':>8}{REF_FLAT_1M['recall@10']:>11}{REF_FLAT_1M['mean_candidates']:>9}"
          f"{REF_FLAT_1M['p50_ms']:>9}{REF_FLAT_1M['p95_ms']:>9}   <- ceiling")
    for r in results:
        print(f"{r['p_fine']:>8}{r['recall@10']:>11}{int(r['mean_candidates']):>9}"
              f"{r['p50_ms']:>9}{r['p95_ms']:>9}")
    print("=" * 80)

    out = {"experiment": "fine_probe_sweep_diagnostic", "hardware": hw, "meta": meta,
           "seed": SEED, "n_queries": N_QUERIES_CMP, "p_coarse_fixed": Kc,
           "ref_flat": REF_FLAT_1M, "results": results}
    out_path = os.path.join(WORK, f"results_fine_sweep_{args.dataset}_{args.scale}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
