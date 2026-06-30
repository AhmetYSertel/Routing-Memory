#!/usr/bin/env python3
"""Run RM experiments.

Usage:
  python run_all.py                    # run all H1-H7 + A1-A6
  python run_all.py --select H1 H3 A1 # specific experiments only
"""
import os
import sys
import time
import json
import argparse
import importlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

EXPERIMENTS = [
    ("H1", "Codebook Fundamentals",      "h1_codebook.run"),
    ("H2", "Retrieval Quality",           "h2_retrieval.run"),
    ("H3", "Score-Based Filtering",       "h3_filtering.run"),
    ("H4", "Adaptive K Heuristics",       "h4_adaptive_k.run"),
    ("H5", "Drift Detection",             "h5_drift.run"),
    ("H6", "Multi-Encoder Robustness",    "h6_encoders.run"),
    ("H7", "Storage & Latency",           "h7_storage.run"),
    ("A1", "MS-MARCO Passage Retrieval",  "a1_msmarco.run"),
    ("A2", "LoCoMo Conversational Memory","a2_locomo.run"),
    ("A3", "Enrichment Generalization",   "a3_enrichment.run"),
    ("A4", "Million-Scale Scalability",   "a4_million_scale.run"),
    ("A5", "Recall-Latency Pareto",       "a5_pareto.run"),
    ("A6", "Bucket Imbalance Analysis",   "a6_imbalance.run"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="RM v2 Experiment Suite")
    parser.add_argument("--select", nargs="+",
                        help="Run specific experiments by ID (e.g. H1 H3 A1)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.select:
        selected = set(s.upper() for s in args.select)
        to_run = [(eid, name, mod) for eid, name, mod in EXPERIMENTS
                  if eid in selected]
        mode = f"selected: {', '.join(sorted(selected))}"
    else:
        to_run = EXPERIMENTS
        mode = "all (H1-H7 + A1-A6)"

    print("=" * 70)
    print(f"  RM v2 Experiment Suite -- {mode}")
    print(f"  Experiments: {len(to_run)}")
    print("=" * 70)

    results_summary = {}
    total_t0 = time.time()

    for exp_id, name, module_path in to_run:
        full_name = f"{exp_id}: {name}"
        print(f"\n{'-' * 70}")
        print(f"  [{exp_id}] {name}")
        print(f"{'-' * 70}")

        t0 = time.time()
        try:
            mod = importlib.import_module(module_path)
            metrics = mod.run()
            elapsed = time.time() - t0
            results_summary[full_name] = {
                "id": exp_id,
                "status": "OK",
                "time_s": round(elapsed, 1),
            }
            print(f"\n  [OK] {full_name} completed in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            results_summary[full_name] = {
                "id": exp_id,
                "status": "FAILED",
                "error": str(e),
                "time_s": round(elapsed, 1),
            }
            print(f"\n  [FAIL] {full_name} FAILED after {elapsed:.1f}s: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_t0

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY -- Total: {total_elapsed:.1f}s")
    print(f"{'=' * 70}")

    ok = sum(1 for v in results_summary.values() if v["status"] == "OK")
    fail = sum(1 for v in results_summary.values() if v["status"] == "FAILED")

    for name, info in results_summary.items():
        mark = "[OK]" if info["status"] == "OK" else "[FAIL]"
        print(f"  {mark:>6s}  {name:45s}  {info['time_s']:>7.1f}s")

    print(f"\n  Passed: {ok}/{len(to_run)}", end="")
    if fail:
        print(f"  |  Failed: {fail}")
    else:
        print()

    # Save summary — merge with existing summary if using --select
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    summary_path = os.path.join(results_dir, "summary.json")

    # Load existing summary to preserve results from earlier runs
    existing = {}
    if args.select and os.path.exists(summary_path):
        try:
            with open(summary_path) as f:
                existing = json.load(f).get("experiments", {})
        except (json.JSONDecodeError, KeyError):
            existing = {}

    # Merge: new results overwrite existing for same experiment
    merged = {**existing, **results_summary}
    merged_ok = sum(1 for v in merged.values() if v["status"] == "OK")
    merged_fail = sum(1 for v in merged.values() if v["status"] == "FAILED")

    with open(summary_path, "w") as f:
        json.dump({
            "mode": mode,
            "total_time_s": round(total_elapsed, 1),
            "passed": merged_ok,
            "failed": merged_fail,
            "experiments": merged,
        }, f, indent=2)
    print(f"  Summary -> {results_dir}/summary.json")

    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
