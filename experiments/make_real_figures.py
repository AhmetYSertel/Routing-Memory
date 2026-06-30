#!/usr/bin/env python3
"""Figures for the real-encoder tiered benchmark (tiered_real_bench.py output).

Reads _tiered_real/results_msmarco.json (a list of per-scale blocks) and renders:
  fig_real_ram.png      RAM delta vs N, three systems (log-log)
  fig_real_recall.png   recall@K vs N, dense (exact) vs tiered_rm (routed) -> parity
  fig_real_latency.png  p50 / p95 query latency vs N, dense vs tiered_rm

Run: python make_real_figures.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "_tiered_real")
OUT = os.path.join(HERE, "figures_real")

C = {"dense": "#FF5722", "ram_rm": "#9C27B0", "tiered_rm": "#2196F3"}
LBL = {"dense": "Dense (exact, RAM)", "ram_rm": "RM-RAM (routed, RAM)",
       "tiered_rm": "RM-tiered (routed, cold)"}


def _style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
                         "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight"})


def load(dataset):
    p = os.path.join(WORK, f"results_{dataset}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def series(blocks, system, field):
    xs, ys = [], []
    for b in blocks:
        r = next((x for x in b["results"] if x["system"] == system), None)
        if r and field in r:
            xs.append(b["meta"]["scale"]); ys.append(r[field])
    return np.array(xs), np.array(ys)


def fig_ram(blocks, rk):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sys_ in ["dense", "ram_rm", "tiered_rm"]:
        x, y = series(blocks, sys_, "rss_delta_mb")
        if len(x):
            ax.plot(x, y, "o-", color=C[sys_], label=LBL[sys_], lw=2, ms=6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("corpus size N (passages)")
    ax.set_ylabel("resident RAM delta (MB)")
    ax.set_title("RAM footprint vs scale (real MS-MARCO/MiniLM)")
    ax.legend(); fig.savefig(os.path.join(OUT, "fig_real_ram.png")); plt.close(fig)
    print("-> fig_real_ram.png")


def fig_recall(blocks, rk):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sys_ in ["dense", "tiered_rm"]:
        x, y = series(blocks, sys_, rk)
        if len(x):
            ax.plot(x, y, "o-", color=C[sys_], label=LBL[sys_], lw=2, ms=6)
    ax.set_xscale("log")
    ax.set_xlabel("corpus size N (passages)")
    ax.set_ylabel(rk)
    ax.set_title("Recall parity: routed tiered vs exact dense")
    ax.legend(); fig.savefig(os.path.join(OUT, "fig_real_recall.png")); plt.close(fig)
    print("-> fig_real_recall.png")


def fig_latency(blocks, rk):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for sys_, style in [("dense", "o-"), ("tiered_rm", "s-")]:
        x, y50 = series(blocks, sys_, "p50_us")
        _, y95 = series(blocks, sys_, "p95_us")
        if len(x):
            ax.plot(x, y50 / 1000, style, color=C[sys_], lw=2, ms=6,
                    label=f"{LBL[sys_]} p50")
            ax.plot(x, y95 / 1000, style, color=C[sys_], lw=1, ms=4, alpha=0.4,
                    label=f"{LBL[sys_]} p95")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("corpus size N (passages)")
    ax.set_ylabel("query latency (ms)")
    ax.set_title("Query latency vs scale (fetch-inclusive)")
    ax.legend(fontsize=8); fig.savefig(os.path.join(OUT, "fig_real_latency.png")); plt.close(fig)
    print("-> fig_real_latency.png")


def main():
    _style()
    os.makedirs(OUT, exist_ok=True)
    blocks = load("msmarco")
    if not blocks:
        print("no results_msmarco.json yet; run tiered_real_bench.py --dataset msmarco")
        return
    rk = f"recall@{blocks[0]['meta']['top_k']}"
    fig_ram(blocks, rk)
    fig_recall(blocks, rk)
    fig_latency(blocks, rk)


if __name__ == "__main__":
    main()
