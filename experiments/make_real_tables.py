#!/usr/bin/env python3
r"""Generate LaTeX tables + a markdown summary from the real-encoder results.

Reads whatever exists under _tiered_real/:
  results_msmarco.json        3-system scale curve (dense/ram_rm/tiered_rm)
  results_locomo.json         3-system at native LoCoMo scale
  results_hier_msmarco.json   flat-vs-hier tiered comparison
and writes:
  _tiered_real/tables.tex     \input-able LaTeX (one table per available result)
  _tiered_real/SUMMARY.md     human-readable digest

Safe to run repeatedly; tables for missing inputs are skipped. No heavy compute.
Run: python make_real_tables.py
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "_tiered_real")


def load(name):
    p = os.path.join(WORK, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _get(results, system):
    return next((r for r in results if r["system"] == system), None)


def fmt_n(n):
    return f"{n/1000:.0f}K" if n < 1_000_000 else f"{n/1_000_000:.1f}M"


def ms(us):
    """Latency in ms with precision that survives sub-millisecond values."""
    v = us / 1000.0
    if v < 1:
        return f"{v:.3f}"
    if v < 10:
        return f"{v:.2f}"
    return f"{v:.1f}"


# ── LaTeX: 3-system scale curve ─────────────────────────────────────────
def tex_curve(blocks, label, caption):
    if not blocks:
        return ""
    rk = f"recall@{blocks[0]['meta']['top_k']}"
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\small",
        r"\begin{tabular}{l r r r r r}",
        r"\toprule",
        r"$N$ & system & RAM (MB) & " + rk.replace("@", r"@") +
        r" & p50 (ms) & RAM red. \\",
        r"\midrule",
    ]
    for b in blocks:
        meta, results = b["meta"], b["results"]
        d = _get(results, "dense"); rr = _get(results, "ram_rm"); t = _get(results, "tiered_rm")
        n = fmt_n(meta["scale"])
        red = (d["rss_delta_mb"] / t["rss_delta_mb"]) if (d and t and t["rss_delta_mb"] > 0) else float("nan")
        rows = [("dense", d), ("RM-RAM", rr), ("RM-tiered", t)]
        for i, (nm, r) in enumerate(rows):
            if r is None:
                continue
            ncell = n if i == 0 else ""
            redcell = (f"{red:.1f}$\\times$" if i == 2 and red == red else "")
            lines.append(
                f"{ncell} & {nm} & {r['rss_delta_mb']:.1f} & {r[rk]:.4f} & "
                f"{ms(r['p50_us'])} & {redcell} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ── LaTeX: flat-vs-hier ─────────────────────────────────────────────────
def tex_hier(blocks, label, caption):
    if not blocks:
        return ""
    rk = "recall@10"
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\small",
        r"\begin{tabular}{l l r r r r}",
        r"\toprule",
        r"$N$ & routing & cands & " + rk + r" & p50 (ms) & p95 (ms) \\",
        r"\midrule",
    ]
    for b in blocks:
        meta, results = b["meta"], b["results"]
        f = _get(results, "flat"); h = _get(results, "hier")
        n = fmt_n(meta["scale"])
        for i, (nm, r) in enumerate([("flat", f), ("hierarchical", h)]):
            if r is None:
                continue
            ncell = n if i == 0 else ""
            lines.append(
                f"{ncell} & {nm} & {int(r['mean_candidates'])} & {r[rk]:.4f} & "
                f"{ms(r['p50_us'])} & {ms(r['p95_us'])} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# ── Markdown digest ─────────────────────────────────────────────────────
def md_curve(blocks, title):
    if not blocks:
        return f"### {title}\n\n_(no results yet)_\n"
    rk = f"recall@{blocks[0]['meta']['top_k']}"
    out = [f"### {title}\n",
           f"| N | system | RAM ΔMB | {rk} | p50 ms | p95 ms | RAM red. |",
           "|---|---|---|---|---|---|---|"]
    for b in blocks:
        meta, results = b["meta"], b["results"]
        d = _get(results, "dense"); t = _get(results, "tiered_rm")
        red = (d["rss_delta_mb"]/t["rss_delta_mb"]) if (d and t and t["rss_delta_mb"]>0) else 0
        for nm, key in [("dense", "dense"), ("ram_rm", "ram_rm"), ("tiered_rm", "tiered_rm")]:
            r = _get(results, key)
            if r is None:
                continue
            redcell = f"{red:.1f}x" if key == "tiered_rm" else ""
            out.append(f"| {fmt_n(meta['scale'])} | {nm} | {r['rss_delta_mb']:.1f} | "
                       f"{r[rk]:.4f} | {ms(r['p50_us'])} | {ms(r['p95_us'])} | {redcell} |")
    return "\n".join(out) + "\n"


def md_hier(blocks, title):
    if not blocks:
        return f"### {title}\n\n_(no results yet)_\n"
    out = [f"### {title}\n",
           "| N | routing | candidates | recall@10 | p50 ms | p95 ms |",
           "|---|---|---|---|---|---|"]
    for b in blocks:
        meta, results = b["meta"], b["results"]
        for key in ["flat", "hier"]:
            r = _get(results, key)
            if r is None:
                continue
            out.append(f"| {fmt_n(meta['scale'])} | {key} | {int(r['mean_candidates'])} | "
                       f"{r['recall@10']:.4f} | {ms(r['p50_us'])} | {ms(r['p95_us'])} |")
    return "\n".join(out) + "\n"


def main():
    curve = load("results_msmarco.json")
    loco = load("results_locomo.json")
    hier = load("results_hier_msmarco.json")

    tex = []
    tex.append(tex_curve(curve, "tab:real-curve",
        "Tiered RM on real MS-MARCO/MiniLM embeddings across scale. Resident RAM, "
        "set-based recall@10, and median query latency (fetch-inclusive), each system "
        "measured in an isolated subprocess. RM-RAM and RM-tiered share one codebook and "
        "differ only in embedding residency, so their recall is identical."))
    tex.append(tex_curve(loco, "tab:real-locomo",
        "Tiered RM on real LoCoMo conversational embeddings at native scale."))
    tex.append(tex_hier(hier, "tab:hier",
        "Flat vs.\\ hierarchical (two-level) tiered routing on MS-MARCO, reranking against "
        "the identical cold store and query set. The two-level codebook holds the reranked "
        "candidate count near-constant ($\\sim$4.2--4.8k) as $N$ grows from $10^5$ to $10^6$, "
        "while the flat count grows $\\sim$9$\\times$; median latency therefore stays near-flat "
        "(an $11.2\\times$ speedup at $10^6$) at a modest recall cost that widens with scale."))
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t for t in tex if t))
    print("-> _tiered_real/tables.tex")

    md = ["# Real-encoder tiered results\n",
          md_curve(curve, "MS-MARCO scale curve (real MiniLM embeddings)"),
          md_curve(loco, "LoCoMo (native scale)"),
          md_hier(hier, "Flat vs hierarchical tiered routing (MS-MARCO)")]
    with open(os.path.join(WORK, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("-> _tiered_real/SUMMARY.md")


if __name__ == "__main__":
    main()
