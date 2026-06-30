#!/usr/bin/env python3
"""Tiered RM figures — English labels, real measured numbers, fixed layout."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_en")
os.makedirs(OUT, exist_ok=True)

C_DENSE = "#E07A5F"; C_RAM = "#F2CC8F"; C_TIER = "#3D7068"
C_TIER_L = "#81B29A"; C_COLD = "#5B6C8F"; C_GRID = "#D9D9D9"

RAM = {"Dense": 77.6, "RM (RAM-resident)": 111.8, "RM (tiered)": 5.4}
LAT = {
    "Dense": (10599, 11362, 12890),
    "RM (RAM-resident)": (1313, 3061, 3441),
    "RM (tiered)": (3744, 9561, 11693),
}
FETCH_P50, FETCH_P95 = 3289, 8818
MEAN_CAND = 596


def style_ax(ax):
    ax.grid(True, alpha=0.35, color=C_GRID, linewidth=0.7, axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ── Figure 1: tiered architecture ──
def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 6.4); ax.axis("off")

    def box(x, y, w, h, color, title, sub, tcol="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.08,rounding_size=0.12",
                     linewidth=1.4, edgecolor="#2b2b2b", facecolor=color, alpha=0.95))
        ax.text(x+w/2, y+h*0.64, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color=tcol)
        ax.text(x+w/2, y+h*0.28, sub, ha="center", va="center", fontsize=8.5, color=tcol)

    def arrow(x1, y1, x2, y2, col="#2b2b2b"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=15, linewidth=1.5, color=col))

    # Query
    ax.text(0.95, 5.05, "Query", fontsize=11, fontweight="bold", color="#2b2b2b", ha="center")
    ax.add_patch(FancyBboxPatch((0.3, 4.2), 1.4, 0.6,
                 boxstyle="round,pad=0.06,rounding_size=0.1",
                 linewidth=1.2, edgecolor="#2b2b2b", facecolor="#EFEFEF"))
    ax.text(1.0, 4.5, "q  (d=384)", ha="center", va="center", fontsize=9)

    # HOT TIER container
    ax.add_patch(FancyBboxPatch((2.55, 3.0), 5.2, 2.95,
                 boxstyle="round,pad=0.1,rounding_size=0.12",
                 linewidth=1.6, edgecolor=C_TIER, facecolor="#EAF2EF", alpha=0.6))
    ax.text(5.15, 5.62, "HOT TIER  (RAM)", ha="center", fontsize=10.5,
            fontweight="bold", color=C_TIER)
    box(2.8, 3.45, 2.0, 1.45, C_TIER, "Codebook", "K×d centroids\n786 KB")
    box(5.2, 3.45, 2.3, 1.45, C_TIER_L, "Routing Index",
        "buckets → item-id\n(NO embeddings)", tcol="#1a1a1a")

    # COLD TIER container
    ax.add_patch(FancyBboxPatch((2.55, 0.45), 5.2, 1.75,
                 boxstyle="round,pad=0.1,rounding_size=0.12",
                 linewidth=1.6, edgecolor=C_COLD, facecolor="#EDEFF4", alpha=0.7))
    ax.text(4.05, 1.92, "COLD TIER  (disk / SQLite)", ha="center", fontsize=10.5,
            fontweight="bold", color=C_COLD)
    box(3.0, 0.68, 3.5, 0.9, C_COLD, "Full Embeddings",
        "N×d×4 bytes  (read only on demand)")

    # Result (well separated on the right)
    box(8.55, 3.45, 1.6, 1.45, "#2b2b2b", "Result", "rerank → top-k")

    # ── Arrows + labels (labels placed clear of every box/title) ──
    # 1) query → codebook
    arrow(1.7, 4.5, 2.8, 4.2)
    ax.text(2.25, 4.92, "1) compare\ncentroids", ha="center", va="bottom",
            fontsize=8, color="#2b2b2b", style="italic")
    # codebook → routing index (internal)
    arrow(4.8, 4.17, 5.2, 4.17)
    # 4) routing index → result
    arrow(7.5, 4.17, 8.55, 4.17)
    ax.text(8.02, 4.45, "4) rerank", ha="center", va="bottom",
            fontsize=8, color="#2b2b2b", style="italic")
    # 2) routing index → cold (down-right side), label to the RIGHT, clear of title
    arrow(6.8, 3.45, 6.3, 2.2, col=C_COLD)
    ax.text(7.15, 2.75, "2) candidate\nids", ha="left", va="center",
            fontsize=8, color=C_COLD, style="italic")
    # 3) cold → codebook (up-left side), label to the LEFT, clear of title
    arrow(3.2, 2.2, 3.7, 3.45, col=C_COLD)
    ax.text(2.95, 2.75, "3) fetch only\nthese embeddings", ha="right", va="center",
            fontsize=8, color=C_COLD, style="italic")

    ax.text(5.15, 0.1, f"On average only ~{MEAN_CAND} embeddings are read per query "
            f"(instead of N={50000:,})", ha="center", fontsize=8.5,
            style="italic", color="#555")
    fig.savefig(os.path.join(OUT, "fig_architecture.png"))
    plt.close(fig)
    print("→ fig_architecture.png")


# ── Figure 2: RAM footprint ──
def fig_ram():
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    labels = list(RAM.keys()); vals = [RAM[k] for k in labels]
    bars = ax.bar(labels, vals, color=[C_DENSE, C_RAM, C_TIER],
                  edgecolor="#2b2b2b", linewidth=0.8, width=0.6)
    style_ax(ax)
    ax.set_ylabel("Measured RSS — RAM footprint (MB)", fontsize=10)
    ax.set_title("System RAM footprint  (N=50,000, d=384, K=512)",
                 fontsize=11, fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+2, f"{v:.1f} MB",
                ha="center", fontsize=10, fontweight="bold")
    # Dashed reference line at the Dense level, plus a clean double-arrow
    # between the Dense and tiered heights, annotated to the side.
    ax.axhline(77.6, color="#999", linestyle="--", linewidth=0.9, alpha=0.8, zorder=1)
    ax.annotate("", xy=(2, 77.6), xytext=(2, 9.5),
                arrowprops=dict(arrowstyle="<->", color="#444", lw=1.4), zorder=4)
    ax.text(1.5, 44, "14.4×\nless RAM\nvs Dense", fontsize=9.5, color="#444",
            va="center", ha="right", fontweight="bold")
    ax.set_ylim(0, 128)
    fig.savefig(os.path.join(OUT, "fig_ram.png"))
    plt.close(fig)
    print("→ fig_ram.png")


# ── Figure 3: latency distribution ──
def fig_latency():
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    systems = list(LAT.keys()); pcts = ["p50", "p95", "p99"]
    x = np.arange(len(pcts)); w = 0.26
    cols = [C_DENSE, C_RAM, C_TIER]
    for i, s in enumerate(systems):
        vals = [v/1000 for v in LAT[s]]
        b = ax.bar(x+(i-1)*w, vals, w, label=s, color=cols[i],
                   edgecolor="#2b2b2b", linewidth=0.7)
        for bar, v in zip(b, vals):
            ax.text(bar.get_x()+bar.get_width()/2, v+0.2, f"{v:.1f}",
                    ha="center", fontsize=7.5)
    style_ax(ax)
    ax.set_xticks(x); ax.set_xticklabels(pcts, fontsize=10)
    ax.set_ylabel("Query latency (ms)", fontsize=10)
    ax.set_title("Query latency — cold-tier fetch included for the tiered system",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_ylim(0, 15)
    fig.savefig(os.path.join(OUT, "fig_latency.png"))
    plt.close(fig)
    print("→ fig_latency.png")


# ── Figure 4: Pareto (fixed clipping) ──
def fig_pareto():
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    pts = {
        "Dense": (77.6, 10.599, C_DENSE, (0, 0.65), "center"),
        "RM (RAM-resident)": (111.8, 1.313, C_RAM, (8, 0.55), "left"),
        "RM (tiered)": (5.4, 3.744, C_TIER, (-6, 0.6), "right"),
    }
    for name, (ram, lat, col, (dx, dy), ha) in pts.items():
        ax.scatter(ram, lat, s=240, color=col, edgecolor="#2b2b2b",
                   linewidth=1.2, zorder=3)
        ax.annotate(name, (ram, lat), (ram+dx, lat+dy), fontsize=9.5,
                    ha=ha, fontweight="bold")
    style_ax(ax)
    ax.grid(True, alpha=0.35, color=C_GRID, axis="both")
    ax.set_xlabel("RAM footprint (MB) — lower is better →", fontsize=10)
    ax.set_ylabel("Latency p50 (ms) — lower is better ↓", fontsize=10)
    ax.set_title("RAM–latency Pareto frontier  (three systems, R@5 = 1.0 fixed)",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(125, -8)   # inverted, with margin so labels don't clip
    ax.set_ylim(-0.4, 13)
    ax.text(5.4, 3.744+1.5, "corner point:\nleast RAM,\nacceptable latency",
            fontsize=8, color=C_TIER, ha="right", style="italic")
    fig.savefig(os.path.join(OUT, "fig_pareto.png"))
    plt.close(fig)
    print("→ fig_pareto.png")


# ── Figure 5: latency breakdown ──
def fig_breakdown():
    fig, ax = plt.subplots(figsize=(7.8, 3.0))
    total = 3.744; fetch = FETCH_P50/1000; rr = total-fetch
    ax.barh(["Tiered RM\n(p50)"], [rr], color=C_TIER_L, edgecolor="#2b2b2b",
            label="routing + rerank", height=0.5)
    ax.barh(["Tiered RM\n(p50)"], [fetch], left=[rr], color=C_COLD,
            edgecolor="#2b2b2b", label="cold-tier fetch", height=0.5)
    ax.text(rr/2, 0, f"{rr:.2f} ms", ha="center", va="center", fontsize=9, color="#1a1a1a")
    ax.text(rr+fetch/2, 0, f"{fetch:.2f} ms", ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")
    ax.set_xlabel("Latency (ms)", fontsize=10)
    ax.set_title("Tiered latency breakdown — cold-tier fetch dominates",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(True, alpha=0.3, axis="x")
    fig.savefig(os.path.join(OUT, "fig_breakdown.png"))
    plt.close(fig)
    print("→ fig_breakdown.png")


if __name__ == "__main__":
    fig_architecture(); fig_ram(); fig_latency(); fig_pareto(); fig_breakdown()
    print("Done:", OUT)
