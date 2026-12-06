#!/usr/bin/env python3
"""SPU-network co-scheduling figure for four platforms (L40S, RTX PRO 6000, A100, B200), self-contained (needs only
matplotlib; the data is in this file).  Bars: lane utilisation (%), serial and co-scheduled, of the SPU lane and of the
network lane; arrows: the gain in percentage points; circles: throughput (million OLE correlations per second), serial
(open) and co-scheduled (filled), on the right axis.  Each platform is sampled on four network latencies around its own
crossover alpha* (network lane = SPU lane).
Usage: python3 plot_cosched_4gpu_standalone.py [OUT_BASENAME]   -> OUT.png, OUT.pdf"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.lines import Line2D

SPU_L, SPU_D, NET_L, NET_D, TP_C = "#b9cfe2", "#2E6F9E", "#eccdd0", "#C1666B", "#111111"
fmt = lambda us: f"{us:.0f} µs" if us < 1000 else f"{us / 1000:.1f} ms"
# (name, built SPUs, alpha* ms, sampled network latencies us,
#  per latency: (SPU serial %, network serial %, SPU co-scheduled %, network co-scheduled %),
#  per latency: (throughput serial, throughput co-scheduled) in M OLE / s)
DATA = [
    ("L40S", 384, 11.965, [5000, 10000, 15000, 20000],
     [(65.1, 27.2, 93.1, 38.9), (49.6, 41.5, 74.9, 62.6), (40.4, 50.7, 60.5, 75.8), (34.2, 57.2, 50.8, 85.0)],
     [(9.50, 13.58), (7.24, 10.92), (5.90, 8.82), (4.99, 7.41)]),
    ("RTX PRO 6000", 1024, 5.033, [2000, 4000, 6000, 8000],
     [(65.7, 26.1, 92.8, 36.9), (50.4, 40.0, 75.0, 59.6), (41.2, 49.2, 61.0, 72.8), (35.1, 55.7, 51.8, 82.3)],
     [(25.22, 35.62), (19.35, 28.80), (15.84, 23.44), (13.46, 19.87)]),
    ("A100", 1280, 3.670, [1500, 3000, 4500, 6000],
     [(65.6, 26.8, 93.4, 38.2), (50.2, 41.0, 75.6, 61.8), (40.9, 50.2, 61.3, 75.1), (34.7, 56.7, 51.6, 84.3)],
     [(31.20, 44.41), (23.85, 35.94), (19.47, 29.13), (16.50, 24.52)]),
    ("B200", 4096, 1.368, [500, 1000, 1500, 2000],
     [(66.8, 24.4, 93.2, 34.1), (51.7, 37.8, 76.1, 55.6), (42.6, 46.7, 62.5, 68.5), (36.4, 53.2, 53.4, 78.1)],
     [(100.08, 139.58), (77.50, 114.00), (63.86, 93.64), (54.54, 80.00)]),
]

fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.5), gridspec_kw=dict(wspace=0.36, hspace=0.62, left=0.065, right=0.935, top=0.985, bottom=0.2))
bw = 0.19; off = (-0.30, -0.10, 0.10, 0.30)                    # SPU serial, SPU co-sched, network serial, network co-sched
for ax, (name, built, astar, al, U, T), let in zip(axes.flat, DATA, "abcd"):
    tx = ax.twinx(); tmax = 1.45 * max(t[1] for t in T)
    for i, (u, tp) in enumerate(zip(U, T)):
        for j, (v, c, ec) in enumerate(((u[0], SPU_L, SPU_L), (u[2], SPU_D, "black"), (u[1], NET_L, NET_L), (u[3], NET_D, "black"))):
            ax.bar(i + off[j], v, bw, color=c, edgecolor=ec, linewidth=0.4, zorder=3)
        for (j0, j1, v0, v1, c) in ((0, 1, u[0], u[2], "#1f3fbf"), (2, 3, u[1], u[3], "#c62828")):          # serial -> co-scheduled: arrow and the gain in points
            ax.add_patch(FancyArrowPatch((i + off[j0], v0 + 1.5), (i + off[j1], v1 + 1.5), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=5, lw=0.7, color="black", zorder=6))
            ax.text(i + (off[j0] + off[j1]) / 2 - 0.02, max(v0, v1) + 9, f"+{v1 - v0:.0f}%", fontsize=5.2, color=c, ha="center", va="bottom", zorder=7)
        tx.plot([i - 0.20, i + 0.49], [tp[0], tp[1]], "-", color=TP_C, lw=0.8, zorder=8)
        tx.plot([i - 0.20], [tp[0]], "o", ms=3.4, mfc="white", mec=TP_C, mew=0.9, zorder=9); tx.plot([i + 0.49], [tp[1]], "o", ms=3.4, mfc=TP_C, mec=TP_C, mew=0.9, zorder=9)
    ax.set_ylim(0, 132); ax.set_yticks([0, 50, 100]); ax.set_xlim(-0.62, len(al) - 0.38); ax.set_xticks(range(len(al))); ax.set_xticklabels([fmt(a) for a in al], fontsize=6.8)
    ax.text(-0.02, -0.075, "Net. Lat", transform=ax.transAxes, fontsize=6.2, weight="bold", ha="right", va="top")
    ax.set_xlabel(f"({let}) {name}, {built} SPUs, " + r"$\alpha^*$" + f" = {astar:.2f} ms", fontsize=7.2, labelpad=3)
    ax.tick_params(labelsize=6.6, pad=1.5); ax.set_axisbelow(True)
    for sp in ("top",): ax.spines[sp].set_visible(False); tx.spines[sp].set_visible(False)
    tx.set_ylim(0, tmax); tx.tick_params(labelsize=6.2, pad=1.2); tx.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
for r in range(2):
    axes[r][0].set_ylabel("lane utilization (%)", fontsize=7.2, labelpad=2); axes[r][1].get_shared_x_axes()
    fig.text(0.985, axes[r][1].get_position().y0 + axes[r][1].get_position().height / 2, "Throughput  M OLE / s", rotation=90, fontsize=6.8, ha="center", va="center")
    fig.text(0.492, axes[r][0].get_position().y0 + axes[r][0].get_position().height / 2, "Throughput  M OLE / s", rotation=90, fontsize=6.8, ha="center", va="center")
hs = [Patch(facecolor=SPU_L, edgecolor=SPU_L, label="SPU, serial"), Patch(facecolor=SPU_D, edgecolor="black", linewidth=0.4, label="SPU, co-sched"), Patch(facecolor=NET_L, edgecolor=NET_L, label="Net serial"),
      Patch(facecolor=NET_D, edgecolor="black", linewidth=0.4, label="Net co-sched"), Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=TP_C, mew=0.9, label="throughput, serial"),
      Line2D([], [], ls="none", marker="o", ms=3.4, mfc=TP_C, mec=TP_C, mew=0.9, label="throughput, co-sched")]
fig.legend(handles=hs, fontsize=6.4, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, columnspacing=1.3, handlelength=1.2, handletextpad=0.4)
out = sys.argv[1] if len(sys.argv) > 1 else "cosched_4gpu"
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote", out + ".png", out + ".pdf")
