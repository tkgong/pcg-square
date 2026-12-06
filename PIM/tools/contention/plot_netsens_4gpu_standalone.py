#!/usr/bin/env python3
"""Network co-scheduling sensitivity for four platforms (L40S, RTX PRO 6000, A100, B200), self-contained (needs only
matplotlib; the data is in this file).  Speedup over the serial GPU baseline (= 1, dotted) against the network bandwidth,
geomean over the cells: dashed = the GPU baseline co-scheduled with the network, solid = PCG^2 co-scheduled.
Usage: python3 plot_netsens_4gpu_standalone.py [OUT_BASENAME]   -> OUT.png, OUT.pdf"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D

BW = [40e6, 100e6, 200e6, 400e6, 1e9, 2e9, 4e9, 10e9, 20e9, 40e9]          # bit/s
fb = lambda b: f"{b / 1e9:g}G" if b >= 1e9 else f"{b / 1e6:g}M"
# (name, colour, marker, GPU co-scheduled per bandwidth, PCG^2 co-scheduled per bandwidth); both over the serial GPU baseline
DATA = [
    ("L40S", "#C8322B", "o", [1.331, 1.307, 1.264, 1.220, 1.145, 1.082, 1.043, 1.018, 1.009, 1.005],
                             [1.84, 2.12, 2.26, 2.35, 2.41, 2.38, 2.31, 2.26, 2.24, 2.23]),
    ("RTX PRO 6000", "#7e22ce", "^", [1.311, 1.343, 1.321, 1.286, 1.210, 1.149, 1.087, 1.037, 1.019, 1.009],
                                     [1.61, 1.99, 2.30, 2.57, 2.84, 2.92, 2.94, 2.85, 2.81, 2.78]),
    ("A100", "#15803d", "D", [1.320, 1.296, 1.265, 1.231, 1.172, 1.108, 1.057, 1.024, 1.012, 1.006],
                             [2.07, 2.86, 3.55, 4.25, 5.07, 5.56, 5.88, 5.89, 5.83, 5.79]),
    ("B200", "#2B7BBA", "s", [1.295, 1.321, 1.319, 1.295, 1.233, 1.178, 1.111, 1.047, 1.024, 1.012],
                             [1.57, 2.17, 2.90, 3.89, 5.60, 6.91, 7.90, 8.71, 8.96, 8.94]),
]

fig, axes = plt.subplots(len(DATA), 1, figsize=(3.5, 4.3), sharex=True, gridspec_kw=dict(left=0.13, right=0.985, top=0.935, bottom=0.095, hspace=0.13))
for ax, (name, col, mk, gc, pc) in zip(axes, DATA):
    ax.axhline(1.0, color="0.35", lw=0.9, ls=":", zorder=2)
    ax.plot(BW, gc, "--", marker=mk, ms=3.6, lw=1.1, color=col, mfc="white", mec=col, mew=1.0, zorder=3)
    ax.plot(BW, pc, "-", marker=mk, ms=3.6, lw=1.4, color=col, mec="black", mew=0.3, zorder=4)
    top = max(pc); step = 0.5 if top < 3.5 else 1 if top < 6 else 2
    ax.set_ylim(0.75, top * 1.24); ax.set_yticks([1] + [v * step for v in range(1, int(top * 1.24 / step) + 1) if v * step > 1])
    ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g")); ax.tick_params(axis="y", labelsize=6.5, pad=1.5)
    ax.text(0.015, 0.94, name, transform=ax.transAxes, fontsize=7.2, weight="bold", color=col, ha="left", va="top")
    ax.text(0.99, 0.985, f"{pc[-1]:.2f}×", transform=ax.transAxes, fontsize=6.6, weight="bold", color=col, ha="right", va="top")
    ax.grid(axis="y", lw=0.4, color="0.9"); ax.set_axisbelow(True)
ax = axes[-1]; ax.set_xscale("log"); ax.set_xlim(3e7, 5.5e10); tick = [40e6, 100e6, 400e6, 1e9, 4e9, 10e9, 40e9]
ax.set_xticks(tick); ax.set_xticklabels([fb(b) for b in tick], fontsize=6.5); ax.xaxis.set_minor_locator(mt.NullLocator())
ax.set_xlabel("Network bandwidth (bps)", fontsize=7.5, labelpad=1)
fig.text(0.012, 0.515, "Speedup over serial GPU (geomean)", rotation=90, va="center", ha="left", fontsize=7.5)
hs = [Line2D([], [], ls="-", marker="o", ms=3.6, lw=1.4, color="0.1", mec="black", mew=0.3, label="PCG$^2$ co-sched."),
      Line2D([], [], ls="--", marker="o", ms=3.6, lw=1.1, color="0.1", mfc="white", mec="0.1", mew=1.0, label="GPU co-sched."), Line2D([], [], ls=":", lw=0.9, color="0.35", label="GPU serial")]
fig.legend(handles=hs, fontsize=6.4, ncol=3, loc="upper center", bbox_to_anchor=(0.56, 1.0), frameon=True, edgecolor="0.6", handlelength=2.3, columnspacing=1.2, borderpad=0.3)
out = sys.argv[1] if len(sys.argv) > 1 else "netsens_4gpu"
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote", out + ".png", out + ".pdf")
