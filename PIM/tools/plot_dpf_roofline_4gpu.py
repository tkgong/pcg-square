#!/usr/bin/env python3
"""DPF roofline in the submitted Figure 2's format (plot_dpf_roofline_l40s_b200.py) for four GPUs: L40S, RTX PRO 6000,
A100, B200.  Roofs are theoretical (GPU_baseline/gpudpf/roofline_txt.py THEORY: nominal memory bandwidth; SMs x INT32
cores per SM x SM clock / 256 per ChaCha8 block).  Points: the current GPU baseline (GPU_baseline/gpudpf), kernel-only,
one block of t^2 DPFs at 2^28 leaves, tree depth 16 .. 24 (light -> dark); Tree Expand = level hash + children,
Leaf Convert = sums + scatter; no whole-DPF point.  Beside each family's point: its share of the DPF's kernel time at
the deepest tree (depth 24), no leader lines.  A GPU without a measurement is drawn as its roofline alone.
Usage: plot_dpf_roofline_4gpu.py   -> PIM/docs/figures/dpf_roofline_4gpu.{pdf,png}"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "GPU_baseline", "gpudpf"))
from roofline_txt import THEORY, points

COL = {"l40s": "#1a56db", "b200": "#c2410c", "a100": "#15803d", "pro6000": "#7e22ce"}   # L40S, B200: the submitted figure's
# where each share label sits beside its point: family -> tag -> (dx, dy in points, ha, va); a white outline keeps a label
# readable where a roofline passes behind it
TXT = {"expand": {"l40s": (9, 0, "left", "center"), "a100": (8, 3, "left", "bottom"), "b200": (-9, 0, "right", "center"), "pro6000": (-9, 0, "right", "center")},
       "conv": {"l40s": (0, -11, "center", "top"), "a100": (10, 0, "left", "center"), "b200": (10, 0, "left", "center"), "pro6000": (-10, 0, "right", "center")}}
TOP = {"pro6000"}   # Leaf Convert label at the cluster's top point (the lower points sit on another GPU's)


def shade(base, f):
    r, g, b = mcolors.to_rgb(base); w = 0.72 - 0.62 * f                      # light -> dark with the tree depth
    return (r + (1 - r) * w, g + (1 - g) * w, b + (1 - b) * w)


fig, ax = plt.subplots(figsize=(7.4, 5.2)); xs = (1e-3, 8)
for tag, name, bw, _, sms, lanes, clk, _ in THEORY:
    pk = sms * lanes * clk / 256; r = pk / bw; c = COL[tag]; P = points(tag)
    ax.plot([xs[0], r], [bw * xs[0], pk], "-", color=c, lw=2.2); ax.plot([r, xs[1]], [pk, pk], "-", color=c, lw=2.2)
    ax.plot([], [], "-", color=c, lw=2.2, label=f"{name} roofline" + ("" if P else " (not measured)"))
    for i, (lv, nd, ge, h, ch, s, sc) in enumerate(P):
        f = i / max(1, len(P) - 1); xe, xc = nd / (nd * 96), 2 * lv / (lv * 32 + ge * 16)
        ax.plot(xe, nd / (h + ch) / 1e6, "^", ms=9, color=shade(c, f), mec="k", mew=0.6, zorder=5)
        ax.plot(xc, 2 * lv / (s + sc) / 1e6, "s", ms=9, color=shade(c, f), mec="k", mew=0.6, zorder=5)
    if P:   # share of the DPF's kernel time at the deepest tree, as in the submitted figure
        lv, nd, ge, h, ch, s, sc = P[-1]; t = h + ch + s + sc
        cx, cy = max(((2 * q[0] / (q[0] * 32 + q[2] * 16), 2 * q[0] / (q[5] + q[6]) / 1e6) for q in P), key=lambda z: z[1]) if tag in TOP else (2 * lv / (lv * 32 + ge * 16), 2 * lv / (s + sc) / 1e6)
        for fam, lab, x, y, sh in (("expand", "Tree Expand", nd / (nd * 96), nd / (h + ch) / 1e6, (h + ch) / t), ("conv", "Leaf Convert", cx, cy, (s + sc) / t)):
            dx, dy, ha, va = TXT[fam][tag]
            ax.annotate(f"{100 * sh:.0f}%", xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9, color=c, weight="bold", zorder=7, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        print(f"{name}: Tree Expand {100 * (h + ch) / t:.0f}% of DPF, Leaf Convert {100 * (s + sc) / t:.0f}% (depth 24); roof {bw:.0f} GB/s, {pk:.1f} G/s, ridge {r:.4f}")
    else: print(f"{name}: no measurement; roof {bw:.0f} GB/s, {pk:.1f} G/s, ridge {r:.4f}")
ax.plot([], [], "o", color="#9a9a9a", mec="k", label="light→dark: tree depth 16→24")
for m, lab in (("^", "Tree Expand"), ("s", "Leaf Convert")): ax.plot([], [], m, color="w", mec="k", label=lab)
ax.plot([], [], " ", label="number beside a point: its share of the DPF time")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*xs); ax.set_ylim(0.1, 900)
ax.grid(True, which="major", color="#c8c8c8", lw=0.7); ax.grid(True, which="minor", color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)   # horizontal and vertical grid lines, under the data
ax.set_xlabel("Operation Intensity (ChaCha/byte)"); ax.set_ylabel("Performance (Giga ChaCha/s)")
ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95, ncol=1)
fig.tight_layout()
out = os.path.join(HERE, "..", "docs", "figures"); os.makedirs(out, exist_ok=True)
for ext in ("pdf", "png"): fig.savefig(os.path.join(out, "dpf_roofline_4gpu." + ext), dpi=220)
print("wrote", os.path.abspath(os.path.join(out, "dpf_roofline_4gpu.png")))
