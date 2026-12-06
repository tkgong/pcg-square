#!/usr/bin/env python3
"""DPF roofline of four GPUs, self-contained (needs only matplotlib; the data is in this file).
Roofs are theoretical:  memory = nominal bandwidth;  compute = SMs x INT32 cores per SM x SM clock / 256 per ChaCha8 block.
Points are measured (GPU baseline, kernel-only, one block of t^2 DPFs at 2^28 leaves, tree depth 16 .. 24, light -> dark).
The number beside a point is that family's share of the DPF kernel time at tree depth 24.
Usage: python3 plot_dpf_roofline_4gpu_standalone.py [OUT_BASENAME]   -> OUT.png, OUT.pdf (default dpf_roofline_4gpu)"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe

LEAVES = 1 << 28
# name: colour, memory GB/s, SMs, INT32 cores per SM, SM clock GHz,
#       measured points (t, logN, level hash ms, children ms, sums ms, scatter ms), tree depth 16 -> 24,
#       label offsets (dx, dy in points, ha, va) for Tree Expand and Leaf Convert, Leaf Convert label on the top point?
GPUS = {
    "L40S": dict(color="#1a56db", bw=864.0, sms=142, cores=64, clk=2.520,
                 pts=[(64, 21, 13.981, 28.377, 5.957, 7.101), (32, 22, 14.127, 27.859, 5.928, 7.928), (16, 23, 13.743, 27.374, 6.007, 9.549),
                      (8, 24, 13.567, 27.349, 5.969, 11.674), (4, 25, 13.761, 27.634, 5.979, 12.099)],
                 expand=(9, 0, "left", "center"), conv=(0, -11, "center", "top"), top=False),
    "RTX PRO 6000": dict(color="#7e22ce", bw=1792.0, sms=188, cores=128, clk=2.430,
                 pts=[(64, 21, 6.066, 11.811, 3.218, 3.697), (32, 22, 6.054, 11.831, 3.217, 3.820), (16, 23, 6.069, 11.840, 3.220, 4.376),
                      (8, 24, 6.035, 11.763, 3.217, 4.675), (4, 25, 6.061, 11.778, 3.219, 5.522)],
                 expand=(-9, 0, "right", "center"), conv=(-10, 0, "right", "center"), top=True),
    "A100": dict(color="#15803d", bw=2048.0, sms=108, cores=64, clk=1.410,
                 pts=[(64, 21, 8.640, 10.359, 8.553, 10.267), (32, 22, 8.562, 10.324, 8.559, 10.216), (16, 23, 8.562, 10.305, 8.553, 10.205),
                      (8, 24, 8.564, 10.271, 8.557, 10.207), (4, 25, 8.590, 10.325, 8.557, 10.212)],
                 expand=(8, 3, "left", "bottom"), conv=(10, 0, "left", "center"), top=False),
    "B200": dict(color="#c2410c", bw=8192.0, sms=148, cores=128, clk=1.965,
                 pts=[(64, 21, 4.803, 2.924, 4.720, 5.407), (32, 22, 4.771, 2.893, 4.717, 5.408), (16, 23, 4.780, 2.913, 4.721, 5.402),
                      (8, 24, 4.785, 2.878, 4.716, 5.412), (4, 25, 4.813, 2.892, 4.715, 5.403)],
                 expand=(-9, 0, "right", "center"), conv=(10, 0, "left", "center"), top=False),
}


def shade(base, f):                       # light -> dark with the tree depth
    r, g, b = mcolors.to_rgb(base); w = 0.72 - 0.62 * f
    return (r + (1 - r) * w, g + (1 - g) * w, b + (1 - b) * w)


def xy(t, logN, h, ch, s, sc):            # -> (x, y) of Tree Expand and of Leaf Convert
    nodes = LEAVES - t * t                # tree nodes hashed; 96 B moved per node
    g = 1 << logN                         # elements of g; the output layer moves 32 B per leaf + 16 B per element
    return (nodes / (nodes * 96), nodes / (h + ch) / 1e6), (2 * LEAVES / (LEAVES * 32 + g * 16), 2 * LEAVES / (s + sc) / 1e6)


fig, ax = plt.subplots(figsize=(7.4, 5.2)); xs = (1e-3, 8)
label = dict(fontsize=9, weight="bold", zorder=7, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
for name, G in GPUS.items():
    c = G["color"]; peak = G["sms"] * G["cores"] * G["clk"] / 256; ridge = peak / G["bw"]          # G ChaCha8 blocks/s; blocks per byte
    ax.plot([xs[0], ridge], [G["bw"] * xs[0], peak], "-", color=c, lw=2.2); ax.plot([ridge, xs[1]], [peak, peak], "-", color=c, lw=2.2)
    ax.plot([], [], "-", color=c, lw=2.2, label=f"{name} roofline")
    P = [xy(*p) for p in G["pts"]]
    for i, (e, v) in enumerate(P):
        f = i / max(1, len(P) - 1)
        ax.plot(*e, "^", ms=9, color=shade(c, f), mec="k", mew=0.6, zorder=5); ax.plot(*v, "s", ms=9, color=shade(c, f), mec="k", mew=0.6, zorder=5)
    _, _, h, ch, s, sc = G["pts"][-1]; tot = h + ch + s + sc                                       # shares at the deepest tree
    conv_at = max((v for _, v in P), key=lambda z: z[1]) if G["top"] else P[-1][1]
    for at, share, (dx, dy, ha, va) in ((P[-1][0], (h + ch) / tot, G["expand"]), (conv_at, (s + sc) / tot, G["conv"])):
        ax.annotate(f"{100 * share:.0f}%", xy=at, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=c, **label)
    print(f"{name}: {G['bw']:.0f} GB/s, {peak:.1f} G blocks/s, ridge {ridge:.4f}; Tree Expand {100 * (h + ch) / tot:.0f}%, Leaf Convert {100 * (s + sc) / tot:.0f}% of DPF")
ax.plot([], [], "o", color="#9a9a9a", mec="k", label="light→dark: tree depth 16→24")
ax.plot([], [], "^", color="w", mec="k", label="Tree Expand"); ax.plot([], [], "s", color="w", mec="k", label="Leaf Convert")
ax.plot([], [], " ", label="number beside a point: its share of the DPF time")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*xs); ax.set_ylim(0.1, 900)
ax.grid(True, which="major", color="#c8c8c8", lw=0.7); ax.grid(True, which="minor", color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)
ax.set_xlabel("Operation Intensity (ChaCha/byte)"); ax.set_ylabel("Performance (Giga ChaCha/s)")
ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95, ncol=1)
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "dpf_roofline_4gpu"
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=220)
print("wrote", out + ".png", out + ".pdf")
