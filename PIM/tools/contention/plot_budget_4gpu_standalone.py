#!/usr/bin/env python3
"""SPU-budget figure for four platforms (L40S, RTX PRO 6000, A100, B200), self-contained (needs only matplotlib; the data
is in this file).  Runtime of PCG^2 against the SPU count under six network latencies; ceiling = one SPU per bank;
star = the optimal budget (the smallest SPU count within 2 % of the 8192-SPU runtime).  Area = SPUs x 0.253970 mm^2.
Usage: python3 plot_budget_4gpu_standalone.py [OUT_BASENAME]   -> OUT.png, OUT.pdf"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NS = [8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192]          # SPU counts of the curves
ALPHA = [(100, "100 µs"), (500, "500 µs"), (10000, "10 ms"), (20000, "20 ms"), (30000, "30 ms"), (60000, "60 ms")]   # network latency, us
COL = {100: "#1f3a93", 500: "#6a1b9a", 10000: "#e6a700", 20000: "#2e8b57", 30000: "#e8641b", 60000: "#c62828"}
AREA = lambda n: n * 0.253970
# name: (built SPUs = the ceiling, marker, marker size, {alpha us: runtime ms at every SPU count of NS})
#   runtime = geomean over the cells measured on that GPU of max(SPU lane with N SPUs, NTT lane, network rounds x alpha)
GPUS = {
    "L40S": (384, "o", 4.4, {
        100: [11786.1, 5893.0, 2946.5, 1473.3, 736.6, 491.2, 368.3, 245.7, 184.2, 122.9, 92.1, 73.8, 61.5, 46.0, 30.8, 23.0, 15.5, 11.5],
        500: [11786.1, 5893.0, 2946.5, 1473.3, 736.6, 491.2, 368.3, 245.7, 184.2, 122.9, 92.1, 73.8, 61.5, 46.0, 32.1, 25.0, 18.9, 15.8],
        10000: [11786.1, 5893.0, 2946.5, 1473.3, 749.0, 527.8, 424.9, 328.1, 284.3, 241.7, 225.6, 216.7, 211.2, 208.5, 205.3, 205.3, 205.3, 205.3],
        20000: [11786.1, 5893.0, 2946.5, 1498.1, 849.8, 656.1, 568.6, 483.3, 451.3, 422.4, 416.9, 412.7, 410.6, 410.6, 410.6, 410.6, 410.6, 410.6],
        30000: [11786.1, 5893.0, 2946.5, 1583.2, 984.1, 812.8, 724.9, 662.6, 633.6, 622.1, 616.0, 616.0, 616.0, 616.0, 616.0, 616.0, 616.0, 616.0],
        60000: [11786.1, 5893.0, 3166.4, 1968.2, 1449.8, 1325.1, 1267.3, 1244.1, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9],
    }),
    "RTX PRO 6000": (1024, "^", 3.8, {
        100: [13196.4, 6598.2, 3299.1, 1649.5, 824.8, 550.0, 412.4, 275.1, 206.2, 137.6, 103.1, 82.6, 68.9, 51.5, 34.5, 25.8, 17.3, 12.9],
        500: [13196.4, 6598.2, 3299.1, 1649.5, 824.8, 550.0, 412.4, 275.1, 206.2, 137.6, 103.1, 82.6, 68.9, 51.5, 35.8, 27.8, 20.8, 17.2],
        10000: [13196.4, 6598.2, 3299.1, 1649.5, 836.9, 587.0, 469.3, 357.8, 306.1, 254.9, 233.5, 220.8, 212.3, 207.8, 204.9, 204.9, 204.9, 204.9],
        20000: [13196.4, 6598.2, 3299.1, 1673.7, 938.6, 715.5, 612.2, 509.8, 467.0, 424.6, 415.5, 411.7, 409.7, 409.7, 409.7, 409.7, 409.7, 409.7],
        30000: [13196.4, 6598.2, 3299.1, 1760.7, 1073.2, 870.0, 764.6, 680.1, 637.0, 620.3, 614.6, 614.6, 614.6, 614.6, 614.6, 614.6, 614.6, 614.6],
        60000: [13196.4, 6598.2, 3521.5, 2146.4, 1529.2, 1360.3, 1273.9, 1240.5, 1229.1, 1229.1, 1229.1, 1229.1, 1229.1, 1229.1, 1229.1, 1229.1, 1229.1, 1229.1],
    }),
    "A100": (1280, "s", 3.2, {
        100: [12039.4, 6019.7, 3009.8, 1504.9, 752.5, 501.8, 376.2, 251.0, 188.1, 125.5, 94.1, 75.4, 62.8, 47.0, 31.5, 23.5, 15.8, 11.8],
        500: [12039.4, 6019.7, 3009.8, 1504.9, 752.5, 501.8, 376.2, 251.0, 188.1, 125.5, 94.1, 75.4, 62.8, 47.0, 32.7, 25.4, 19.2, 16.1],
        10000: [12039.4, 6019.7, 3009.8, 1504.9, 763.1, 537.6, 431.1, 332.2, 286.8, 243.5, 226.5, 217.5, 211.4, 208.7, 205.3, 205.3, 205.3, 205.3],
        20000: [12039.4, 6019.7, 3009.8, 1526.2, 862.2, 664.3, 573.6, 487.0, 453.0, 422.8, 417.3, 413.1, 410.6, 410.6, 410.6, 410.6, 410.6, 410.6],
        30000: [12039.4, 6019.7, 3009.8, 1612.5, 996.4, 819.8, 730.4, 665.1, 634.2, 622.7, 616.0, 616.0, 616.0, 616.0, 616.0, 616.0, 616.0, 616.0],
        60000: [12039.4, 6019.7, 3225.0, 1992.8, 1460.8, 1330.2, 1268.5, 1245.3, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9, 1231.9],
    }),
    "B200": (4096, "D", 2.6, {
        100: [14332.0, 7166.0, 3583.0, 1791.5, 895.7, 597.3, 447.9, 298.7, 223.9, 149.4, 112.0, 89.7, 74.8, 56.0, 37.5, 28.0, 18.8, 14.0],
        500: [14332.0, 7166.0, 3583.0, 1791.5, 895.7, 597.3, 447.9, 298.7, 223.9, 149.4, 112.0, 89.7, 74.8, 56.0, 38.7, 30.0, 22.4, 18.4],
        10000: [14332.0, 7166.0, 3583.0, 1791.5, 907.6, 635.3, 506.1, 383.5, 325.9, 269.0, 244.1, 229.3, 219.1, 211.9, 205.7, 204.7, 204.7, 204.7],
        20000: [14332.0, 7166.0, 3583.0, 1815.2, 1012.1, 766.9, 651.9, 537.9, 488.2, 438.1, 423.9, 416.4, 411.3, 409.3, 409.3, 409.3, 409.3, 409.3],
        30000: [14332.0, 7166.0, 3583.0, 1905.7, 1150.3, 924.1, 806.8, 708.5, 657.1, 629.9, 617.0, 614.0, 614.0, 614.0, 614.0, 614.0, 614.0, 614.0],
        60000: [14332.0, 7166.0, 3811.4, 2300.5, 1613.5, 1417.0, 1314.3, 1259.7, 1234.0, 1227.9, 1227.9, 1227.9, 1227.9, 1227.9, 1227.9, 1227.9, 1227.9, 1227.9],
    }),
}

fig, ax = plt.subplots(figsize=(4.6, 3.3)); xs = [AREA(n) for n in NS]
for name, (built, mk, sz, curves) in GPUS.items():
    i = NS.index(built)
    for a_us, lab in ALPHA:
        ys = curves[a_us]; knee = next(N for N, y in zip(NS, ys) if y <= 1.02 * ys[-1])        # optimal budget
        ax.plot(xs[:i + 1], ys[:i + 1], "-", marker=mk, ms=sz, lw=1.0, color=COL[a_us], mec="black", mew=0.3, label=lab if name == "L40S" else None, zorder=3)
        ax.plot(xs[i:], ys[i:], "--", marker=mk, ms=sz, lw=0.9, color=COL[a_us], mec="black", mew=0.3, alpha=0.6, zorder=3)      # past the ceiling
        ax.plot([AREA(knee)], [ys[NS.index(knee)]], "*", ms=8.5, color=COL[a_us], mec="black", mew=0.5, zorder=6)
for j, (name, (built, mk, sz, _)) in enumerate(GPUS.items()):
    ax.axvline(AREA(built), color="#c62828", ls="--", lw=0.8, zorder=1)
    left = j < 2                                              # labels: L40S and PRO 6000 left of their lines (staggered), A100 and B200 right of theirs
    ax.text(AREA(built) / 1.06 if left else AREA(built) * 1.06, (2.3e4, 8.5e3, 2.3e4, 2.3e4)[j], f"{name}\nCeiling", color="#c62828", fontsize=5.6, ha="right" if left else "left", va="top", linespacing=0.95)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(AREA(8) / 1.3, AREA(8192) * 1.3); ax.set_ylim(8, 3e4)
tick_n = [8, 32, 128, 512, 2048, 8192]
ax.set_xticks([AREA(n) for n in tick_n]); ax.set_xticklabels([f"{AREA(n):.2f}" for n in tick_n], fontsize=6.5); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("Area (mm$^2$)", fontsize=8); ax.set_ylabel("Runtime (ms)", fontsize=8); ax.tick_params(axis="y", labelsize=6.5)
top = ax.secondary_xaxis("top"); top.set_xscale("log"); top.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([AREA(n) for n in tick_n]))
top.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(n) for n in tick_n])); top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); top.tick_params(labelsize=6.5); top.set_xlabel("SPU count", fontsize=8)
h, l = ax.get_legend_handles_labels()
extra = [Line2D([], [], color="0.3", marker=mk, ms=sz, lw=0, mec="black", mew=0.3) for _, mk, sz, _ in GPUS.values()] + [
    Line2D([], [], color="0.3", ls="--", lw=1), Line2D([], [], color="#c62828", ls="--", lw=0.8), Line2D([], [], color="0.3", marker="*", ms=8, lw=0, mec="black", mew=0.5)]
ax.legend(h + extra, l + list(GPUS) + ["Past the ceiling", "Card ceiling", "Optimal budget"], fontsize=5.3, ncol=2, loc="lower left", frameon=True, title="Network latency", title_fontsize=5.8)
ax.grid(True, which="major", lw=0.3, color="0.85"); ax.set_axisbelow(True)
out = sys.argv[1] if len(sys.argv) > 1 else "budget_4gpu"
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote", out + ".png", out + ".pdf")
