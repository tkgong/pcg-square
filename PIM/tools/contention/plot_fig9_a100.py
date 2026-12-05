#!/usr/bin/env python3
"""The paper's SPU-budget figure and its SPU-network co-scheduling figure for the L40S and the A100, CURRENT configuration
(e2e_l40s_a100.py: one SPU per bank at 1 GHz, no DRU; A100 GPU measured, SPU lanes simulated, co-run slowdowns from each card's co-simulated window).
 1. Runtime against the SPU budget under six network latencies (plot_fig9_budget.py's model): per cell
    max(SPU lane with N SPUs, NTT lane, (n + 2) alpha), geomean over the cells; ceiling = one SPU per bank (L40S 384,
    A100 1280); star = the smallest budget within 2 % of the 8192-SPU runtime.  Area = N x 0.253970 mm^2 (the paper's SPU).
 2. Lane utilisation and throughput with and without the SPU-network co-schedule (plot_spu_net_util.py's model):
    serial wall = SPU + network, co-scheduled wall = max(SPU, network); utilisation = lane time / wall, throughput =
    N / wall, each a geomean over the cells; sampled around each card's crossover alpha* (network lane = SPU lane).
Usage: plot_fig9_a100.py [OUT_DIR]   -> fig_budget_l40s_a100.{png,pdf}, fig_cosched_l40s_a100.{png,pdf}, fig9_l40s_a100.txt"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar")
import e2e_l40s_a100 as E
import plot_spu_net_util as U
gm = E.gm; MACHS = ("L40S", "A100"); L = []

# ---- 1. runtime against the SPU budget ----------------------------------------------------------------------------------
NS = [8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192]
ALPHA = [(100, "100 µs"), (500, "500 µs"), (10000, "10 ms"), (20000, "20 ms"), (30000, "30 ms"), (60000, "60 ms")]
COL = {100: "#1f3a93", 500: "#6a1b9a", 10000: "#e6a700", 20000: "#2e8b57", 30000: "#e8641b", 60000: "#c62828"}
AREA = lambda n: n * 0.253970
curves = {}
L.append("1. Runtime against the SPU budget (geomean over the cells, ms): at the ceiling | plateau (8192 SPUs) | optimal budget = smallest within 2 % of the plateau")
for M in MACHS:
    for a_us, lab in ALPHA:
        ys = [gm(max(E.spu(M, k, N), E.ntt(M, k), E.rounds(k) * a_us / 1000.0) for k in E.CELLS[M]) for N in NS]
        knee = next(N for N, y in zip(NS, ys) if y <= 1.02 * ys[-1]); curves[(M, a_us)] = (ys, knee); c = E.BUILT[M]
        L.append(f"   {M} alpha {lab:6s}: {ys[NS.index(c)]:7.1f} ({c} SPUs) | {ys[-1]:7.1f} | {knee:5d} SPUs ({'beyond' if knee > c else 'within'} the ceiling)")
fig, ax = plt.subplots(figsize=(4.2, 3.1))
for M, mk, sz in zip(MACHS, ("o", "s"), (4.6, 2.4)):   # the two cards' curves nearly coincide (same per-SPU rate): large circles under small squares
    i = NS.index(E.BUILT[M]); xs = [AREA(n) for n in NS]
    for a_us, lab in ALPHA:
        ys, knee = curves[(M, a_us)]
        ax.plot(xs[:i + 1], ys[:i + 1], "-", marker=mk, ms=sz, lw=1.1, color=COL[a_us], mec="black", mew=0.3, label=lab if M == MACHS[0] else None, zorder=3)
        ax.plot(xs[i:], ys[i:], "--", marker=mk, ms=sz, lw=1.0, color=COL[a_us], mec="black", mew=0.3, alpha=0.75, zorder=3)
        ax.plot([AREA(knee)], [ys[NS.index(knee)]], "*", ms=9, color=COL[a_us], mec="black", mew=0.5, zorder=6)
        ax.annotate(str(knee), (AREA(knee), ys[NS.index(knee)]), fontsize=5.5, xytext=(3, 3), textcoords="offset points", zorder=7)
for j, M in enumerate(MACHS):   # the first card's label left of its line, the second's right of it
    ax.axvline(AREA(E.BUILT[M]), color="#c62828", ls="--", lw=0.9, zorder=1)
    ax.text(AREA(E.BUILT[M]) * (1.08 if j else 1 / 1.08), 2.2e4, f"{M} Ceiling", color="#c62828", fontsize=6.5, ha="left" if j else "right", va="top")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(AREA(8) / 1.3, AREA(8192) * 1.3); ax.set_ylim(8, 3e4)
tick_n = [8, 32, 128, 512, 2048, 8192]
ax.set_xticks([AREA(n) for n in tick_n]); ax.set_xticklabels([f"{AREA(n):.2f}" for n in tick_n], fontsize=6.5); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("Area (mm$^2$)", fontsize=8); ax.set_ylabel("Runtime (ms)", fontsize=8); ax.tick_params(axis="y", labelsize=6.5)
top = ax.secondary_xaxis("top"); top.set_xscale("log"); top.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([AREA(n) for n in tick_n]))
top.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(n) for n in tick_n])); top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); top.tick_params(labelsize=6.5); top.set_xlabel("SPU count", fontsize=8)
h, l = ax.get_legend_handles_labels()
extra = [Line2D([], [], color="0.3", marker="o", ms=4.6, lw=0, mec="black", mew=0.3), Line2D([], [], color="0.3", marker="s", ms=2.4, lw=0, mec="black", mew=0.3),
         Line2D([], [], color="0.3", ls="--", lw=1), Line2D([], [], color="#c62828", ls="--", lw=0.9), Line2D([], [], color="0.3", marker="*", ms=8, lw=0, mec="black", mew=0.5)]
ax.legend(h + extra, l + list(MACHS) + ["Past the ceiling", "Card ceiling", "Optimal budget"], fontsize=5.5, ncol=2, loc="lower left", frameon=True, title="Network latency", title_fontsize=6)
ax.grid(True, which="major", lw=0.3, color="0.85"); ax.set_axisbelow(True)
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"fig_budget_l40s_a100.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)

# ---- 2. SPU-network co-scheduling: lane utilisation and throughput ----------------------------------------------------------
SAMP = {"L40S": [5000, 10000, 15000, 20000], "A100": [1500, 3000, 4500, 6000]}     # us; the crossover falls between the 2nd and the 3rd
U.MACHS = MACHS; U.BUILT = E.BUILT; U.ALPHA = SAMP; U.ASTAR, U.XCROSS, U.UTIL, U.TPUT, U.TMAX = {}, {}, {}, {}, {}
L += ["", "2. SPU-network co-scheduling (geomean over the cells): alpha | utilisation %, serial SPU / network -> co-scheduled SPU / network (gain in points) | throughput M OLE/s, serial -> co-scheduled"]
for M in MACHS:
    ks = E.CELLS[M]; S = {k: E.spu(M, k) for k in ks}; astar = gm(S[k] / E.rounds(k) for k in ks); a = SAMP[M]
    assert a[1] < astar * 1000 < a[2], (M, astar)
    U.ASTAR[M] = astar; U.XCROSS[M] = 1 + (astar * 1000 - a[1]) / (a[2] - a[1]); U.UTIL[M], U.TPUT[M] = [], []
    L.append(f"   {M}, {E.BUILT[M]} SPUs: alpha* = {astar:.2f} ms (geomean of SPU lane / rounds; SPU lane geomean {gm(S.values()):.1f} ms)")
    for al in a:
        n = {k: E.rounds(k) * al / 1000.0 for k in ks}
        u = [100 * gm(x) for x in ([S[k] / (S[k] + n[k]) for k in ks], [n[k] / (S[k] + n[k]) for k in ks], [S[k] / max(S[k], n[k]) for k in ks], [n[k] / max(S[k], n[k]) for k in ks])]
        tp = (gm((1 << k[2]) / (S[k] + n[k]) / 1e3 for k in ks), gm((1 << k[2]) / max(S[k], n[k]) / 1e3 for k in ks))
        U.UTIL[M].append((u[0], u[1], u[2], u[3], u[2] - u[0], u[3] - u[1])); U.TPUT[M].append(tp)
        L.append(f"     {U.fmt(al):>8s} | {u[0]:5.1f} / {u[1]:5.1f} -> {u[2]:5.1f} / {u[3]:5.1f} (+{u[2] - u[0]:.1f}, +{u[3] - u[1]:.1f}) | {tp[0]:6.2f} -> {tp[1]:6.2f} ({tp[1] / tp[0]:.2f}x)")
    U.TMAX[M] = 1.35 * max(t[1] for t in U.TPUT[M])
for ext in ("png", "pdf"): U.main(os.path.join(OUT, f"fig_cosched_l40s_a100.{ext}"))
txt = "\n".join(L) + "\n"; open(os.path.join(OUT, "fig9_l40s_a100.txt"), "w").write(txt); print(txt)
