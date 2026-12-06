#!/usr/bin/env python3
"""The paper's SPU-network co-scheduling figure (lane utilisation and throughput, serial against co-scheduled) for four
platforms: (a) L40S, (b) RTX PRO 6000, (c) A100, (d) B200; CURRENT configuration (one SPU per bank at 1 GHz, no DRU).
plot_spu_net_util.py's model, per cell k with SPU lane S (simulated, with its co-run slowdown) and network lane
n = (tree levels + 2) x alpha:
    serial      wall = S + n         utilisation S / wall, n / wall        throughput N / wall
    co-sched    wall = max(S, n)     (the wait is filled with another batch)
each a geomean over the cells measured on that GPU; throughput in million OLE correlations per second (N = 2^logN).
Each platform is sampled on four latencies around its own crossover alpha* (network lane = SPU lane), placed so that
alpha* falls between the second and the third.  The figure above an arrow is the lane's gain in percentage points.
Usage: plot_cosched_4gpu.py [OUT_DIR]   -> OUT_DIR/cosched_4gpu.{png,pdf,txt}"""
import io, contextlib, json, math, os, sys, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm      # the cells measured on each GPU
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
# name, results tag, co-simulated window, org, built SPUs, sampled network latencies (us)
GPUS = [("L40S", "l40s", "win32_stall", "l40s", 384, [5000, 10000, 15000, 20000]), ("RTX PRO 6000", "pro6000", "win32_stall_pro6000", "pro6000", 1024, [2000, 4000, 6000, 8000]),
        ("A100", "a100", "win32_stall", "a100", 1280, [1500, 3000, 4500, 6000]), ("B200", "b200", "win32_stall", "b200", 4096, [500, 1000, 1500, 2000])]
SPU_L, SPU_D, NET_L, NET_D, TP_C = "#b9cfe2", "#2E6F9E", "#eccdd0", "#C1666B", "#111111"
fmt = lambda us: f"{us:.0f} µs" if us < 1000 else f"{us / 1000:.1f} ms"

DATA = []; L = ["SPU-network co-scheduling (geomean over the cells): alpha | utilisation %, serial SPU / network -> co-scheduled SPU / network (gain in points) | throughput M OLE/s, serial -> co-scheduled"]
for name, tag, wd, org, built, al in GPUS:
    G = gpu_times(tag)[0]; R = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, wd, "e2e.json"))) if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"}
    ks = sorted(k for k in R if k in G); S = {k: R[k]["spu_ms"] * R[k]["spu_slow"] for k in ks}; rounds = lambda k: k[2] + 1 - int(math.log2(k[1])) + 2
    astar = gm(S[k] / rounds(k) for k in ks); assert al[1] < astar * 1000 < al[2], (name, astar)
    L.append(f"{name}, {built} SPUs, {len(ks)} cells: alpha* = {astar:.2f} ms (SPU lane geomean {gm(S.values()):.1f} ms)"); U, T = [], []
    for a in al:
        n = {k: rounds(k) * a / 1000.0 for k in ks}
        u = [100 * gm(x) for x in ([S[k] / (S[k] + n[k]) for k in ks], [n[k] / (S[k] + n[k]) for k in ks], [S[k] / max(S[k], n[k]) for k in ks], [n[k] / max(S[k], n[k]) for k in ks])]
        tp = (gm((1 << k[2]) / (S[k] + n[k]) / 1e3 for k in ks), gm((1 << k[2]) / max(S[k], n[k]) / 1e3 for k in ks)); U.append(u); T.append(tp)
        L.append(f"   {fmt(a):>8s} | {u[0]:5.1f} / {u[1]:5.1f} -> {u[2]:5.1f} / {u[3]:5.1f} (+{u[2] - u[0]:.1f}, +{u[3] - u[1]:.1f}) | {tp[0]:7.2f} -> {tp[1]:7.2f} ({tp[1] / tp[0]:.2f}x)")
    DATA.append((name, built, astar, al, U, T))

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
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"cosched_4gpu.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
txt = "\n".join(L); open(os.path.join(OUT, "cosched_4gpu.txt"), "w").write(txt + "\n"); print(txt)
