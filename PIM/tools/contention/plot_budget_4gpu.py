#!/usr/bin/env python3
"""The paper's SPU-budget figure without its DRU panel, for four platforms (L40S, RTX PRO 6000, A100, B200), CURRENT
configuration: one SPU per bank at 1 GHz, no DRU, binary tree, A = 1.
Runtime of PCG^2 against the SPU budget N under six network latencies (plot_fig9_budget.py's model): per cell
  max(SPU lane with N SPUs, NTT lane, (n + 2) alpha),   geomean over the cells measured on that GPU
  SPU lane with N SPUs = the simulated window's time per subtree x ceil(subtrees of the cell / N) x the co-run slowdown
  NTT lane = the olepb pipeline on the SMs (calibrated to the GPU's measured time) x its co-run slowdown
  (slowdowns: the pipelined co-simulation at the built SPU count, win32_stall / win32_stall_pro6000; kept at every N)
Ceiling = one SPU per bank (L40S 384, RTX PRO 6000 1024, A100 1280, B200 4096); beyond it the curve is dashed.
Star = the optimal budget = the smallest N within 2 % of the 8192-SPU runtime.  Area = N x 0.251120 mm^2 (the synthesised SPU, per-unit area table).
Usage: plot_budget_4gpu.py [OUT_DIR]   -> OUT_DIR/budget_4gpu.{png,pdf,txt}"""
import io, contextlib, json, math, os, sys, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm      # the cells measured on each GPU
    from ntt_jobs import DEV
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
# name, results tag, co-simulated window, org, built SPUs (one per bank), marker, marker size
GPUS = [("L40S", "l40s", "win32_stall", "l40s", 384, "o", 4.4), ("RTX PRO 6000", "pro6000", "win32_stall_pro6000", "pro6000", 1024, "^", 3.8),
        ("A100", "a100", "win32_stall", "a100", 1280, "s", 3.2), ("B200", "b200", "win32_stall", "b200", 4096, "D", 2.6)]
NS = [8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192]
ALPHA = [(100, "100 µs"), (500, "500 µs"), (10000, "10 ms"), (20000, "20 ms"), (30000, "30 ms"), (60000, "60 ms")]
COL = {100: "#1f3a93", 500: "#6a1b9a", 10000: "#e6a700", 20000: "#2e8b57", 30000: "#e8641b", 60000: "#c62828"}     # the paper's
AREA = lambda n: n * 0.251120

curves = {}; L = ["Runtime against the SPU budget (geomean over the cells, ms): at the ceiling | plateau (8192 SPUs) | optimal budget = smallest within 2 % of the plateau"]
for name, tag, wd, org, built, mk, sz in GPUS:
    G = gpu_times(tag)[0]; R = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, wd, "e2e.json"))) if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"}
    ks = sorted(k for k in R if k in G); tck = DEV[org]["tck"]
    spu = lambda k, N: R[k]["spu_alone_ck"] / 16 * tck / 1e6 * math.ceil(k[0] ** 2 * k[1] ** 2 * (2 * (1 << k[2]) // k[1]) / N / 4096) * R[k]["spu_slow"]
    ntt = lambda k: R[k]["ntt_ms"] * R[k]["ntt_slow"]; rounds = lambda k: k[2] + 1 - int(math.log2(k[1])) + 2
    assert all(abs(spu(k, built) / (R[k]["spu_ms"] * R[k]["spu_slow"]) - 1) < 1e-9 for k in ks)      # the lane of the co-simulation at the built count
    L.append(f"{name}: {built} SPUs = {AREA(built):.1f} mm2, {len(ks)} cells, SPU window {R[ks[0]]['spu_alone_ck']:,.0f} CK x {tck} ns")
    for a_us, lab in ALPHA:
        ys = [gm(max(spu(k, N), ntt(k), rounds(k) * a_us / 1000.0) for k in ks) for N in NS]
        knee = next(N for N, y in zip(NS, ys) if y <= 1.02 * ys[-1]); curves[(name, a_us)] = (ys, knee)
        L.append(f"   alpha {lab:6s}: {ys[NS.index(built)]:7.1f} | {ys[-1]:7.1f} | {knee:5d} SPUs ({'beyond' if knee > built else 'within'} the ceiling)")

fig, ax = plt.subplots(figsize=(4.6, 3.3)); xs = [AREA(n) for n in NS]
for name, tag, wd, org, built, mk, sz in GPUS:
    i = NS.index(built)
    for a_us, lab in ALPHA:
        ys, knee = curves[(name, a_us)]
        ax.plot(xs[:i + 1], ys[:i + 1], "-", marker=mk, ms=sz, lw=1.0, color=COL[a_us], mec="black", mew=0.3, label=lab if name == GPUS[0][0] else None, zorder=3)
        ax.plot(xs[i:], ys[i:], "--", marker=mk, ms=sz, lw=0.9, color=COL[a_us], mec="black", mew=0.3, alpha=0.6, zorder=3)
        ax.plot([AREA(knee)], [ys[NS.index(knee)]], "*", ms=8.5, color=COL[a_us], mec="black", mew=0.5, zorder=6)
for j, (name, *_r, built, mk, sz) in enumerate(GPUS):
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
extra = [Line2D([], [], color="0.3", marker=mk, ms=sz, lw=0, mec="black", mew=0.3) for *_r, mk, sz in GPUS] + [
    Line2D([], [], color="0.3", ls="--", lw=1), Line2D([], [], color="#c62828", ls="--", lw=0.8), Line2D([], [], color="0.3", marker="*", ms=8, lw=0, mec="black", mew=0.5)]
ax.legend(h + extra, l + [g[0] for g in GPUS] + ["Past the ceiling", "Card ceiling", "Optimal budget"], fontsize=5.3, ncol=2, loc="lower left", frameon=True, title="Network latency", title_fontsize=5.8)
ax.grid(True, which="major", lw=0.3, color="0.85"); ax.set_axisbelow(True)
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"budget_4gpu.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
txt = "\n".join(L); open(os.path.join(OUT, "budget_4gpu.txt"), "w").write(txt + "\n"); print(txt)
