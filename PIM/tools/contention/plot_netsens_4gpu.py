#!/usr/bin/env python3
"""The paper's network co-scheduling sensitivity figure (speedup over the serial GPU baseline against the network
bandwidth) for four platforms: L40S, RTX PRO 6000, A100, B200; CURRENT configuration (one SPU per bank at 1 GHz, no DRU).
cosched_sweep.py's model, per cell k = (c, t, logN) and bandwidth beta:
    alpha       = 2 c^2 x 16 t^2 bytes / beta                      (lanes.alpha_bw)
    T_n         = (tree levels + 2) x alpha                         network lane
    T_g         = measured GPU DPF + fastest measured SM-only NTT   GPU computation
    T_p         = max(SPU lane x co-run slowdown, NTT lane x co-run slowdown)   PCG^2 computation (pipelined co-simulation)
    GPU serial  = T_g + T_n    (reference, = 1)
    GPU co-sched  = max(T_g, T_n)          dashed:  (T_g + T_n) / max(T_g, T_n)
    PCG^2 co-sched = max(T_p, T_n)         solid:   (T_g + T_n) / max(T_p, T_n)
each a geomean over the cells measured on that GPU.
Usage: plot_netsens_4gpu.py [OUT_DIR]   -> OUT_DIR/netsens_4gpu.{png,pdf,txt}"""
import io, contextlib, json, math, os, sys, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm      # the cells measured on each GPU
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
# name, results tag, co-simulated window, org, colour, marker
GPUS = [("L40S", "l40s", "win32_stall", "l40s", "#C8322B", "o"), ("RTX PRO 6000", "pro6000", "win32_stall_pro6000", "pro6000", "#7e22ce", "^"),
        ("A100", "a100", "win32_stall", "a100", "#15803d", "D"), ("B200", "b200", "win32_stall", "b200", "#2B7BBA", "s")]
BW = [40e6, 100e6, 200e6, 400e6, 1e9, 2e9, 4e9, 10e9, 20e9, 40e9]
fb = lambda b: f"{b / 1e9:g}G" if b >= 1e9 else f"{b / 1e6:g}M"
alpha_bw = lambda c, t, beta: 2 * c * c * 16 * t * t * 8 / beta * 1e3     # ms (e2e/lanes.py)

DATA = []; L = ["Network co-scheduling sensitivity: speedup over the serial GPU baseline (geomean over the cells)",
                "bandwidth | GPU co-sched | PCG^2 co-sched | geomean ms: GPU computation, PCG^2 computation, network | cells whose longest PCG^2 lane is the network"]
for name, tag, wd, org, col, mk in GPUS:
    G, NT = gpu_times(tag); R = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, wd, "e2e.json"))) if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"}
    ks = sorted(k for k in R if k in G); rounds = lambda k: k[2] + 1 - int(math.log2(k[1])) + 2
    tg = {k: G[k] + NT[(k[2], k[0] ** 2)] for k in ks}; tp = {k: max(R[k]["spu_ms"] * R[k]["spu_slow"], R[k]["ntt_ms"] * R[k]["ntt_slow"]) for k in ks}
    assert all(abs(rounds(k) * alpha_bw(k[0], k[1], 40e9) / R[k]["nic_ms"] - 1) < 1e-9 for k in ks)      # the network lane of the co-simulation rows at 40 Gbps
    L.append(f"{name}: {len(ks)} cells"); gc, pc = [], []
    for b in BW:
        tn = {k: rounds(k) * alpha_bw(k[0], k[1], b) for k in ks}
        gc.append(gm((tg[k] + tn[k]) / max(tg[k], tn[k]) for k in ks)); pc.append(gm((tg[k] + tn[k]) / max(tp[k], tn[k]) for k in ks))
        L.append(f"   {fb(b):>5s} | {gc[-1]:6.3f} | {pc[-1]:6.2f} | {gm(tg.values()):8.1f} {gm(tp.values()):8.1f} {gm(tn.values()):9.2f} | {sum(tn[k] > tp[k] for k in ks):2d}/{len(ks)}")
    DATA.append((name, col, mk, gc, pc))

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
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"netsens_4gpu.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
txt = "\n".join(L); open(os.path.join(OUT, "netsens_4gpu.txt"), "w").write(txt + "\n"); print(txt)
