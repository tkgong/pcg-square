#!/usr/bin/env python3
"""The paper's end-to-end figure (runtime and speedup over the GPU baseline at 40 Gbps and 400 Mbps, one group per (c,t),
geomean over logN 20 .. 24 without the cells the GPU cannot hold) for the L40S and the A100, in the submitted figure's
style (plot_fig8_paper_style.py), with the CURRENT configuration on both: one SPU per bank at 1 GHz, no DRU, binary tree,
GPU baseline = max(measured GPU DPF (GPU_baseline/gpudpf) + fastest measured SM-only NTT, network), PCG^2 =
max(SPU lane, NTT lane (olepb on the SMs), network)  (aim_ext.py's rule).
  L40S: SPU lane from the simulated window, both lanes with the co-simulated window's co-run slowdowns (win30_aimext).
  A100: GPU measured (the Explorer jobs' reports), SPU lane from the simulated window (SPU alone); NO co-simulation of the
        A100 exists, so no co-run slowdown is applied (a100_measured.py: another GPU's slowdowns move the result < 0.2 %).
Usage: plot_fig6_a100.py [OUT_BASENAME]   -> OUT.png, OUT.pdf (default: results/contention/final_window/cheddar/fig6_l40s_a100)"""
import csv, glob, io, contextlib, json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "e2e")); sys.path.insert(0, os.path.dirname(HERE))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar", "fig6_l40s_a100")
import e2e_l40s_a100 as E
import plot_fig8_paper_style as P
from plot_bw_bars import CFG
gm = E.gm
def cell(M, k, tier): n = E.nic(k, tier); return max(E.base(M, k), n), max(E.spu(M, k), E.ntt(M, k), n)

D = {}; ALLV = {}
for tier in ("fast", "slow"):
    D[tier] = {}
    for M in ("L40S", "A100"):
        ks = E.CELLS[M]; f = lambda k, tier, M=M: cell(M, k, tier)
        cells = []
        for (c, t) in CFG:
            v = [f(k, tier) for k in ks if k[:2] == (c, t)]; cells.append((gm(b for b, _ in v), gm(p for _, p in v), gm(b / p for b, p in v), len(v)))
        D[tier][M] = cells; ALLV[(tier, M)] = gm(b / p for b, p in (f(k, tier) for k in ks)), len(ks)
P.COL = {("L40S", 0): "#C8322B", ("L40S", 1): "#F2A5A0", ("A100", 0): "#D9A21B", ("A100", 1): "#F6E9AB"}; P.LINE = {"L40S": "#C8322B", "A100": "#C9950F"}
P.SERIES = [("L40S", 0, "L40S GPU baseline"), ("L40S", 1, "L40S PCG$^2$"), ("A100", 0, "A100 GPU baseline"), ("A100", 1, "A100 PCG$^2$")]
for ext in ("png", "pdf"): P.main(D, f"{OUT}.{ext}")
print("geomean over logN per (c,t): GPU baseline ms | PCG^2 ms | speedup (cells)")
for tier, name in (("fast", "40 Gbps"), ("slow", "400 Mbps")):
    for M in ("L40S", "A100"):
        print(f"  {name:8s} {M}: " + "; ".join(f"({c},{t}) {b:.1f} | {p:.1f} | {s:.2f}x ({n})" for (c, t), (b, p, s, n) in zip(CFG, D[tier][M])) + f";  all {ALLV[(tier, M)][1]} cells {ALLV[(tier, M)][0]:.2f}x")
