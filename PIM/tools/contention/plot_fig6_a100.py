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
argv, sys.argv = sys.argv, sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()):
    import a100_measured as A            # the A100's parsed reports, SPU windows and network model
    from lanes import alpha_bw
    from fig8 import BETA
sys.argv = argv
import plot_fig8_paper_style as P
from plot_bw_bars import CFG
gm = lambda v: (lambda v: math.exp(sum(map(math.log, v)) / len(v)))(list(v))
GB, W = A.GB, A.W

# ---- L40S: gpu_estimate.py's check (reproduces aim_ext_gpudpf.txt) -----------------------------------------------------
BL = {(int(r["c"]), int(r["t"]), int(r["logN"])): float(r["total_ms"]) for r in csv.DictReader(open(os.path.join(GB, "results_l40s", "gpudpf_baseline_l40s.csv"))) if r["status"] == "OK"}
PER_MUL = ("merge", "cheddar", "f4c_full"); PER_OUT = ("ole", "ole_t", "olep", "olepb", "tpf", "tptf", "tpcf", "mpf", "strmf"); NTL = {}
for p_ in sorted(glob.glob(os.path.join(GB, "results_l40s", "cheddar_bigN_l40s*.csv"))):
    for r in csv.DictReader(l for l in open(p_) if not l.startswith("#")):
        d = r.get("design")
        if d not in PER_MUL + PER_OUT or r.get("mismatches") != "0": continue
        k = (int(r["logN"]), int(r["batch"])); NTL[k] = min(NTL.get(k, 1e30), float(r["ms_per_poly"]) * k[1] * (2 if d in PER_MUL else 1))
WL = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, "win30_aimext", "e2e.json"))) if r["org"] == "l40s" and r["design"] == "olepb" and r["tier"] == "fast"}
CKL = int(re.search(r"pim_done_cycles:\s*(\d+)", open(os.path.join(W, "win30_aimext", "spu_l40s_chacha_x1_i16_n12_rmw_u16_sb_clk.out")).read()).group(1))
def spu_l40s(k): c, t, lg = k; return CKL / 16 * 0.444 / 1e6 * math.ceil(c * c * t * t * (2 * (1 << lg) // t) / 384 / 4096)
def nic(k, tier): return (k[2] + 1 - int(math.log2(k[1])) + 2) * alpha_bw(k[0], k[1], BETA[tier])
def l40s(k, tier): r = WL[k]; n = nic(k, tier); return max(BL[k] + NTL[(k[2], k[0] ** 2)], n), max(spu_l40s(k) * r["spu_slow"], r["ntt_ms"] * r["ntt_slow"], n)
def a100(k, tier): n = nic(k, tier); return max(A.G[k][2] + A.NT[(k[2], k[0] ** 2)], n), max(A.spu("", k), A.OLEPB[(k[2], k[0] ** 2)], n)

D = {}; ALLV = {}
for tier in ("fast", "slow"):
    D[tier] = {}
    for M, f, ks in (("L40S", l40s, sorted(set(BL) & set(WL))), ("A100", a100, sorted(A.G))):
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
