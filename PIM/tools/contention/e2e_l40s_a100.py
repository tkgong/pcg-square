#!/usr/bin/env python3
"""Per-cell lanes of the CURRENT configuration (one SPU per bank at 1 GHz, no DRU, binary tree, A = 1) on the L40S and the
A100, for the paper-style figures (plot_fig6_a100.py, plot_fig9_a100.py).  aim_ext.py's accounting.
  L40S (384 SPUs): GPU baseline measured (gpudpf + fastest SM-only NTT), SPU lane = the simulated window, both lanes with
        the co-simulated window's co-run slowdowns (win30_aimext).
  A100 (1280 SPUs): GPU measured (the Explorer jobs' reports, gpu_measured.py a100), SPU lane = the simulated window, both lanes
        with the co-run slowdowns of the A100's own co-simulated window (win30_aimext_a100: HBM2E_A100, the olepb pipeline's
        memory traffic sized from the A100's measured times).
SPU lane with another SPU count N: the window's time per subtree x ceil(subtrees of the cell / N) (the per-SPU rate of the
simulated window is kept)."""
import csv, glob, io, contextlib, json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "e2e"))
_argv, sys.argv = sys.argv, [sys.argv[0], "a100"]
with contextlib.redirect_stdout(io.StringIO()):
    import gpu_measured as A             # the A100's parsed reports, SPU window and network model (gpu_measured.py a100)
    from lanes import alpha_bw
    from fig8 import BETA
sys.argv = _argv
gm = lambda v: (lambda v: math.exp(sum(map(math.log, v)) / len(v)))(list(v))
GB, W = A.GB, A.W
BUILT = {"L40S": 384, "A100": 1280}; TCK = {"L40S": 0.444, "A100": 0.625}
_BL = {(int(r["c"]), int(r["t"]), int(r["logN"])): float(r["total_ms"]) for r in csv.DictReader(open(os.path.join(GB, "results_l40s", "gpudpf_baseline_l40s.csv"))) if r["status"] == "OK"}
_PM = ("merge", "cheddar", "f4c_full"); _PO = ("ole", "ole_t", "olep", "olepb", "tpf", "tptf", "tpcf", "mpf", "strmf"); _NTL = {}
for _p in sorted(glob.glob(os.path.join(GB, "results_l40s", "cheddar_bigN_l40s*.csv"))):
    for r in csv.DictReader(l for l in open(_p) if not l.startswith("#")):
        d = r.get("design")
        if d not in _PM + _PO or r.get("mismatches") != "0": continue
        k = (int(r["logN"]), int(r["batch"])); _NTL[k] = min(_NTL.get(k, 1e30), float(r["ms_per_poly"]) * k[1] * (2 if d in _PM else 1))
_WL = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, "win30_aimext", "e2e.json"))) if r["org"] == "l40s" and r["design"] == "olepb" and r["tier"] == "fast"}
_CK = {"L40S": int(re.search(r"pim_done_cycles:\s*(\d+)", open(os.path.join(W, "win30_aimext", "spu_l40s_chacha_x1_i16_n12_rmw_u16_sb_clk.out")).read()).group(1)), "A100": A.WIN[""]}
_WA = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, "win30_aimext_a100", "e2e.json"))) if r["org"] == "a100" and r["design"] == "olepb" and r["tier"] == "fast"}
CELLS = {"L40S": sorted(set(_BL) & set(_WL)), "A100": sorted(set(A.G) & set(_WA))}
def rounds(k): return k[2] + 1 - int(math.log2(k[1])) + 2                     # one network round per tree level + 2 (output layer)
def nic(k, tier): return rounds(k) * alpha_bw(k[0], k[1], BETA[tier])
def base(M, k):                                                               # GPU baseline, computation: DPF + fastest SM-only NTT
    return _BL[k] + _NTL[(k[2], k[0] ** 2)] if M == "L40S" else A.G[k][2] + A.NT[(k[2], k[0] ** 2)]
def spu(M, k, N=None):                                                        # SPU lane of PCG^2 with N SPUs (default: one per bank)
    c, t, lg = k; s = _CK[M] / 16 * TCK[M] / 1e6 * math.ceil(c * c * t * t * (2 * (1 << lg) // t) / (N or BUILT[M]) / 4096)
    return s * (_WL if M == "L40S" else _WA)[k]["spu_slow"]
def ntt(M, k):                                                                # NTT lane of PCG^2 (olepb on the SMs)
    r = (_WL if M == "L40S" else _WA)[k]; return r["ntt_ms"] * r["ntt_slow"]
