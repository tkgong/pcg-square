#!/usr/bin/env python3
"""Where each lane's contention delay comes from, per GPU and (c,t) (mean over logN): the controller's stall counters of the
co-run minus the lane alone (AiM_dram_controller.cpp account_stalls; win32_stall, win32_stall_pro6000), as shares of the
contention delay.  Causes: row = the request must close / open a row or waits for the row it opened; bus = its column
access is not allowed yet (command spacing, read/write turnaround); arb = its command could issue, the other class was
served; ref = a refresh is pending or in progress (longer when the other class holds rows open).
A cause whose counter is lower in the co-run than alone counts as 0.  '-' : the lane has no contention delay in that cell.
Usage: contention_breakdown.py [OUT_TXT]"""
import io, contextlib, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times             # the cells measured on each GPU (the cells of dpf_ntt_contention_4gpu)
sys.argv = _a; W = os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar")
CFG = [(8, 4), (4, 16), (8, 8), (2, 64), (2, 128)]; CAUSE = ("row", "bus", "arb", "ref"); mean = lambda v: sum(v) / len(v)
def split(co, alone, scale):
    d = [max(0.0, c * scale - a) for c, a in zip(co, alone)]; s = sum(d); return [x / s for x in d] if s > 0 else None
L = []
for name, wd, org in (("L40S", "win32_stall", "l40s"), ("RTX PRO 6000", "win32_stall_pro6000", "pro6000"), ("A100", "win32_stall", "a100"), ("B200", "win32_stall", "b200")):
    G = gpu_times(org)[0]; R = [r for r in json.load(open(os.path.join(W, wd, "e2e.json"))) if r["org"] == org and r["tier"] == "fast" and (r["c"], r["t"], r["logN"]) in G]
    L += [f"{name}: contention delay in % of the lane alone, and its split row switch / bus wait / arbitration / refresh (%), mean over logN",
          "  (c,t)   cells | SPU lane (DPF): delay   row   bus   arb   ref | NTT lane: delay   row   bus   arb   ref"]
    for c, t in CFG:
        X = [r for r in R if (r["c"], r["t"]) == (c, t)]; o = [list(X[0]["stall_keys"]).index(k) for k in CAUSE]; out = []
        for co, al, scale, slow in (("stall_pim_co", "stall_pim_alone", lambda r: 1.0, "spu_slow"), ("stall_gpu_co", "stall_gpu_alone", lambda r: 1.0 / len(r["ntt_ck"]), "ntt_slow")):
            S = [s for s in (split(r[co], r[al], scale(r)) for r in X if r[slow] - 1 > 5e-5) if s]
            d = 100 * mean([max(0.0, r[slow] - 1) for r in X])
            out.append((d, [100 * mean([s[i] for s in S]) for i in o] if S else None))
        f = lambda d, s, w: f"{d:{w}.2f}% " + (" ".join(f"{x:5.1f}" for x in s) if s else "    -     -     -     -")
        L.append(f"  ({c},{t}){'':{5 - len(str(t))}s} {len(X)}     | {f(out[0][0], out[0][1], 20)} | {f(out[1][0], out[1][1], 14)}")
    L.append("")
txt = "\n".join(L)
if len(sys.argv) > 1: open(sys.argv[1], "w").write(txt + "\n")
print(txt)
