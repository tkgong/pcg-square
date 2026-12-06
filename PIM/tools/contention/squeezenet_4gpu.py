#!/usr/bin/env python3
"""Projected end-to-end SqueezeNet speedup (rebuttal CQ4) on four platforms (L40S, RTX PRO 6000, A100, B200), CURRENT
configuration (one SPU per bank at 1 GHz, no DRU, olepb pipeline on the SMs).  Method of the CQ4 estimate (Table I based):
  PCG-OLE computation   Table I: 1820 s on the CPU for 84.2 M OLEs.  GPU PCG / PCG^2: the (c,t) = (4,16), N = 2^23 cell scaled
                        to 84.2 M OLEs (x 84.2e6 / 2^23).  GPU PCG = measured GPU DPF + fastest measured SM-only NTT;
                        PCG^2 = max(SPU lane x co-run slowdown, NTT lane x co-run slowdown) of the pipelined co-simulation.
  Other + Online comp.  ASSUMED to move to the GPU with the same GPU/CPU ratio as the PCG-OLE computation, k = 1820 / T_GPU-PCG,
                        identically for GPU PCG and PCG^2; on the CPU for conventional OLE and CPU PCG.
  communication         never accelerated, scaled by the link (Table I times are at 200 Mbps).  Conventional = Table I OLE comm
                        (the whole run's traffic); PCG keeps the non-triple share (1 - 15.15/19.05, Hemi breakdown, used for all
                        four protocols) and adds its own 0.8 GB (32 s at 200 Mbps).  All terms summed serially.
  conv    = OLE comp + OLE comm + Other + Online
  CPU PCG = 1820 + PCG comm + rest comm + Other + Online
  GPU PCG = T_GPU + PCG comm + rest comm + (Other + Online) / k        PCG^2 = T_PCG2 + PCG comm + rest comm + (Other + Online) / k
Usage: squeezenet_4gpu.py [OUT_DIR]   -> OUT_DIR/squeezenet_4gpu.txt"""
import io, contextlib, json, math, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
GPUS = [("L40S", "l40s", "win32_stall"), ("RTX PRO 6000", "pro6000", "win32_stall_pro6000"), ("A100", "a100", "win32_stall"), ("B200", "b200", "win32_stall")]
T1 = {"Semi": (278, 9840, 302, 106.1), "Hemi": (120, 760, 131, 107.3), "Temi": (109, 880, 119, 107.0), "Soho": (520, 1840, 704, 105.8)}   # Table I (s)
PCG_CPU, PCG_COMM200, TRIPLE = 1820.0, 32.0, 15.15 / 19.05
NOLE, CELL = 84.2e6, (4, 16, 23)
SCALE = NOLE / 2 ** CELL[2]

L = [__doc__.split("Usage")[0].strip(), ""]; RES = {}
for name, org, wd in GPUS:
    G, NT = gpu_times(org)
    R = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(os.path.join(W, wd, "e2e.json"))) if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"}
    gpu_run = lambda k: G[k] + NT[(k[2], k[0] ** 2)]
    pcg2_run = lambda k: max(R[k]["spu_ms"] * R[k]["spu_slow"], R[k]["ntt_ms"] * R[k]["ntt_slow"])
    g, p = gpu_run(CELL) / 1e3 * SCALE, pcg2_run(CELL) / 1e3 * SCALE; kk = PCG_CPU / g
    c23 = [k for k in G if k[2] == 23 and k in R]
    L.append(f"{name}: (4,16) 2^23 run GPU {gpu_run(CELL):.1f} ms, PCG^2 {pcg2_run(CELL):.1f} ms -> 84.2 M OLEs GPU {g:.3f} s, PCG^2 {p:.3f} s, "
             f"kernel speedup {g / p:.2f}x (geomean over the {len(c23)} cells at 2^23: {gm(gpu_run(k) / pcg2_run(k) for k in c23):.2f}x); GPU/CPU ratio k = {kk:.0f}x")
    for bw in (400, 40000):
        f = 200.0 / bw
        for pr, (oc, ocm, oth, onl) in T1.items():
            rest, pc = ocm * (1 - TRIPLE) * f, PCG_COMM200 * f
            conv = oc + ocm * f + oth + onl; cpu = PCG_CPU + pc + rest + oth + onl
            tg = g + pc + rest + (oth + onl) / kk; tp = p + pc + rest + (oth + onl) / kk
            RES[(org, bw, pr)] = (tg / tp, cpu / tp, conv / tp)
            L.append(f"   {bw:>5d} Mbps {pr:5s} | conv {conv:8.1f} s | CPU PCG {cpu:7.1f} s | GPU PCG {tg:8.2f} s | PCG^2 {tp:8.2f} s | vs GPU {tg / tp:5.2f}x | vs CPU PCG {cpu / tp:8.2f}x | vs conv {conv / tp:7.2f}x")
    for bw in (400, 40000):
        v = [RES[(org, bw, pr)] for pr in T1]
        L.append(f"   {name} {bw} Mbps: vs GPU {min(x[0] for x in v):.2f}-{max(x[0] for x in v):.2f}x (geomean {gm(x[0] for x in v):.2f}x) | vs CPU PCG {min(x[1] for x in v):.2f}-{max(x[1] for x in v):.2f}x | vs conv {min(x[2] for x in v):.2f}-{max(x[2] for x in v):.2f}x")
    L.append("")
txt = "\n".join(L); open(os.path.join(OUT, "squeezenet_4gpu.txt"), "w").write(txt + "\n"); print(txt)
