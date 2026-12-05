#!/usr/bin/env python3
"""PCG^2 as an AiM extension: no DRU, one processing unit per bank (AiM's placement), unit clock 1 GHz (AiM's), the NTT on the
SMs alone.  Reads co-simulation windows (e2e_window.py --units-per-ch 16 --clock 1.0, designs without DRU phases).
  1. End-to-end speedup over the GPU baseline = measured GPU DPF (GPU_baseline/gpudpf: GPU-DPF modified to the half-tree DPF) + the fastest measured
     SM-only NTT pipeline per cell (min over every whole-pipeline design in the Cheddar bench csvs), network co-scheduled.
  2. GGM throughput and footprint ADP against Ironman, the revision's method (Sec. VI-H2) with the unit count, clock and
     added area of this configuration.
Usage: aim_ext.py NEW_WIN[,..] REF_WIN[,..] OUT_TXT     (REF = the two-bank-per-unit windows at the nominal clock)"""
import csv, glob, io, contextlib, json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "e2e"))
with contextlib.redirect_stdout(io.StringIO()):
    from reproduce import L_, CFG, gm
    from lanes import alpha_bw
    from fig8 import BETA
NEW, REF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MACH = {"l40s": "L40S", "b200": "B200"}
TIERS = (("500us", "alpha = 500 us"), ("fast", "40 Gbps"), ("slow", "400 Mbps"))
GB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "GPU_baseline"))
PER_MUL = ("merge", "cheddar", "f4c_full")                                        # ms_per_poly is per multiply: 2c^2 per output
PER_OUT = ("ole", "ole_t", "olep", "olepb", "tpf", "tptf", "tpcf", "mpf", "strmf")  # ms_per_poly x c^2 per output; whole pipeline on the GPU


def sm_ntt(org):
    """(logN, batch) -> (ms per output, design): fastest measured SM-only NTT pipeline, 0 mismatches"""
    t = {}
    for p in sorted(glob.glob(os.path.join(GB, f"results_{org}", f"cheddar_bigN_{org}*.csv"))):
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            d = r.get("design")
            if d not in PER_MUL + PER_OUT or r.get("mismatches") != "0": continue
            k = (int(r["logN"]), int(r["batch"])); ms = float(r["ms_per_poly"]) * k[1] * (2 if d in PER_MUL else 1)
            if k not in t or ms < t[k][0]: t[k] = (ms, d)
    return t


def rows(dirs):
    return [r for w in dirs.split(",") for r in json.load(open(f"{w}/e2e.json"))]


def cells(R, org, des):
    return {(r["c"], r["t"], r["logN"]): r for r in R if r["org"] == org and r["design"] == des and r["tier"] == "fast"}


def nic(org, k, tier):
    return (k[2] + 1 - int(math.log2(k[1])) + 2) * (0.5 if tier == "500us" else alpha_bw(k[0], k[1], BETA[tier]))


def panel(C, org, tier, seq=False):
    """best (c,t) geomean, geomean over all cells; baseline = max(GPU DPF + best SM-only NTT, NIC)"""
    T = sm_ntt(org); LN = L_(MACH[org]); per, allv = [], []
    for (c, t) in CFG:
        v = []
        for k, r in C.items():
            if k[:2] != (c, t) or (k[2], c * c) not in T or k not in LN: continue   # cells with a measured baseline only
            nk = nic(org, k, tier); gpu = LN[k]["gpu_dpf_g"] + T[(k[2], c * c)][0]
            p = max(r["spu_ms"] + r["ntt_ms"], nk) if seq else max(r["spu_ms"] * r["spu_slow"], r["ntt_ms"] * r["ntt_slow"], nk)
            v.append(max(gpu, nk) / p)
        if v: per.append(gm(v)); allv += v
    return (max(per), gm(allv)) if allv else (float("nan"), float("nan"))


def done(w, org, pat):
    f = [p for p in glob.glob(os.path.join(w, f"spu_{org}_*{pat}.out"))]
    assert len(f) == 1, (w, org, pat, f)
    return float(re.search(r"pim_done_cycles:\s*([0-9.eE+]+)", open(f[0]).read()).group(1))


N, R = rows(NEW), rows(REF)
L = ["PCG^2 as an AiM extension: no DRU, one processing unit per bank, unit clock 1 GHz, NTT on the SMs alone (co-simulation window, contention included).",
     "GPU baseline: measured GPU DPF stage (GPU_baseline/gpudpf: GPU-DPF's breadth-first expansion modified to compute the half-tree DPF, the function the SPU runs; binary tree) + the fastest measured SM-only NTT pipeline per cell, network co-scheduled.", ""]
L.append("1. End-to-end speedup, best (c,t) / geomean over the suite's cells")
H = [("2 banks/unit, nominal clock, DRU (tpc)", R, "tpc", False), ("2 banks/unit, nominal clock, no DRU (olepb)", R, "olepb", False),
     ("AiM extension: 1 unit/bank, 1 GHz, no DRU (olepb)", N, "olepb", False), ("  the same, DPF then NTT with no overlap", N, "olepb", True)]
L.append("        network         | " + " | ".join(f"{h[0]:^50s}" for h in H))
for org in ("b200", "l40s"):
    for tier, name in TIERS:
        v = []
        for _, RR, d, seq in H:
            C = cells(RR, org, d)
            v.append("{:6.2f} / {:5.2f}".format(*panel(C, org, tier, seq)) if C else "-")
        L.append(f"  {MACH[org]}  {name:15s} | " + " | ".join(f"{x:^50s}" for x in v))
L.append("")
for org in ("b200", "l40s"):
    C = cells(N, org, "olepb"); C0 = cells(R, org, "olepb"); T = sm_ntt(org); LN = L_(MACH[org])
    ks = sorted(set(C) & set(C0) & set(LN))
    if not ks: L.append(f"  {MACH[org]}: no GPU baseline measured on this GPU (GPU_baseline/gpudpf pending); {len(set(C))} simulated cells"); continue
    nb = sum(C[k]["ntt_ms"] * C[k]["ntt_slow"] >= C[k]["spu_ms"] * C[k]["spu_slow"] for k in ks)
    kinds = {}
    for k in ks: kinds[T[(k[2], k[0] ** 2)][1]] = kinds.get(T[(k[2], k[0] ** 2)][1], 0) + 1
    L.append(f"  {MACH[org]}: SPU DPF lane geomean {gm(C[k]['spu_ms'] * C[k]['spu_slow'] for k in ks):.2f} ms (2 banks/unit at the nominal clock: {gm(C0[k]['spu_ms'] * C0[k]['spu_slow'] for k in ks):.2f}),"
             f" NTT lane {gm(C[k]['ntt_ms'] * C[k]['ntt_slow'] for k in ks):.2f} ms (co-run slowdown geo {gm(C[k]['ntt_slow'] for k in ks):.3f}, SPU slowdown geo {gm(C[k]['spu_slow'] for k in ks):.3f}),"
             f" NTT-bound cells {nb}/{len(ks)}; GPU baseline geomean {gm(LN[k]['gpu_dpf_g'] + T[(k[2], k[0] ** 2)][0] for k in ks):.1f} ms"
             f" (DPF {gm(LN[k]['gpu_dpf_g'] for k in ks):.1f}, NTT {gm(T[(k[2], k[0] ** 2)][0] for k in ks):.2f}; fastest SM-only NTT per cell: {', '.join(f'{d} {n}' for d, n in sorted(kinds.items()))})")

# ---- 2. Ironman: GGM throughput and footprint ADP (the revision's method) ----------------------------------------------
# GGM-only throughput, 4-ary expansion (one ChaCha8 block = 512 b = 4 children, 3 leaves per block): units x 8 lanes x
# f / 155 cycles x 3.  The revision: 2 banks/unit at the DRAM clock (B200 2048 units, 2 GHz: 633 G; L40S 192, 2.25 GHz: 67 G).
# Here: 1 unit/bank at 1 GHz; the array's simulated speed relative to the revision's array (same trace generator, window
# of 16 instances of 2^12 leaves per unit, full DPF) scales the revision's number.
SPU_MM2 = 0.253776                       # revision, per SPU (DRAM process)
ARX = SPU_MM2 * 24.993 / 251.120         # Table III (submission) "Compute" share: the ARX / modular logic
INC = SPU_MM2 * 36.05 / 82.83            # ChaCha-specific increment over an AiM-function unit, share from PIM/rtl/unified_pu (36.05 of 82.83 kGE)
#        footprint (mm2), units per footprint (2 banks/unit), f nominal, revision thr (G leaves/s), Ironman cores, Ironman thr; per stack (B200) / per channel (L40S)
M = {"b200": (121.0, 32, 2.0, 633 / 8, 32, 512 / 8), "l40s": (36.32, 8, 2.25, 67 / 24, 1, 54 / 24)}
IRON_MM2 = 0.0052                        # Ironman core, 0.215 mm2 at 45 nm scaled to ASAP7 (revision)
IRON_GHZ = 1.0                           # Ironman's cores at the same 1 GHz as the units (one leaf per cycle); the revision ran them at the DRAM clock
L += ["", "2. GGM throughput and footprint ADP against Ironman (revision Sec. VI-H2 method, ASAP7 area), every unit and every Ironman core at 1 GHz"]
for org in ("b200", "l40s"):
    w = [x for x in NEW.split(",") if glob.glob(os.path.join(x, f"spu_{org}_*clk.out"))][0]
    w0 = [x for x in REF.split(",") if glob.glob(os.path.join(x, f"spu_{org}_*clk.out"))][0]
    t0, t1n, t1 = done(w0, org, "clk"), done(w, org, "nom"), done(w, org, "clk")   # 16 instances per unit in each: t0 covers half the instances of t1
    sc_n, sc = 2 * t0 / t1n, 2 * t0 / t1
    die, n0, f0, thr0, nc, ti = M[org]; un = 8 if org == "b200" else 24; thr = thr0 * sc
    L.append(f"  {MACH[org]}: simulated array speed vs the revision's array: 1 unit/bank at the nominal clock {sc_n:.3f}x, 1 unit/bank at 1 GHz {sc:.3f}x (clock ratio alone: {2 / f0:.3f}x)")
    ti1 = ti / f0 * IRON_GHZ
    L.append(f"      GGM throughput {thr * un:.0f} G leaves/s vs Ironman {ti1 * un:.0f} G -> {thr / ti1:.2f}x  (Ironman's cores at the DRAM clock, {f0} GHz, as in the revision: {ti * un:.0f} G, {thr / ti:.2f}x; the revision's array against that: {thr0 * un:.0f} G, {thr0 / ti:.2f}x)")
    iron = (die + nc * IRON_MM2) / ti1
    for name, a in (("ARX logic only (Table III Compute share)", ARX), ("ChaCha-specific increment over an AiM unit (RTL share)", INC), ("whole SPU", SPU_MM2)):
        add = 2 * n0 * a; adp = (die + add) / thr
        L.append(f"      added area = {name:54s}: {a * 1e3:6.2f}e-3 mm2/unit x {2 * n0} = {add:6.3f} mm2, footprint {die + add:7.2f} vs Ironman {die + nc * IRON_MM2:7.2f} mm2 -> ADP gain {iron / adp:.2f}x")
txt = "\n".join(L) + "\n"; open(OUT, "w").write(txt); print(txt)
