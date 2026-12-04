#!/usr/bin/env python3
"""ESTIMATE (no RTX PRO 6000 silicon): the DPF stage on an RTX PRO 6000 (96 GB GDDR7) with one SPU per bank.
PIM side: simulated (Ramulator2, GDDR7_RTX6KBW / GDDR7_28Gbps, one unit per bank, unit clock 1 GHz, the window trace of
e2e_window.py: single-bank layout, --pass2-rmw, fpu_gate_issue=false), SPU alone; refresh timing = the GDDR6 datasheet
values in ns (the GDDR7 preset has none).  1024 SPUs (64 channels x 16 banks).
GPU side: interpolated from the two measured GPUs, per kernel family of the GPU baseline (GPU_baseline/gpudpf):
  time = max( L40S time x BW_L40S / BW_PRO ,  B200 time x P_B200 / P_PRO )
  (L40S: every kernel bound by the memory, run_rounds_sweep.sh; B200: hash / sums / scatter at 78 - 89 % of the compute
  roof; the children kernel moves data only: memory term alone).  max() is the roofline bound: near the ridge the real
  time is longer, so the GPU estimate is on the fast side.
  + the part of the baseline's time outside the kernels (host steps, copies to the host), which is nearly the same on
  the two measured GPUs: their geometric mean.
Assumptions (not measured): BW_PRO = 1792 GB/s nominal x the share L40S reaches of its nominal 864 GB/s;
  P_PRO (ChaCha8 blocks/s without memory traffic) = B200's, L40S's, or L40S's x 188 / 142 (SM count ratio).
No NTT lane (no PRO 6000 NTT measurement): DPF stage only.
Usage: pro6000_estimate.py [OUT_TXT]"""
import csv, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); GB = os.path.join(HERE, "..", "..", "..", "GPU_baseline")
W = os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar")
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
def load(org):
    B, K = {}, {}
    for r in csv.DictReader(open(os.path.join(GB, f"results_{org}", f"gpudpf_baseline_{org}.csv"))):
        if r["status"] == "OK": B[(int(r["c"]), int(r["t"]), int(r["logN"]))] = float(r["total_ms"])
    for r in csv.DictReader(open(os.path.join(GB, f"results_{org}", f"gpudpf_roofline_{org}.csv"))):
        if r["kind"] == "suite" and r["status"] == "OK": K[(int(r["t"]), int(r["logN"]))] = [float(r[k]) for k in ("hash_ms", "level_ms", "sum_ms", "scatter_ms")]
    R = list(csv.DictReader(open(os.path.join(GB, f"results_{org}", f"gpudpf_roofs_{org}.csv"))))
    bw = max(float(r["value"]) for r in R if r["kind"] == "memory"); pk = {r["name"]: float(r["value"]) for r in R if r["kind"] == "compute"}
    return B, K, bw, pk["chacha8"], pk["chacha8_convert"]
BL, KL, BWL, PHL, PCL = load("l40s"); BB, KB, BWB, PHB, PCB = load("b200")
def cyc(p): return int(re.search(r"pim_done_cycles:\s*(\d+)", open(p).read()).group(1))
SIM = {"L40S": (cyc(os.path.join(W, "win30_aimext", "spu_l40s_chacha_x1_i16_n12_rmw_u16_sb_clk.out")), 0.444, 24 * 16),
       "PRO 6000": (cyc(os.path.join(W, "pro6000_est", "spu_rtx6k_chacha_x1_i16_n12_rmw_u16_sb_clk.out")), 0.571, 64 * 16),
       "B200": (cyc(os.path.join(W, "win30_aimext", "spu_b200_chacha_x1_i16_n12_rmw_u16_sb_clk.out")), 0.500, 256 * 16)}
def spu_ms(m, c, t, lg):   # e2e_window.py --spu-lane sim --occupancy range, window = 16 subtrees of 2^12 leaves per SPU
    ck, tck, n = SIM[m]; nsub = math.ceil(c * c * t * t * (2 * (1 << lg) // t) / n / 4096); return ck / 16 * tck / 1e6 * nsub
BWP = 1792.0 * BWL / 864.0
cells = sorted(k for k in BL if k in BB and (k[1], k[2]) in KL and (k[1], k[2]) in KB)
def gpu_pro(k, ph, pc):
    c, t, lg = k; kl, kb = KL[(t, lg)], KB[(t, lg)]; P = (ph, None, pc, pc); PB = (PHB, None, PCB, PCB); ker = 0.0
    for i in range(4):
        mem = kl[i] * BWL / BWP; cmp_ = kb[i] * PB[i] / P[i] if P[i] else 0.0; ker += max(mem, cmp_)
    rest = math.sqrt(max(1e-9, BL[k] - c * c * sum(kl)) * max(1e-9, BB[k] - c * c * sum(kb)))
    return c * c * ker + rest
L = ["ESTIMATE, not a measurement: RTX PRO 6000 (96 GB GDDR7), DPF stage, one SPU per bank at 1 GHz; GPU side interpolated from the measured L40S and B200 (see the script's header for the method and the assumptions)", ""]
L.append(f"measured roofs: L40S {BWL:.0f} GB/s, {PHL:.1f} G ChaCha8 blocks/s; B200 {BWB:.0f} GB/s, {PHB:.1f}.  assumed for the PRO 6000: {BWP:.0f} GB/s (1792 nominal x {BWL / 864:.3f})")
L.append("simulated SPU window (16 subtrees of 2^12 leaves per SPU, SPU alone): " + "; ".join(f"{m} {ck:,} CK x {tck} ns = {ck * tck / 1e6:.3f} ms, {n} SPUs, {65536 * n / (ck * tck) :.1f} G leaves/s" for m, (ck, tck, n) in SIM.items()))
L += ["", f"DPF stage over the {len(cells)} cells measured on both GPUs, geomean: GPU baseline ms | SPU ms | GPU / SPU (min - max)"]
def row(name, g, m):
    s = [spu_ms(m, *k) for k in cells]; r = [a / b for a, b in zip(g, s)]
    return f"  {name:58s} | {gm(g):8.1f} | {gm(s):7.2f} | {gm(r):5.2f}x ({min(r):.2f} - {max(r):.2f})"
L.append(row("L40S (measured GPU, simulated SPU)", [BL[k] for k in cells], "L40S"))
for nm, ph, pc in (("ChaCha8 rate = B200's", PHB, PCB), ("ChaCha8 rate = L40S's", PHL, PCL), ("ChaCha8 rate = L40S's x 188/142", PHL * 188 / 142, PCL * 188 / 142)):
    L.append(row(f"PRO 6000 estimate, {nm} ({ph:.1f} G blocks/s)", [gpu_pro(k, ph, pc) for k in cells], "PRO 6000"))
L.append(row("B200 (measured GPU, simulated SPU)", [BB[k] for k in cells], "B200"))
L += ["", "PRO 6000 estimate per cell (ChaCha8 rate = L40S's): GPU ms (kernels, of which bound by memory | outside the kernels) | SPU ms | GPU / SPU"]
for k in cells:
    c, t, lg = k; kl, kb = KL[(t, lg)], KB[(t, lg)]; g = gpu_pro(k, PHL, PCL); P = (PHL, None, PCL, PCL); PB = (PHB, None, PCB, PCB)
    mem = sum(kl[i] * BWL / BWP for i in range(4) if not P[i] or kl[i] * BWL / BWP >= kb[i] * PB[i] / P[i]); ker = sum(max(kl[i] * BWL / BWP, kb[i] * PB[i] / P[i] if P[i] else 0) for i in range(4))
    s = spu_ms("PRO 6000", *k)
    L.append(f"  (c,t,logN)={str(k):13s}: {g:8.1f} ({c * c * ker:8.1f}, {100 * mem / ker:3.0f}% | {g - c * c * ker:6.1f}) | {s:7.2f} | {g / s:5.2f}x")
txt = "\n".join(L) + "\n"
if len(sys.argv) > 1: open(sys.argv[1], "w").write(txt)
print(txt)
