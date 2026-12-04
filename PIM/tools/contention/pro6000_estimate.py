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
ST = {}
def load(org):
    B, K = {}, {}; ST[org] = {}
    for r in csv.DictReader(open(os.path.join(GB, f"results_{org}", f"gpudpf_baseline_{org}.csv"))):
        if r["status"] == "OK": B[(int(r["c"]), int(r["t"]), int(r["logN"]))] = float(r["total_ms"]); ST[org][(int(r["c"]), int(r["t"]), int(r["logN"]))] = (float(r["expand_ms"]), float(r["convert_ms"]))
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

# ---- tree shapes (arity m, leaf width A): same shape on both sides ---------------------------------------------------------
# GPU: run_radix_compare.sh's csv on the two measured GPUs (stage times: expand, sums, scatter; they include the host steps),
#      interpolated per stage with the same max() rule (no kernel-only split exists for these shapes: the host part is scaled
#      with the stage, which makes the GPU estimate faster still).  SPU: the shape's window, simulated on each memory.
import collections
def radix(org):
    T = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(GB, f"results_{org}", f"gpudpf_radix_{org}.csv"))):
        if r["status"] != "OK": continue
        k = (int(r["c"]), int(r["t"]), int(r["logN"])); sh = (tuple(2 ** int(w) for w in r["widths"].split(";")), int(r["A"]))
        v = (float(r["expand_ms"]), float(r["sums_ms"]), float(r["scatter_ms"]), float(r["total_ms"]))
        if sh not in T[k] or v[3] < T[k][sh][3]: T[k][sh] = v
    return T
RL, RB = radix("l40s"), radix("b200")
SH = [("binary, A = 1", "", 2, 1), ("binary, A = 16", "_r22222222a16", 2, 16), ("4-ary, A = 1", "_r444444a1", 4, 1), ("4-ary, A = 8", "_r24444a8", 4, 8), ("4-ary, A = 16", "_r4444a16", 4, 16), ("16-ary, A = 16", "_r1616a16", 16, 16)]
def pick(T, k, m, A):   # the swept shape: bottom arity m on every level but a fix-up level on top
    c = [sh for sh in T.get(k, {}) if sh[1] == A and sh[0][-1] == m and all(x == m for x in sh[0][1:])]
    return min(c, key=lambda sh: T[k][sh][3]) if c else None
def win(org, tag, d):
    return cyc(os.path.join(W, d, f"spu_{org}_chacha_x1_i16_n12_rmw_u16_sb{tag}_clk.out"))
WDIR = {"": "win30_aimext", "_r22222222a16": "win30_radix_2a16", "_r444444a1": "win30_radix_4a1", "_r24444a8": "win30_radix_4a8", "_r4444a16": "win30_radix_4a16", "_r1616a16": "win30_radix_16a16"}
def spu(m, tag, k):
    org, tck, n, d = {"L40S": ("l40s", 0.444, 384, WDIR[tag]), "PRO 6000": ("rtx6k", 0.571, 1024, "pro6000_est"), "B200": ("b200", 0.500, 4096, WDIR[tag])}[m]
    c, t, lg = k; nsub = math.ceil(c * c * t * t * (2 * (1 << lg) // t) / n / 4096); return win(org, tag, d) / 16 * tck / 1e6 * nsub
def gpu_pro_sh(k, sl, sb, ph, pc):
    vl, vb = RL[k][sl], RB[k][sb]; P = (ph, pc, pc); PB = (PHB, PCB, PCB)
    return sum(max(vl[i] * BWL / BWP, vb[i] * PB[i] / P[i]) for i in range(3)) + max(0.0, math.sqrt(max(1e-9, vl[3] - sum(vl[:3])) * max(1e-9, vb[3] - sum(vb[:3]))))
chk = [(sum(max(ST["l40s"][k][i] * BWL / BWP, ST["b200"][k][i] * (PHB, PCB)[i] / (PHL, PCL)[i]) for i in range(2)), gpu_pro(k, PHL, PCL)) for k in cells]
net = lambda lv: 0.5 * (lv + 2)   # alpha = 500 us per round: one round per tree level + 2 (output layer)
L += ["", "Tree shapes, the same shape on both sides (arity m on every level but a fix-up level on top, leaf width A); DPF stage, geomean over the cells measured on both GPUs",
      "  binary row: the baseline program (as above); other rows: the baseline's arity / wide-leaf variants (gpudpf_radix)",
      f"  per-stage rule against the per-kernel rule on the binary tree (baseline program, both rules): {gm([a / b for a, b in chk]):.3f}x ({len(chk)} cells)",
      "  PRO 6000 GPU: estimate with the ChaCha8 rate = B200's .. L40S's x 188/142, [middle = L40S's]; 'with network' = max(DPF, 0.5 ms x (levels + 2)) on both sides, no NTT lane",
      "  shape           | L40S: GPU ms  SPU ms   GPU / SPU (min - max)      with network | PRO 6000: GPU ms             SPU ms   GPU / SPU                               with network [middle]"]
BEST = {}
for name, tag, m, A in SH:
    ks = [k for k in cells if (m == 2 and A == 1) or (pick(RL, k, m, A) and pick(RB, k, m, A))]
    lv = [k[2] + 1 - int(math.log2(k[1])) if (m, A) == (2, 1) else len(pick(RL, k, m, A)[0]) for k in ks]
    gl = [BL[k] if (m, A) == (2, 1) else RL[k][pick(RL, k, m, A)][3] for k in ks]; sl = [spu("L40S", tag, k) for k in ks]; sp = [spu("PRO 6000", tag, k) for k in ks]
    est = [[gpu_pro(k, ph, pc) if (m, A) == (2, 1) else gpu_pro_sh(k, pick(RL, k, m, A), pick(RB, k, m, A), ph, pc) for k in ks] for ph, pc in ((PHB, PCB), (PHL, PCL), (PHL * 188 / 142, PCL * 188 / 142))]
    rl = [a / b for a, b in zip(gl, sl)]; rp = [[a / b for a, b in zip(e, sp)] for e in est]
    nl = [max(a, net(v)) / max(b, net(v)) for a, b, v in zip(gl, sl, lv)]; npr = [max(a, net(v)) / max(b, net(v)) for a, b, v in zip(est[1], sp, lv)]
    L.append(f"  {name:15s} | {gm(gl):12.1f} {gm(sl):7.2f}   {gm(rl):5.2f}x ({min(rl):.2f} - {max(rl):5.2f}), {len(ks)} cells   {gm(nl):5.2f}x | {gm(est[0]):15.1f} .. {gm(est[2]):6.1f} {gm(sp):8.2f}   {gm(rp[0]):5.2f}x .. {gm(rp[2]):5.2f}x [{gm(rp[1]):5.2f}x, {min(rp[1]):.2f} - {max(rp[1]):5.2f}]"
             f"   {gm(npr):5.2f}x ({sum(b < net(v) for b, v in zip(sp, lv))} cells bound by the network)")
    for k, s_, e, g_, v in zip(ks, sp, est[1], gl, lv): BEST.setdefault(k, {})[name] = (e, s_, spu("L40S", tag, k), g_, v)
# each side's best shape among the five: the fastest GPU row and the fastest SPU window of the cell
bl, bp = [], []
for k in cells:
    v = BEST[k].values(); bl.append(min(x[3] for x in v) / min(x[2] for x in v)); bp.append(min(x[0] for x in v) / min(x[1] for x in v))
L.append(f"  each side's best of the six shapes (DPF stage): L40S {gm(bl):.2f}x ({min(bl):.2f} - {max(bl):.2f}); PRO 6000 estimate [middle] {gm(bp):.2f}x ({min(bp):.2f} - {max(bp):.2f}); {len(bl)} cells")
L.append("  SPU windows of the wide-leaf and m-ary shapes: the per-op cycle counts are the generator's formula (gen_dpf_tree_trace.py --radix / --leaf-a), not RTL.")
txt = "\n".join(L) + "\n"
if len(sys.argv) > 1: open(sys.argv[1], "w").write(txt)
print(txt)
