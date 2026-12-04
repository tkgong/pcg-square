#!/usr/bin/env python3
"""Roofline of the GPU baseline's DPF stage from run_roofline.sh's two csvs (measured roofs, kernel-only times).
ChaCha8 blocks and bytes per kernel family as the kernels' code moves them (gpudpf_roofline.cu's header):
  tree expansion (level hash + level children): 1 block / 96 B per node;  output layer (sums + scatter): 2 blocks and
  32 B per leaf + 16 B per element of g (g is read and written once; 2 t leaves fall on each element);  whole DPF: the sum.
  The bytes are the algorithm's: data that stays in the GPU's cache (small cells) does not reach the memory, so a small
  cell can exceed its bound.
Roofs: memory = the largest measured bandwidth; compute = the measured block rate of the baseline's PRF without memory
traffic (H for the tree, H' + mod p for the output layer, the block-weighted harmonic mean of the two for the whole DPF).
bound(stage) = min(compute roof, memory roof x blocks per byte).
A stage is two kernels with different intensities, so the report also puts each kernel against its own bound:
  level hash 1 block / 32 B per node, children 0 blocks / 64 B per node (bound = memory roof, GB/s),
  sums 1 block / 16 B per leaf, scatter 1 block per leaf / 16 B per leaf + 16 B per element of g.
Usage: roofline_report.py TAG"""
import csv, math, os, sys
tag = sys.argv[1]; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"results_{tag}")
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
roofs = list(csv.DictReader(open(os.path.join(D, f"gpudpf_roofs_{tag}.csv"))))
pts = [r for r in csv.DictReader(open(os.path.join(D, f"gpudpf_roofline_{tag}.csv")))]
mem = {r["name"]: float(r["value"]) for r in roofs if r["kind"] == "memory"}
cmp_ = {r["name"]: float(r["value"]) for r in roofs if r["kind"] == "compute"}
BW = max(mem.values()); PH, PC = cmp_["chacha8"], cmp_["chacha8_convert"]
print(f"{tag}: {roofs[0]['gpu']}, roofline of the GPU baseline's DPF stage (gpudpf), all values measured on this GPU")
print("  memory roof : " + ", ".join(f"{k} {v:.1f} GB/s" for k, v in mem.items()) + f"  -> {BW:.1f} GB/s")
print(f"  compute roof: ChaCha8 (H) {PH:.2f} G blocks/s, ChaCha8 + mod p (H') {PC:.2f} G blocks/s")
print(f"  ridge (compute roof / memory roof): H {PH / BW:.4f} blocks/B = {BW / PH:.1f} B per block; H' {PC / BW:.4f} blocks/B = {BW / PC:.1f} B per block")
NM = ("tree expansion", "output layer", "whole DPF"); PK = (PH, PC, 3 / (1 / PH + 2 / PC))
print(f"  tree expansion: 1/96 = {1 / 96:.5f} blocks/B, bound {min(PH, BW / 96):.2f} G blocks/s = {'memory' if BW / 96 < PH else 'compute'} roof; output layer: 2 blocks per 32 + 8/t B = "
      f"{2 / 34:.4f} (t = 4) .. {2 / 32.0625:.4f} (t = 128) blocks/B, bound {min(PC, BW * 2 / 34):.2f} .. {min(PC, BW * 2 / 32.0625):.2f} = {'memory' if BW * 2 / 32.0625 < PC else 'compute'} roof")
def rate(r):
    """per stage: (G blocks/s, GB/s, blocks per byte)"""
    lv, nd, ge = float(r["leaves"]), float(r["nodes"]), float(r["g_elems"]); ex = float(r["hash_ms"]) + float(r["level_ms"]); cv = float(r["sum_ms"]) + float(r["scatter_ms"])
    be, bc = nd * 96, lv * 32 + ge * 16
    return ((nd / ex / 1e6, be / ex / 1e6, nd / be), (2 * lv / cv / 1e6, bc / cv / 1e6, 2 * lv / bc), ((nd + 2 * lv) / (ex + cv) / 1e6, (be + bc) / (ex + cv) / 1e6, (nd + 2 * lv) / (be + bc)))
for kind, title in (("const_leaves", "one block of t^2 DPFs, 2^28 leaves, tree depth n = 16 .. 24"), ("const_leaves_2p30", "one block of t^2 DPFs, 2^30 leaves, tree depth n = 18 .. 24"),
                    ("suite", "one block of every (t, logN) of the suite")):
    rr = [r for r in pts if r["kind"] == kind and r["status"] == "OK"]
    print(f"\n  {title}: kernel-only; G blocks/s, GB/s, % of the stage's bound")
    print("    t   logN  n  | level hash  children   sums  scatter  (ms) |   tree expansion        |   output layer          |   whole DPF            ")
    acc = [[], [], []]
    for r in rr:
        R = rate(r); cells = []
        for i in range(3):
            f = R[i][0] / min(PK[i], BW * R[i][2]); acc[i].append(f); cells.append(f"{R[i][0]:6.2f} {R[i][1]:7.1f} {100 * f:5.1f}%")
        print(f"   {int(r['t']):3d}  {int(r['logN']):3d}  {int(r['n']):2d}  | {float(r['hash_ms']):10.3f} {float(r['level_ms']):9.3f} {float(r['sum_ms']):6.3f} {float(r['scatter_ms']):8.3f}       | " + " | ".join(cells))
    if rr: print(f"    geomean % of bound over {len(rr)}: tree expansion {100 * gm(acc[0]):.1f}%, output layer {100 * gm(acc[1]):.1f}%, whole DPF {100 * gm(acc[2]):.1f}%")
    if rr:
        print("    each kernel against its own bound: G blocks/s (children: GB/s), % of bound, the roof that bounds it")
        print("    t   logN  n  |   level hash           |   children             |   sums                 |   scatter")
        acc = [[], [], [], []]; which = [""] * 4
        for r in rr:
            lv, nd, ge = float(r["leaves"]), float(r["nodes"]), float(r["g_elems"]); ms = [float(r[k]) for k in ("hash_ms", "level_ms", "sum_ms", "scatter_ms")]
            # (work done, bound in the same unit, roof)
            K = [(nd, min(PH, BW / 32)), (nd * 64, BW), (lv, min(PC, BW / 16)), (lv, min(PC, BW * lv / (16 * lv + 16 * ge)))]
            which = ["mem" if BW / 32 < PH else "cmp", "mem", "mem" if BW / 16 < PC else "cmp", "mem" if BW * lv / (16 * lv + 16 * ge) < PC else "cmp"]
            cells = []
            for i in range(4):
                v = K[i][0] / ms[i] / 1e6; acc[i].append(v / K[i][1]); cells.append(f"{v:8.2f} {100 * v / K[i][1]:5.1f}% {which[i]}")
            print(f"   {int(r['t']):3d}  {int(r['logN']):3d}  {int(r['n']):2d}  | " + " | ".join(cells))
        print(f"    geomean % of bound over {len(rr)}: level hash {100 * gm(acc[0]):.1f}%, children {100 * gm(acc[1]):.1f}%, sums {100 * gm(acc[2]):.1f}%, scatter {100 * gm(acc[3]):.1f}%")
    bad = [r for r in pts if r["kind"] == kind and r["status"] != "OK"]
    if bad: print("    not measured: " + ", ".join(f"(t={r['t']}, logN={r['logN']}) {r['status']}" for r in bad))
