#!/usr/bin/env python3
"""The GPU baseline (GPU-DPF's breadth-first expansion modified to compute the half-tree DPF) against the archived
half-tree baseline, measured back to back on the same cells by run_gpudpf_baseline.sh.  Usage: compare_halftree.py TAG"""
import csv, math, os, sys
tag = sys.argv[1]; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"results_{tag}")
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
rd = lambda f: {(int(r["c"]), int(r["t"]), int(r["logN"])): r for r in csv.DictReader(open(os.path.join(D, f)))}
G, H = rd(f"gpudpf_baseline_{tag}.csv"), rd(f"halftree_ref_{tag}.csv")
ks = [k for k in sorted(G) if G[k]["status"] == "OK" and H[k]["status"] == "OK"]
print(f"{tag}: GPU baseline (GPU-DPF breadth-first, half-tree construction) vs the archived half-tree baseline; DPF stage, ms, best of 5; ratio > 1: the GPU-DPF-based one is slower")
print("  (c,t,logN)      |  GPU-DPF-based: expand  output   total |  half-tree: expand  output   total | ratio | g bit-equal")
for k in ks:
    g, h = G[k], H[k]
    print(f"  {str(k):15s} | {float(g['expand_ms']):22.1f} {float(g['convert_ms']):7.1f} {float(g['total_ms']):7.1f} | {float(h['expand_ms']):18.1f} {float(h['convert_ms']):7.1f} {float(h['total_ms']):7.1f} |"
          f" {float(g['total_ms']) / float(h['total_ms']):5.3f} | {'yes' if g['fingerprint'] == h['fingerprint'] else 'NO'}")
R = {k: float(G[k]["total_ms"]) / float(H[k]["total_ms"]) for k in ks}
print(f"  all {len(ks)} cells: ratio geomean {gm(R.values()):.3f} (min {min(R.values()):.3f}, max {max(R.values()):.3f}); geomean ms GPU-DPF-based {gm([float(G[k]['total_ms']) for k in ks]):.1f}, half-tree {gm([float(H[k]['total_ms']) for k in ks]):.1f};"
      f" GPU-DPF-based not slower in {sum(r <= 1 for r in R.values())} of {len(ks)}; g bit-equal in {sum(G[k]['fingerprint'] == H[k]['fingerprint'] for k in ks)} of {len(ks)}")
for ct in sorted({k[:2] for k in ks}):
    v = [R[k] for k in ks if k[:2] == ct]
    print(f"    (c,t)={ct}, {ct[1] ** 2:5d} DPFs per block: ratio geomean {gm(v):.3f} (min {min(v):.3f}, max {max(v):.3f}); not slower in {sum(r <= 1 for r in v)} of {len(v)}")
skip = [k for k in sorted(G) if k not in ks]
if skip: print("  not measured: " + ", ".join(f"{k} ({G[k]['status']} / {H[k]['status']})" for k in skip))
