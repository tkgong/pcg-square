#!/usr/bin/env python3
"""run_rounds_sweep.sh's csv: the baseline's kernels with the PRF's round count changed (8 = the baseline), same bytes.
Per kernel: time, time relative to 8 rounds, and the two bounds measured in the same build: the PRF's block rate without
memory traffic and the memory roof.  A kernel bound by the memory keeps its time when the rounds change.
Usage: rounds_report.py TAG"""
import csv, os, sys
tag = sys.argv[1]; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"results_{tag}")
rr = [r for r in csv.DictReader(open(os.path.join(D, f"gpudpf_rounds_{tag}.csv"))) if r["status"] == "OK"]
if not rr: sys.exit("no OK row")
base = next(r for r in rr if r["rounds"] == "8"); K = ("hash_ms", "level_ms", "sum_ms", "scatter_ms")
print(f"{tag}: {rr[0]['gpu']}, the GPU baseline's kernels with the PRF at R rounds (8 = the baseline; other R: same bytes, not the PCG's function); "
      f"one block, t = {base['t']}, logN = {base['logN']}, {int(base['leaves']):,} leaves; kernel-only ms, best of 5; (x) = time / time at 8 rounds")
print("   R  | PRF alone, G blocks/s (with mod p) | memory roof GB/s |  level hash        children          sums              scatter           | all kernels")
for r in rr:
    cells = "  ".join(f"{float(r[k]):8.3f} ({float(r[k]) / float(base[k]):4.2f}x)" for k in K)
    print(f"  {int(r['rounds']):3d} | {float(r['prf_Gblocks_s']):10.2f} ({float(r['prf_modp_Gblocks_s']):7.2f})          | {float(r['memory_GB_s']):12.1f}     | {cells} | {float(r['kernel_ms']):8.3f} ({float(r['kernel_ms']) / float(base['kernel_ms']):4.2f}x)")
lo, hi = rr[0], rr[-1]
print(f"  from {lo['rounds']} to {hi['rounds']} rounds the PRF alone slows by {float(lo['prf_Gblocks_s']) / float(hi['prf_Gblocks_s']):.1f}x; the kernels' time grows by: " +
      ", ".join(f"{n} {float(hi[k]) / float(lo[k]):.2f}x" for n, k in zip(("level hash", "children", "sums", "scatter"), K)))
