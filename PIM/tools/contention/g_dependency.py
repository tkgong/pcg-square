#!/usr/bin/env python3
"""Address-level check of the DPF -> NTT dependency in a co-simulated window: when does the NTT lane read each position of
g (the rows the SPUs' pass 2 accumulates into) and when do the SPUs write it?  Input: the simulator's command dump of
channel 0 (CMD_TRACE=<file> ramulator2 ..., one line per column access: clk class command channel pc bg bank row col;
class 0 = SPU, 1 = NTT on the SMs) and, for a pipelined run (e2e_window.py --batches), the run's .out (job_release<b> =
the cycle batch b's SPU work ended).  Regions by row (gen_dpf_tree_trace.py --single-bank, ntt_jobs.py, e2e_window.py):
tree < 1024, the SPUs' leaf buffers 1024 .. 1535, g copy A 1536 .. 2559, g copy B 2560 .. 3583, NTT read buffers
16384 .., NTT write buffers 20480 ..
Every NTT read of a position of g is classified against the SPUs' writes of that position, batch by batch:
  complete   after the last write of a batch and before the first write of the next batch that uses the position
  half       between the first and the last write of one batch (a half-accumulated value: must not happen)
  early      before the SPUs' first write of the position in this run (the content of an earlier run; a pipelined run
             must not have any: its NTT pipelines start only after their batch is written)
  unwritten  a position the SPUs never write in this run
Also counted: SPU accesses to the NTT's rows and NTT writes to the SPUs' rows (both must be 0).
Usage: g_dependency.py DUMP[.gz] [OUT]  [DUMP[.gz] [OUT] ...]"""
import bisect, collections, gzip, os, re, sys


def region(row):
    return "tree" if row < 1024 else "leafbuf" if row < 1536 else "g_A" if row < 2560 else "g_B" if row < 3584 else "other" if row < 16384 else "ntt_rd" if row < 20480 else "ntt_wr"


args = sys.argv[1:]; i = 0
while i < len(args):
    p = args[i]; i += 1; rel = []
    if i < len(args) and args[i].endswith(".out"):
        T = open(args[i]).read(); i += 1
        rel = [int(float(v)) for _, v in sorted((int(k), v) for k, v in re.findall(r"job_release(\d+):\s*(-?[0-9.]+)", T)) if float(v) >= 0]
    batch = lambda clk: bisect.bisect_left(rel, clk)                     # batch whose SPU work is running at clk (release b = its end)
    rng = collections.defaultdict(lambda: [1 << 30, -1, 0, 1 << 60, -1]); gw = collections.defaultdict(list); nr = []; cross = collections.Counter()
    for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p)):
        f = l.split(); clk, cls, cmd, row, col = int(f[0]), int(f[1]), f[2], int(f[7]), int(f[8]); reg = region(row)
        r = rng[(cls, cmd, reg)]; r[0] = min(r[0], row); r[1] = max(r[1], row); r[2] += 1; r[3] = min(r[3], clk); r[4] = max(r[4], clk)
        if cls == 0 and reg.startswith("ntt"): cross["SPU accesses to the NTT's rows"] += 1
        if cls == 1 and cmd in ("WR", "WRA") and not reg.startswith("ntt"): cross["NTT writes to the SPUs' rows"] += 1
        if cls == 0 and cmd == "ABWR" and reg[0] == "g": gw[(row, col)].append(clk)
        if cls == 1 and cmd == "RD" and reg[0] == "g": nr.append((clk, row, col))
    print(os.path.basename(p) + (f"   batches end at cycles {rel}" if rel else ""))
    for k in sorted(rng): r = rng[k]; print(f"  {'SPU' if k[0] == 0 else 'NTT'} {k[1]:4s} {k[2]:8s} rows {r[0]:5d} - {r[1]:5d}  commands {r[2]:6d}  cycles {r[3]} - {r[4]}")
    span = {}                                                            # position -> [(first, last, batch)] per batch that writes it
    for pos, w in gw.items():
        sp = []
        for c in w:
            b = batch(c)
            if sp and sp[-1][2] == b: sp[-1][1] = c
            else: sp.append([c, c, b])
        span[pos] = sp
    st = collections.Counter(); margin = []                              # margin: cycles between a read and the next write of its position
    for clk, row, col in nr:
        sp = span.get((row, col))
        if not sp: st[("unwritten", "-", region(row))] += 1; continue
        if any(a <= clk <= z for a, z, _ in sp): st[("half", batch(clk), region(row))] += 1; continue
        done = [b for a, z, b in sp if z < clk]; nxt = [a for a, z, b in sp if a > clk]
        if nxt: margin.append(min(nxt) - clk)
        st[("complete", done[-1], region(row)) if done else ("early", "-", region(row))] += 1
    print(f"  NTT reads of g: {len(nr)}")
    for (kind, b, reg), v in sorted(st.items(), key=lambda kv: (str(kv[0][1]), kv[0][0])):
        print(f"    {v:6d} {kind:9s} {reg}" + (f", the data of batch {b}" if kind == "complete" else f", during batch {b}" if kind == "half" else ""))
    print(f"  SPUs: {len(gw)} positions of g written, {min(map(len, gw.values()))} - {max(map(len, gw.values()))} writes each"
          + (f"; smallest gap between an NTT read and the SPUs' next write of the same position: {min(margin)} cycles" if margin else ""))
    print("  " + "; ".join(f"{k}: {cross[k]}" for k in ("SPU accesses to the NTT's rows", "NTT writes to the SPUs' rows")))
