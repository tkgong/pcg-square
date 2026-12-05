#!/usr/bin/env python3
"""Address-level check of the DPF -> NTT dependency in a co-simulated window: when does the NTT lane read each position of
g (the rows the SPUs' pass 2 accumulates into) and when do the SPUs write it?  Input: the simulator's command dump of
channel 0 (CMD_TRACE=<file> ramulator2 ..., one line per column access: clk class command channel pc bg bank row col;
class 0 = SPU, 1 = NTT on the SMs).  Regions by row (gen_dpf_tree_trace.py --single-bank, ntt_jobs.py): tree < 1024,
g 1024 .. 16383 (the NTT reads from SPU_G_ROW = 1536), NTT read buffers 16384 .., NTT write buffers 20480 ..
Usage: g_dependency.py DUMP[.gz] [DUMP ...]"""
import collections, gzip, os, sys
for p in sys.argv[1:]:
    rng = collections.defaultdict(lambda: [1 << 30, -1, 0, 1 << 60, -1]); gw = collections.defaultdict(list); nr = []
    for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p)):
        f = l.split(); clk, cls, cmd, row, col = int(f[0]), int(f[1]), f[2], int(f[7]), int(f[8])
        reg = "tree" if row < 1024 else "g" if row < 16384 else "ntt_rd" if row < 20480 else "ntt_wr"
        r = rng[(cls, cmd, reg)]; r[0] = min(r[0], row); r[1] = max(r[1], row); r[2] += 1; r[3] = min(r[3], clk); r[4] = max(r[4], clk)
        if cls == 0 and cmd == "ABWR" and reg == "g": gw[(row, col)].append(clk)
        if cls == 1 and cmd == "RD" and reg == "g": nr.append((clk, row, col))
    print(os.path.basename(p))
    for k in sorted(rng): r = rng[k]; print(f"  {'SPU' if k[0] == 0 else 'NTT'} {k[1]:4s} {k[2]:6s} rows {r[0]:5d} - {r[1]:5d}  commands {r[2]:6d}  cycles {r[3]} - {r[4]}")
    st = collections.Counter()
    for clk, row, col in nr:
        w = gw.get((row, col))
        st["a position the SPUs do not write in this window" if not w else "before the SPUs' first write of the window" if clk < w[0] else
           "after the SPUs' last write" if clk > w[-1] else "BETWEEN the SPUs' first and last write (half-accumulated)"] += 1
    print(f"  NTT reads of g: {len(nr)}: " + "; ".join(f"{v} {k}" for k, v in st.items()))
    print(f"  SPUs: {len(gw)} positions of g, {min(map(len, gw.values()))} - {max(map(len, gw.values()))} writes each, first write at cycle {min(v[0] for v in gw.values())}; NTT's last read of g at cycle {max(x[0] for x in nr)}")
