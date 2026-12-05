#!/usr/bin/env python3
"""A100 (80 GB, HBM2e), measured GPU against the simulated SPUs, one SPU per bank (1280 SPUs, 1 GHz).
GPU side: MEASURED on an A100-SXM4-80GB (Explorer jobs 12402942 / 12402943 / 12412210), read from the job's reports in
  GPU_baseline/results_a100/*.txt (the reports as the job's operator sent them; the csv files are not in the repository yet,
  so only what the reports print is used: the baseline program's DPF time per cell, the best time per NTT design, the
  kernel times of the rounds sweep, the report's geomeans with the network).
PIM side: SIMULATED (Ramulator2, HBM2E_A100 / HBM2E_3200, 80 pseudo-channels x 16 banks, the window traces of
  e2e_window.py), SPU alone (a100_est/); the co-run slowdowns of the two lanes from the A100's co-simulated windows
  (win30_aimext_a100: the SPU trace beside the olepb pipeline's memory traffic, sized from the A100's measured times),
  beside another GPU's windows (L40S, B200) and none, for comparison.
End to end, aim_ext.py's rule: baseline = max(GPU DPF + fastest SM-only NTT, network), PCG^2 = max(SPU lane x slowdown,
  NTT lane x slowdown, network); NTT lane of PCG^2 = the olepb pipeline on the SMs (as in the co-simulated windows).
Usage: a100_measured.py [OUT_TXT]"""
import collections, csv, io, contextlib, json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "e2e"))
with contextlib.redirect_stdout(io.StringIO()):
    from lanes import alpha_bw
GB = os.path.join(HERE, "..", "..", "..", "GPU_baseline"); RA = os.path.join(GB, "results_a100")
W = os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar")
gm = lambda v: (lambda v: math.exp(sum(map(math.log, v)) / len(v)))(list(v))
rd = lambda f: open(os.path.join(RA, f)).read().splitlines()
NSPU, TCK = 80 * 16, 0.625
SCEN = [("alpha = 500 us (paper)", 0.5, float("inf")), ("40 Gbps (paper)", 0.0, 40e9), ("400 Mbps (paper)", 0.0, 400e6),
        ("0.5 ms + 40 Gbps", 0.5, 40e9), ("20 ms + 4 Gbps", 20.0, 4e9), ("50 ms + 400 Mbps", 50.0, 400e6)]
def net(levels, A, rtt, u): return sum(rtt + (m - 1) * u for m in levels) + 2 * (rtt + (A + 1) / 2 * u)   # baseline_compare.py's

# ---- measured GPU ------------------------------------------------------------------------------------------------------
G = {}     # (c,t,logN) -> (expand, output, total) ms, the baseline program (gpudpf_baseline), binary tree, A = 1
for l in rd("gpudpf_vs_halftree_a100.txt"):
    m = re.match(r"\s+\((\d+), (\d+), (\d+)\)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \|", l)
    if m: G[tuple(map(int, m.groups()[:3]))] = tuple(map(float, m.groups()[3:]))
NT, OLEPB, sec = {}, {}, 0     # (logN, batch) -> ms per output: fastest SM-only design of the report; the olepb pipeline
for l in rd("cheddar_bigN_a100.txt"):
    if l.startswith("PCG output"): sec = 1
    f = [x.strip() for x in l.split("|")]; h = f[0].split(); num = lambda s: float(s.split()[0])
    if sec == 0 and len(h) == 2 and h[0].isdigit() and len(f) >= 5:      # merge | Cheddar | four-step SM lane | four-step, transposes on SMs
        k = (int(h[0]), int(h[1])); NT[k] = min(NT.get(k, 1e30), 2 * k[1] * min(num(f[1]), num(f[2]), num(f[4])))
    if sec == 1 and len(h) == 3 and h[0].isdigit():                      # 2 x Cheddar | ole | ole_t | olep | olepb
        k = (int(h[0]), int(h[1])); NT[k] = min(NT.get(k, 1e30), k[1] * min(num(f[i]) for i in (2, 3, 4, 5))); OLEPB[k] = k[1] * num(f[5])
RND = {}   # rounds -> (PRF G blocks/s, with mod p, memory roof GB/s, hash, children, sums, scatter ms); t = 16, logN = 23, 2^28 leaves
for l in rd("gpudpf_rounds_a100.txt"):
    m = re.match(r"\s+(\d+) \|\s+([\d.]+) \(\s*([\d.]+)\)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+) \(.*?\)\s+([\d.]+) \(.*?\)\s+([\d.]+) \(.*?\)\s+([\d.]+) \(", l)
    if m: RND[int(m.group(1))] = tuple(map(float, m.groups()[1:]))
REP = {}   # network -> (serial gpudpf, co-scheduled gpudpf) geomean ms over the report's cells, each side's best measured shape
for l in rd("baseline_compare_a100.txt"):
    f = [x.strip() for x in l.split("|")]
    if len(f) == 4 and f[0] in [s[0] for s in SCEN]: REP[f[0]] = (float(f[1].split()[1]), float(f[2].split()[1]), int(f[3].split()[-1]))

# ---- simulated SPU windows (SPU alone) -----------------------------------------------------------------------------------
def cyc(p): return int(re.search(r"pim_done_cycles:\s*(\d+)", open(p).read()).group(1))
SH = [("binary, A = 1", "", 2, 1), ("binary, A = 16", "_r22222222a16", 2, 16), ("4-ary, A = 1", "_r444444a1", 4, 1), ("4-ary, A = 8", "_r24444a8", 4, 8),
      ("4-ary, A = 16", "_r4444a16", 4, 16), ("16-ary, A = 16", "_r1616a16", 16, 16)]
WIN = {tag: cyc(os.path.join(W, "a100_est", f"spu_a100_chacha_x1_i16_n12_rmw_u16_sb{tag}_clk.out")) for _, tag, _, _ in SH}
def spu(tag, k):   # e2e_window.py --spu-lane sim --occupancy range: window = 16 subtrees of 2^12 leaves per SPU
    c, t, lg = k; return WIN[tag] / 16 * TCK / 1e6 * math.ceil(c * c * t * t * (2 * (1 << lg) // t) / NSPU / 4096)
def radix_levels(org):   # the swept shapes' levels per cell (the sweep is the same on every GPU): (c,t,logN) -> {(m, A): levels}
    T = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(GB, f"results_{org}", f"gpudpf_radix_{org}.csv"))):
        k = (int(r["c"]), int(r["t"]), int(r["logN"])); lv = tuple(2 ** int(w) for w in r["widths"].split(";")); A = int(r["A"])
        if all(x == lv[-1] for x in lv[1:]) and ((lv[-1], A) not in T[k] or len(lv) < len(T[k][(lv[-1], A)])): T[k][(lv[-1], A)] = lv
    return T
LV = radix_levels("b200")
def levels(k, m, A): return (2,) * (k[2] + 1 - int(math.log2(k[1]))) if (m, A) == (2, 1) else LV[k].get((m, A))
def slow(org, d="win30_aimext"):     # co-run slowdowns of the two lanes in a co-simulated window (binary tree), per cell
    p = os.path.join(W, d, "e2e.json")
    return {(r["c"], r["t"], r["logN"]): (r["spu_slow"], r["ntt_slow"]) for r in (json.load(open(p)) if os.path.exists(p) else [])
            if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"}
SL = {"none": {}, "A100's": slow("a100", "win30_aimext_a100"), "L40S's": slow("l40s"), "B200's": slow("b200")}
SL = {k: v for k, v in SL.items() if v or k == "none"}

cells = sorted(G); bw = RND[8][2]; ph, pc = RND[8][0], RND[8][1]; lv28 = float(1 << 28)
L = ["A100-SXM4-80GB: GPU MEASURED (reports of the Explorer jobs, GPU_baseline/results_a100/*.txt); SPUs SIMULATED, one per bank: 1280 SPUs at 1 GHz, SPU alone (a100_est/).",
     "Not available for the A100 yet: the interference measurement on the GPU (job killed at its time limit; it would check the co-simulation's NTT traffic model), power (job failed).", ""]
L.append("1. Where the GPU baseline's DPF stage sits (rounds sweep, one block, t = 16, logN = 23, 2^28 leaves, 8 rounds)")
L.append(f"   measured roofs: memory {bw:.0f} GB/s, ChaCha8 {ph:.2f} G blocks/s (with mod p {pc:.2f}); ridge {ph / bw:.4f} blocks/B = {bw / ph:.0f} B per block (L40S 9, B200 107)")
h, ch, su, sc = RND[8][3:]; g_el = lv28 / 32      # 2 t leaves per element of g, t = 16
K = [("level hash", lv28 / h / 1e6, min(ph, bw / 32), "cmp" if ph < bw / 32 else "mem", "G blocks/s"), ("children", lv28 * 64 / ch / 1e6, bw, "mem", "GB/s"),
     ("sums", lv28 / su / 1e6, min(pc, bw / 16), "cmp" if pc < bw / 16 else "mem", "G blocks/s"),
     ("scatter", lv28 / sc / 1e6, min(pc, bw * lv28 / (16 * lv28 + 16 * g_el)), "cmp" if pc < bw * lv28 / (16 * lv28 + 16 * g_el) else "mem", "G blocks/s")]
for (n, v, b, w, u), ms, i in zip(K, RND[8][3:], range(4)):
    L.append(f"   {n:10s} {ms:7.3f} ms  {v:8.1f} {u:10s} = {100 * v / b:3.0f}% of its bound ({'compute' if w == 'cmp' else 'memory'} roof);  time at 2 / 32 rounds: {RND[2][3 + i] / ms:.2f}x / {RND[32][3 + i] / ms:.2f}x")
tk = sum(RND[8][3:]); L.append(f"   kernels bound by the compute roof: {100 * (h + su + sc) / tk:.0f}% of the kernel time; the PRF alone at 2 / 32 rounds: {RND[2][0] / ph:.1f}x / {RND[32][0] / ph:.2f}x its rate at 8")

L += ["", f"2. DPF stage, binary tree, A = 1: GPU baseline ms (measured: expand, output layer, total) | {NSPU} SPUs ms (simulated, alone) | GPU / SPU",
      f"   SPU window: {WIN['']:,} CK x {TCK} ns = {WIN[''] * TCK / 1e6:.3f} ms per 16 subtrees of 2^12 leaves per SPU = {65536 * NSPU / (WIN[''] * TCK):.1f} G leaves/s"]
for k in cells:
    L.append(f"   (c,t,logN)={str(k):13s}: {G[k][0]:7.1f} {G[k][1]:7.1f} {G[k][2]:7.1f} | {spu('', k):7.2f} | {G[k][2] / spu('', k):5.2f}x")
r = [G[k][2] / spu("", k) for k in cells]
L.append(f"   geomean over {len(cells)} cells: GPU {gm(G[k][2] for k in cells):.1f} ms, SPU {gm(spu('', k) for k in cells):.2f} ms, GPU / SPU {gm(r):.2f}x (min {min(r):.2f}, max {max(r):.2f})")
for c, t in sorted({k[:2] for k in cells}): L.append(f"     (c,t)=({c},{t}): {gm(G[k][2] / spu('', k) for k in cells if k[:2] == (c, t)):.2f}x")
L.append("   before the measurement (a100_estimate.txt, GPU interpolated from L40S and B200): 3.81x .. 9.34x, middle 5.63x; measured L40S 2.20x, B200 9.10x")

def e2e(k, name, rtt, beta, sl, seq=False, tag="", m=2, A=1):
    c, t, lg = k; u = 0.0 if beta == float("inf") else alpha_bw(c, t, beta); nb = net((2,) * (lg + 1 - int(math.log2(t))), 1, rtt, u)
    ss, ns = sl.get(k, (1.0, 1.0)); s = spu(tag, k); n = OLEPB[(lg, c * c)]; npim = net(levels(k, m, A), A, rtt, u)
    base = G[k][2] + NT[(lg, c * c)]
    if seq: return (base + nb) / (s + n + npim), "-"
    p = max(s * ss, n * ns, npim); return max(base, nb) / p, "SPU" if p == s * ss else "NTT" if p == n * ns else "net"
L += ["", f"3. End to end, binary tree, A = 1, {len(cells)} cells, geomean (cells of PCG^2 bound by the SPU lane / the NTT lane / the network)",
      f"   baseline NTT = fastest SM-only design of the report (geomean {gm(NT[(k[2], k[0] ** 2)] for k in cells):.2f} ms; DPF {gm(G[k][2] for k in cells):.1f} ms); NTT lane of PCG^2 = olepb (geomean {gm(OLEPB[(k[2], k[0] ** 2)] for k in cells):.2f} ms)",
      "   co-run slowdowns of the two lanes       | " + " | ".join(f"{s[0]:^26s}" for s in SCEN[:3])]
for sn, sl in SL.items():
    ks = [k for k in cells if not sl or k in sl]; row = []
    for name, rtt, beta in SCEN[:3]:
        v = [e2e(k, name, rtt, beta, sl) for k in ks]; cnt = collections.Counter(x[1] for x in v); row.append(f"{gm(x[0] for x in v):5.2f}x ({cnt['SPU']} / {cnt['NTT']} / {cnt['net']})")
    L.append(f"   {sn + (' co-simulated window' if sl else ' (the lanes alone)'):39s} | " + " | ".join(f"{x:^26s}" for x in row) + f"   [{len(ks)} cells]")
if "A100's" in SL:
    v = SL["A100's"]; L.append(f"   contention on the A100 (its co-simulated window, {len(v)} cells): SPU lane x {gm(x[0] for x in v.values()):.4f} (max {max(x[0] for x in v.values()):.4f}), NTT lane x {gm(x[1] for x in v.values()):.3f} (max {max(x[1] for x in v.values()):.3f})")
L.append("   before the measurement (a100_estimate.txt): 3.8x .. 9.4x (middle 5.7x) / the same / 2.5x .. 5.2x (middle 3.4x); measured L40S 2.22 / 2.22 / 1.92, B200 8.46 / 9.16 / 3.29 (22 cells)")

L += ["", "4. Communication-aware scheduling and tree shape (no co-run slowdown), geomean: baseline ms | PCG^2 ms | speedup",
      "   serial = DPF + NTT + network rounds one after another; co-scheduled = the network rounds overlap the computation (max);",
      "   best shape: the baseline's best measured shape per network (the job's report, baseline_compare_a100.txt: produced before the per-multiply NTT rows existed)",
      "               against the best of the six simulated SPU shapes per cell and network; ratio of the two geomeans over the report's cells",
      f"   {'network':24s} | {'binary A = 1, serial':^30s} | {'binary A = 1, co-scheduled':^30s} | {'best shape, co-scheduled':^36s}"]
c25 = sorted(k for k in LV if all(levels(k, m, A) for _, _, m, A in SH))
for name, rtt, beta in SCEN:
    row = []
    for seq in (True, False):
        num, den = [], []
        for k in cells:
            c, t, lg = k; u = 0.0 if beta == float("inf") else alpha_bw(c, t, beta); nb = net(levels(k, 2, 1), 1, rtt, u); b = G[k][2] + NT[(lg, c * c)]; s = spu("", k); n = OLEPB[(lg, c * c)]
            num.append(b + nb if seq else max(b, nb)); den.append(s + n + nb if seq else max(s, n, nb))
        row.append(f"{gm(num):7.1f} | {gm(den):7.2f} | {gm(num) / gm(den):5.2f}x")
    best = []; pick = collections.Counter()
    for k in c25:
        c, t, lg = k; u = 0.0 if beta == float("inf") else alpha_bw(c, t, beta)
        v = min((max(spu(tag, k), OLEPB[(lg, c * c)], net(levels(k, m, A), A, rtt, u)), nm) for nm, tag, m, A in SH); best.append(v[0]); pick[v[1]] += 1
    ok = REP[name][2] == len(c25)
    row.append(f"{REP[name][1]:7.1f} | {gm(best):7.2f} | {REP[name][1] / gm(best):5.2f}x" + ("" if ok else " (cell sets differ)"))
    L.append(f"   {name:24s} | " + " | ".join(row) + "   SPU shapes picked: " + ", ".join(f"{a} x{b}" for a, b in pick.most_common(3)))
L.append(f"   binary columns: {len(cells)} cells (the baseline program's cells); best-shape column: {len(c25)} cells (the report's)")
L.append("   SPU windows of the wide-leaf and m-ary shapes: the per-op cycle counts are the generator's formula (gen_dpf_tree_trace.py --radix / --leaf-a), not RTL.")
# ---- 5. Ironman (aim_ext.py's section 2, the revision's method) ---------------------------------------------------------------
# GGM-only throughput, 4-ary expansion: units x 8 lanes x f / 155 cycles x 3 leaves per block for the revision's array (2 banks
# per unit at the DRAM clock), scaled by the simulated speed of this array (1 unit per bank at 1 GHz) against that array on
# the same memory.  Ironman as in the revision: one core per (pseudo-)channel, one leaf per DRAM clock cycle.
t0 = cyc(os.path.join(W, "a100_est", "ref_2bank", "spu_a100_chacha_x1_i16_n12_rmw_clk.out")); t1 = WIN[""]
t1n = cyc(os.path.join(W, "win30_aimext_a100", "spu_a100_chacha_x1_i16_n12_rmw_u16_sb_nom.out")) if os.path.exists(os.path.join(W, "win30_aimext_a100", "spu_a100_chacha_x1_i16_n12_rmw_u16_sb_nom.out")) else None
F0, CH = 1.6, 80; thr0 = CH * 8 * 8 * F0 / 155 * 3; sc = 2 * t0 / t1; thr = thr0 * sc; iron0 = CH * F0; iron = CH * 1.0   # Ironman at 1 GHz (iron0: at the DRAM clock, the revision's choice)
SPU_MM2 = 0.253776; ARX = SPU_MM2 * 24.993 / 251.120; INC = SPU_MM2 * 36.05 / 82.83; IRON_MM2 = 0.0052   # aim_ext.py's constants
L += ["", "5. GGM throughput and footprint ADP against Ironman (aim_ext.py's method; Ironman: one core per pseudo-channel), every SPU and every Ironman core at 1 GHz",
      f"   simulated array speed vs the revision's array (2 banks per unit, DRAM clock) on HBM2E_A100: 1 unit/bank at 1 GHz {sc:.3f}x" + (f", at the DRAM clock {2 * t0 / t1n:.3f}x" if t1n else "") + f" (clock ratio alone: {2 / F0:.3f}x)",
      f"   GGM throughput {thr:.0f} G leaves/s vs Ironman {iron:.0f} G ({CH} cores) -> {thr / iron:.2f}x  (Ironman's cores at the DRAM clock, {F0} GHz, as in the revision: {iron0:.0f} G, {thr / iron0:.2f}x; the revision's array against that: {thr0:.0f} G, {thr0 / iron0:.2f}x)",
      "   footprint ADP per stack footprint (one die's area), as the revision's B200 row (64 SPUs and 32 Ironman cores on 121 mm2): an HBM2e stack = 16 pseudo-channels, 256 banks on 8 dies",
      "   -> 32 SPUs on a die's area, 16 Ironman cores; the 8-die stack and the die area are ASSUMPTIONS (not in the revision): 92 and 121 mm2"]
for name, a in (("ARX logic only (Table III Compute share)", ARX), ("ChaCha-specific increment over an AiM unit (RTL share)", INC), ("whole SPU", SPU_MM2)):
    g = [thr / iron * (die + 16 * IRON_MM2) / (die + 32 * a) for die in (92.0, 121.0)]
    L.append(f"      added area = {name:54s}: {a * 1e3:6.2f}e-3 mm2/unit x 32 = {32 * a:6.3f} mm2 -> ADP gain {g[0]:.2f}x (92 mm2) .. {g[1]:.2f}x (121 mm2)")
# ---- 6. interference measured on the A100 against the co-simulated NTT slowdown --------------------------------------------
# cheddar_interfere_ole_a100.txt: the PCG-output NTT (ole, ole_t; batch 16) beside an aggressor that reads the memory like the
# SPUs (row burst) or as a stream, net of the sleep-only control, interpolated at four shares of the nominal bandwidth.
IP = os.path.join(GB, "results_a100", "cheddar_interfere_ole_a100.txt")
if os.path.exists(IP):
    IT = open(IP).read(); hd = re.search(r"(\d+) of (\d+) rows have mismatches", IT); sh = {}
    for blk in IT.split("\nshare ")[1:]:
        v = [(float(m.group(1)), float(m.group(2))) for m in re.finditer(r"\|\s+[\d.]+ \|\s+([\d.]+) \|\s+([\d.]+) \|", blk)]
        sh[float(blk.split("%")[0])] = v
    L += ["", f"6. Interference measured on the A100 ({hd.group(2)} rows, {hd.group(1)} with mismatches; aggressor sizes 8 .. 64 thread blocks; each of the 10 runs reached its 10-minute limit:",
          "   290 of the 360 rows): PCG-output NTT (ole, ole_t; batch 16, logN 20 .. 24) beside the aggressor / beside the sleep-only control",
          "   aggressor's share of the nominal 2048 GB/s | row burst (the SPUs' pattern): geomean (min - max) | stream: geomean (min - max)"]
    for k, v in sorted(sh.items()):
        rb = [x for x, _ in v]; st = [x for _, x in v]
        L.append(f"   {k:4.1f}% | x{gm(rb):.3f} ({min(rb):.3f} - {max(rb):.3f}) | x{gm(st):.3f} ({min(st):.3f} - {max(st):.3f})   ({len(v)} rows)")
    for nm, wd in (("single window (win30_aimext_a100)", "win30_aimext_a100"), ("pipelined batches, two copies of g (win31_pipe)", "win31_pipe")):
        jp = os.path.join(W, wd, "e2e.json")
        if os.path.exists(jp):
            X = [r for r in json.load(open(jp)) if r["org"] == "a100" and r["design"] == "olepb" and r["tier"] == "fast"]
            L.append(f"   co-simulated NTT lane (olepb) beside the SPUs, {nm}: x{gm([r['ntt_slow'] for r in X]):.3f} (max {max(r.get('ntt_slow_max', r['ntt_slow']) for r in X):.3f}), {len(X)} cells")
    L.append("   (a value below 1 at the 5% share: the smallest aggressor's effect is inside the run-to-run spread of the control)")
txt = "\n".join(L) + "\n"
if len(sys.argv) > 1: open(sys.argv[1], "w").write(txt)
print(txt)
