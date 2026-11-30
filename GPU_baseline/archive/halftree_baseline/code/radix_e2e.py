#!/usr/bin/env python3
"""Tree shape (per-level arity + leaf width) chosen per cell and network, for the GPU baseline and for PCG^2, each its own
best shape; both co-scheduled with the network.

  network lane of a shape   = sum over levels [RTT + (m - 1) u] + 2 [RTT + (A + 1)/2 u],  u = lanes.alpha_bw (the CW bytes of
                              one binary level, all batches, both directions, over the bandwidth); binary, A = 1 gives the
                              (n + 2)(RTT + u) of the existing model
  GPU baseline              = max(measured GPU DPF of that shape (radix_bench.cu, best conversion mode) + fastest measured
                              SM-only NTT, network lane)
  PCG^2 (AiM extension: no DRU, one unit per bank, 1 GHz) = max(SPU lane x slowdown, NTT lane x slowdown, network lane);
                              SPU / NTT lanes from the co-simulation window of the bottom 2^12 elements' shape (binary,
                              4-ary, 4-ary + leaf 8, 4-ary + leaf 16, 16-ary + leaf 16); the levels above the window are
                              few nodes (1/4096 of the work, not charged, as in every earlier window result) and take any
                              arity up to 64
Usage: radix_e2e.py OUT_TXT [--plan [ORG]]      (--plan: print the GPU shapes still to be measured, for run_radix_sweep.sh SHAPES=)"""
import csv, glob, io, contextlib, json, math, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "e2e"))
with contextlib.redirect_stdout(io.StringIO()):
    from reproduce import L_, CFG, gm
    from lanes import alpha_bw
OUT = sys.argv[1]; PLAN = "--plan" in sys.argv; PLAN_ORG = sys.argv[sys.argv.index("--plan") + 1] if PLAN and len(sys.argv) > sys.argv.index("--plan") + 1 else None
C = os.path.abspath(os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar"))
GB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "GPU_baseline"))
PER_MUL = ("merge", "cheddar", "f4c_full"); PER_OUT = ("ole", "ole_t", "olep", "olepb", "tpf", "tptf", "tpcf", "mpf", "strmf")


def sm_ntt(org):
    """(logN, batch) -> (ms per output, design): fastest measured SM-only NTT pipeline, 0 mismatches (as aim_ext.py)"""
    t = {}
    for p in sorted(glob.glob(os.path.join(GB, f"results_{org}", f"cheddar_bigN_{org}*.csv"))):
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            d = r.get("design")
            if d not in PER_MUL + PER_OUT or r.get("mismatches") != "0": continue
            k = (int(r["logN"]), int(r["batch"])); ms = float(r["ms_per_poly"]) * k[1] * (2 if d in PER_MUL else 1)
            if k not in t or ms < t[k][0]: t[k] = (ms, d)
    return t


MACH = {"l40s": "L40S", "b200": "B200"}
WIN = {"binary": ("win28_aimext", [2] * 12, 1), "4-ary": ("win29_radix_4a1", [4] * 6, 1), "4-ary+A8": ("win29_radix_4a8", [2, 4, 4, 4, 4], 8), "4-ary+A16": ("win29_radix_4a16", [4] * 4, 16),
       "16-ary+A16": ("win29_radix_16a16", [16, 16], 16)}
AALL = (1, 2, 4, 8, 16)
VAR = [("arity", "arity only (A = 1), in-unit arity <= 4", ["binary", "4-ary"], (1,)),
       ("full4", "arity + wide leaf, in-unit arity <= 4", ["binary", "4-ary", "4-ary+A8", "4-ary+A16"], AALL),
       ("full16", "arity + wide leaf, in-unit arity <= 16", list(WIN), AALL)]
SCEN = [("alpha = 500 us (paper)", 0.5, float("inf")), ("40 Gbps (paper)", 0.0, 40e9), ("400 Mbps (paper)", 0.0, 400e6),
        ("0.5 ms + 40 Gbps", 0.5, 40e9), ("20 ms + 4 Gbps", 20.0, 4e9), ("50 ms + 400 Mbps", 50.0, 400e6)]


def net(levels, A, rtt, u): return sum(rtt + (m - 1) * u for m in levels) + 2 * (rtt + (A + 1) / 2 * u)
def cwb(levels, A): return sum(m - 1 for m in levels) + (A + 1)
def top_shapes(bits):
    """level lists for `bits` address bits above a fixed bottom: uniform width 1..6 with a fix-up level on top"""
    if bits == 0: yield []; return
    for w in range(1, 7):
        a, r = divmod(bits, w); yield ([2 ** r] if r else []) + [2 ** w] * a
def fmt(levels, A):
    out, i = [], 0
    while i < len(levels):
        j = i
        while j < len(levels) and levels[j] == levels[i]: j += 1
        out.append(f"{levels[i]}" + (f"x{j - i}" if j - i > 1 else "")); i = j
    return " ".join(out) + f" | A={A}"


def gpu_rows(org):
    """(c,t,logN) -> {(levels tuple, A): best total ms over the conversion modes}"""
    t = collections.defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(GB, f"results_{org}", f"radix_{org}*.csv"))):
        for r in csv.DictReader(open(p)):
            if r["status"] != "OK": continue
            k = (int(r["c"]), int(r["t"]), int(r["logN"])); s = (tuple(2 ** int(w) for w in r["widths"].split(";")), int(r["A"]))
            t[k][s] = min(t[k].get(s, 1e30), float(r["total_ms"]))
    return t


def pcg_rows(org):
    out = {}
    for name, (d, lv, A) in WIN.items():
        p = os.path.join(C, d, "e2e.json")
        if os.path.exists(p):
            out[name] = {(r["c"], r["t"], r["logN"]): r for r in json.load(open(p)) if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"}
    return out


def best_pcg(k, n, PR, rtt, u, allow):
    best = None
    for name in allow:
        if name not in PR or k not in PR[name]: continue
        r = PR[name][k]; _, lv, A = WIN[name]; spu, ntt = r["spu_ms"] * r["spu_slow"], r["ntt_ms"] * r["ntt_slow"]
        for top in top_shapes(n - 12):
            levels = top + lv; x = net(levels, A, rtt, u); w = max(spu, ntt, x)
            cand = (w, cwb(levels, A), len(levels), levels, A, spu, ntt, x)
            if best is None or cand[:3] < best[:3]: best = cand
    return best


def gpu_candidates(k, n, G, est):
    """measured shapes; with est=True also unmeasured ones (top levels of another width over >= 2 bottom levels of a measured
    uniform shape), their compute estimated by that measured shape"""
    for (lv, A), ms in G.get(k, {}).items():
        yield list(lv), A, ms, True
        if not est: continue
        wb = lv[-1]; d = n - int(math.log2(A))
        if any(m != wb for m in lv[1:]): continue                      # stage-1 rows only: uniform with a fix-up on top
        b = int(math.log2(wb))
        for kb in (2, 3):
            if kb * b >= d: continue
            for top in top_shapes(d - kb * b):
                levels = top + [wb] * kb
                if (tuple(levels), A) not in G[k]: yield levels, A, ms, False


def best_gpu(k, n, G, ntt_ms, rtt, u, allowA, est=False):
    best = None
    for levels, A, ms, measured in gpu_candidates(k, n, G, est):
        if A not in allowA: continue
        x = net(levels, A, rtt, u); w = max(ms + ntt_ms, x)
        cand = (w, not measured, cwb(levels, A), levels, A, ms, x, measured)
        if best is None or cand[:3] < best[:3]: best = cand
    return best


L = ["Tree shape per cell and network: GPU baseline and PCG^2 (AiM extension: no DRU, one unit per bank, 1 GHz), each with its own best shape, both co-scheduled with the network.",
     "GPU DPF measured per shape (radix_bench.cu, best of 5, best conversion mode); PCG^2 lanes from the co-simulation windows of the bottom shapes (binary, 4-ary, 4-ary + leaf 8 / 16, 16-ary + leaf 16).",
     "The wide leaf (A elements per leaf seed, vector output correction word) is a protocol change not in the reference protocol; 'arity only' keeps A = 1 (the half-tree protocol's own branching width).",
     "In-unit arity m needs m - 1 correction-word registers (128 b each) and a 4 m column store queue in the SPU: 3 / 16 at arity 4, 15 / 64 at arity 16.", ""]
plan = set()
bnd = lambda p: "net" if p[7] > max(p[5], p[6]) else "SPU" if p[5] >= p[6] else "NTT"
for org in ("l40s", "b200"):
    G = gpu_rows(org); PR = pcg_rows(org); LN = L_(MACH[org]); NT = sm_ntt(org)
    cells = sorted(k for k in PR.get("binary", {}) if k in LN)
    L.append(f"== {MACH[org]}" + ("" if G else ": GPU baseline shapes not measured on this GPU (pending B200 silicon); PCG^2 times only"))
    both = [(LN[k]["gpu_dpf_g"], G[k][s]) for k in cells for s in [(tuple([2] * LN[k]["n"]), 1)] if s in G.get(k, {})]
    if both: L.append(f"   binary shape, radix_bench vs the recorded GPU DPF lane: geomean ratio {gm(b / a for a, b in both):.3f} over {len(both)} cells")
    for name, rtt, beta in SCEN:
        today, res = {}, {v[0]: {} for v in VAR}
        for k in cells:
            c, t, lg = k; n = LN[k]["n"]; u = 0.0 if beta == float("inf") else alpha_bw(c, t, beta); ntt_b = NT[(lg, c * c)][0]
            p0 = best_pcg(k, n, PR, rtt, u, ["binary"]); x0 = net([2] * n, 1, rtt, u)
            p0 = (max(p0[5], p0[6], x0), 0, 0, [2] * n, 1, p0[5], p0[6], x0)
            today[k] = (max(LN[k]["gpu_dpf_g"] + ntt_b, x0), p0)
            for v, _, names, allowA in VAR:
                p = best_pcg(k, n, PR, rtt, u, [x for x in names if x in PR])
                if not G or k not in G: res[v][k] = (None, p); continue
                if PLAN and PLAN_ORG in (None, org):
                    g = best_gpu(k, n, G, ntt_b, rtt, u, allowA, est=True)
                    if g: plan.add(f"{c}:{t}:{lg}:{';'.join(str(int(math.log2(m))) for m in g[3])}:{g[4]}")
                g = best_gpu(k, n, G, ntt_b, rtt, u, allowA)
                if g: res[v][k] = (g, p)
        def line(pairs):   # [(k, gpu ms, pcg ms)]
            per = collections.defaultdict(list)
            for k, g, p in pairs: per[k[:2]].append(g / p)
            return f"{max(gm(x) for x in per.values()):5.2f} / {gm(g / p for _, g, p in pairs):5.2f}  (GPU {gm(g for _, g, _ in pairs):7.1f} ms, PCG^2 {gm(p for _, _, p in pairs):6.1f} ms)"
        L.append(f"   {name}: speedup best (c,t) / geomean")
        L.append(f"       {'today (binary, A = 1), ' + str(len(cells)) + ' cells':52s}: {line([(k, today[k][0], today[k][1][0]) for k in cells])}  PCG^2 bound by {dict(collections.Counter(bnd(today[k][1]) for k in cells))}")
        for v, vname, _, _ in VAR:
            R = res[v]
            if G:
                ks = sorted(k for k in R if R[k][0])
                if not ks: continue
                L.append(f"       {vname + ', ' + str(len(ks)) + ' cells':52s}: {line([(k, R[k][0][0], R[k][1][0]) for k in ks])}  PCG^2 bound by {dict(collections.Counter(bnd(R[k][1]) for k in ks))};"
                         f" today on these cells {gm(today[k][0] / today[k][1][0] for k in ks):.2f}")
                if v == "full4":
                    for ct in CFG:
                        k = next((k for k in ks if k[:2] == ct and k[2] == 22), None) or next((k for k in ks if k[:2] == ct), None)
                        if k is None: continue
                        g, p = R[k]
                        L.append(f"           (c,t,logN)={k}: GPU [{fmt(g[3], g[4])}] DPF {g[5]:.1f} ms, net {g[6]:.1f} -> {g[0]:.1f} ms | PCG^2 [{fmt(p[3], p[4])}] SPU {p[5]:.1f}, NTT {p[6]:.1f}, net {p[7]:.1f} -> {p[0]:.1f} ms")
            else:
                L.append(f"       PCG^2 {vname:46s}: {gm(R[k][1][0] for k in cells):6.1f} ms geomean ({len(cells)} cells), bound by {dict(collections.Counter(bnd(R[k][1]) for k in cells))}")
    L.append("")
if PLAN:
    print(" ".join(sorted(plan)))
else:
    txt = "\n".join(L) + "\n"; open(OUT, "w").write(txt); print(txt)
