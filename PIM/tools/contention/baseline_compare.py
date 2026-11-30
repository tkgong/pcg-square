#!/usr/bin/env python3
"""GPU-DPF-based baseline (GPU_baseline/gpudpf) against the archived half-tree baseline, both measured back to back by
GPU_baseline/gpudpf/run_radix_compare.sh on the same GPU, over the same tree shapes:
  1. the starting point (binary tree, one element per leaf)
  2. every measured shape (per-level arity, leaf width), same shape on both sides
  3. each side's best shape per cell, compute only
  4. with the network: serial (compute + network) and co-scheduled (max(compute, network)), each side's best shape per
     network; network lane of a shape = sum over levels [RTT + k u] + 2 [RTT + (A + 1)/2 u], u = lanes.alpha_bw, k = the
     128-bit values per instance a level's exchange carries: m - 1 (half-tree), m (GPU-DPF: one sum per child column)
  compute = DPF stage (best output-layer mode) + the fastest measured SM-only NTT of the cell.
Every section counts the cases where the GPU-DPF-based baseline is NOT slower than the half-tree one.
Usage: baseline_compare.py ORG [OUT_TXT]            report
       baseline_compare.py ORG --plan               shapes (c:t:logN:w;w;..:A) still to measure for the network cases"""
import csv, glob, io, contextlib, math, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "e2e"))
with contextlib.redirect_stdout(io.StringIO()):
    from lanes import alpha_bw, CFG, gm
ORG = sys.argv[1]; PLAN = "--plan" in sys.argv; OUT = sys.argv[2] if len(sys.argv) > 2 and not PLAN else None
GB = os.path.abspath(os.path.join(HERE, "..", "..", "..", "GPU_baseline"))
SCEN = [("alpha = 500 us (paper)", 0.5, float("inf")), ("40 Gbps (paper)", 0.0, 40e9), ("400 Mbps (paper)", 0.0, 400e6),
        ("0.5 ms + 40 Gbps", 0.5, 40e9), ("20 ms + 4 Gbps", 20.0, 4e9), ("50 ms + 400 Mbps", 50.0, 400e6)]
PER_MUL = ("merge", "cheddar", "f4c_full"); PER_OUT = ("ole", "ole_t", "olep", "olepb", "tpf", "tptf", "tpcf", "mpf", "strmf")


def sm_ntt(org):
    t = {}
    for p in sorted(glob.glob(os.path.join(GB, f"results_{org}", f"cheddar_bigN_{org}*.csv"))):
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            d = r.get("design")
            if d not in PER_MUL + PER_OUT or r.get("mismatches") != "0": continue
            k = (int(r["logN"]), int(r["batch"])); ms = float(r["ms_per_poly"]) * k[1] * (2 if d in PER_MUL else 1)
            t[k] = min(t.get(k, 1e30), ms)
    return t


def load(name):
    """(c,t,logN) -> {(levels tuple, A): best total ms over the output-layer modes}"""
    t = collections.defaultdict(dict); p = os.path.join(GB, f"results_{ORG}", f"{name}_radix_{ORG}.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            if r["status"] != "OK": continue
            k = (int(r["c"]), int(r["t"]), int(r["logN"])); s = (tuple(2 ** int(w) for w in r["widths"].split(";")), int(r["A"]))
            t[k][s] = min(t[k].get(s, 1e30), float(r["total_ms"]))
    return t


def net(levels, A, rtt, u, gd): return sum(rtt + (m - (0 if gd else 1)) * u for m in levels) + 2 * (rtt + (A + 1) / 2 * u)
def fmt(s):
    lv, A = s; out, i = [], 0
    while i < len(lv):
        j = i
        while j < len(lv) and lv[j] == lv[i]: j += 1
        out.append(f"{lv[i]}" + (f"x{j - i}" if j - i > 1 else "")); i = j
    return " ".join(out) + f" | A={A}"
def tops(bits):
    if bits == 0: yield []; return
    for w in range(1, 7):
        a, r = divmod(bits, w); yield ([2 ** r] if r else []) + [2 ** w] * a


G, H, NT = load("gpudpf"), load("halftree"), sm_ntt(ORG)
cells = sorted(set(G) & set(H))
if PLAN:   # per cell, network and side: the best estimated shape with other top arities over >= 2 bottom levels of a measured uniform shape
    plan = set()
    for k in cells:
        c, t, lg = k; n = lg + 1 - int(math.log2(t))
        for _, rtt, beta in SCEN:
            u = 0.0 if beta == float("inf") else alpha_bw(c, t, beta)
            for T, gd in ((G, True), (H, False)):
                best = None
                for (lv, A), ms in T[k].items():
                    cands = [list(lv)]; wb = lv[-1]; d = n - int(math.log2(A)); b = int(math.log2(wb))
                    if all(m == wb for m in lv[1:]):
                        cands += [top + [wb] * kb for kb in (2, 3) if kb * b < d for top in tops(d - kb * b)]
                    for levels in cands:
                        w = (max(ms + NT[(lg, c * c)], net(levels, A, rtt, u, gd)), sum(levels), tuple(levels), A)
                        if best is None or w[:2] < best[:2]: best = w
                if best and (best[2], best[3]) not in G[k]: plan.add(f"{c}:{t}:{lg}:{';'.join(str(int(math.log2(m))) for m in best[2])}:{best[3]}")
                if best and (best[2], best[3]) not in H[k]: plan.add(f"{c}:{t}:{lg}:{';'.join(str(int(math.log2(m))) for m in best[2])}:{best[3]}")
    print(" ".join(sorted(plan))); sys.exit(0)

L = [f"{ORG.upper()}: GPU-DPF-based baseline (gpudpf) vs the archived half-tree baseline, same job, same shapes. ratio = gpudpf / half-tree (> 1: gpudpf slower).", ""]
if not cells:
    L.append("no cell measured with both (results_%s/gpudpf_radix_%s.csv, halftree_radix_%s.csv)" % (ORG, ORG, ORG))
else:
    def stat(pairs, what):
        r = [g / h for g, h in pairs]; nf = sum(x <= 1.0 for x in r)
        return f"{what}: geomean {gm(r):.3f} (min {min(r):.3f}, max {max(r):.3f}) over {len(r)}; gpudpf not slower in {nf}"
    L.append("1. Starting point: binary tree, A = 1 (DPF stage, ms)")
    b = []
    for k in cells:
        n = k[2] + 1 - int(math.log2(k[1])); s = (tuple([2] * n), 1)
        if s in G[k] and s in H[k]: b.append((G[k][s], H[k][s])); L.append(f"     (c,t,logN)={k}: half-tree {H[k][s]:9.1f} | gpudpf {G[k][s]:9.1f} | {G[k][s] / H[k][s]:.3f}")
    if b: L.append("     " + stat(b, "ratio") + f"; geomean ms half-tree {gm(h for _, h in b):.1f}, gpudpf {gm(g for g, _ in b):.1f}")
    p = os.path.join(GB, f"results_{ORG}", f"gpudpf_baseline_{ORG}.csv")
    if os.path.exists(p):
        base = {(int(r["c"]), int(r["t"]), int(r["logN"])): float(r["total_ms"]) for r in csv.DictReader(open(p)) if r["status"] == "OK"}
        q = [(base[k], G[k][(tuple([2] * (k[2] + 1 - int(math.log2(k[1])))), 1)]) for k in cells if k in base and (tuple([2] * (k[2] + 1 - int(math.log2(k[1])))), 1) in G[k]]
        if q: L.append(f"     the baseline program (gpudpf_baseline, two-pass only) / this sweep's binary row (best mode): geomean {gm(a / b for a, b in q):.3f} over {len(q)} cells; {len(base)} cells in gpudpf_baseline_{ORG}.csv")
    L += ["", "2. Same shape on both sides (all measured shapes)"]
    same = [(k, s, G[k][s], H[k][s]) for k in cells for s in G[k] if s in H[k]]
    L.append("     " + stat([(g, h) for _, _, g, h in same], "ratio"))
    by = collections.defaultdict(list)
    for k, s, g, h in same: by[(s[1], s[0][-1])].append((g, h))
    for (A, wb), v in sorted(by.items()): L.append(f"       leaf width {A:2d}, bottom arity {wb:2d}: " + stat(v, "ratio"))
    fast = sorted(((g / h, k, s) for k, s, g, h in same if g <= h))[:12]
    for r, k, s in fast: L.append(f"       gpudpf not slower: {k} [{fmt(s)}] ratio {r:.3f}")
    L += ["", "3. Best shape per cell, compute only (DPF stage, ms)"]
    bb = []
    for k in cells:
        sg = min(G[k], key=G[k].get); sh = min(H[k], key=H[k].get); bb.append((G[k][sg], H[k][sh]))
        L.append(f"     (c,t,logN)={k}: half-tree {H[k][sh]:9.1f} [{fmt(sh)}] | gpudpf {G[k][sg]:9.1f} [{fmt(sg)}] | {G[k][sg] / H[k][sh]:.3f}")
    L.append("     " + stat(bb, "ratio") + f"; geomean ms half-tree {gm(h for _, h in bb):.1f}, gpudpf {gm(g for g, _ in bb):.1f}")
    L += ["", "4. With the network (DPF + fastest SM-only NTT; each side's best measured shape per network), ms geomean over the cells",
          f"     {'network':24s} | {'serial: half-tree':>18s} {'gpudpf':>9s} {'ratio':>6s} | {'co-scheduled: half-tree':>24s} {'gpudpf':>9s} {'ratio':>6s} | gpudpf not slower (serial / co-scheduled)"]
    for name, rtt, beta in SCEN:
        ser, cos = [], []
        for k in cells:
            c, t, lg = k; u = 0.0 if beta == float("inf") else alpha_bw(c, t, beta); ntt = NT[(lg, c * c)]
            v = {}
            for T, gd in ((G, True), (H, False)):
                v[gd] = (min(ms + ntt + net(s[0], s[1], rtt, u, gd) for s, ms in T[k].items()), min(max(ms + ntt, net(s[0], s[1], rtt, u, gd)) for s, ms in T[k].items()))
            ser.append((v[True][0], v[False][0])); cos.append((v[True][1], v[False][1]))
        L.append(f"     {name:24s} | {gm(h for _, h in ser):18.1f} {gm(g for g, _ in ser):9.1f} {gm(g / h for g, h in ser):6.3f} | {gm(h for _, h in cos):24.1f} {gm(g for g, _ in cos):9.1f} {gm(g / h for g, h in cos):6.3f}"
                 f" | {sum(g <= h for g, h in ser)} / {sum(g <= h for g, h in cos)} of {len(cells)}")
txt = "\n".join(L) + "\n"
if OUT: open(OUT, "w").write(txt)
print(txt)
