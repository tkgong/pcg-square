#!/usr/bin/env python3
"""Component ablation of PCG^2 on four platforms (L40S, RTX PRO 6000, A100, B200), CURRENT configuration (one SPU per bank
at 1 GHz, no DRU, olepb pipeline on the SMs), geomean over the cells measured on each GPU.  Cumulative rows:
  GPU baseline          max(T_dpf + T_ntt, T_net)                   measured GPU DPF + fastest measured SM-only NTT, network overlapped
  + SPU                 T_spu0 + T_ntt + T_net                      the DPF on a BASIC SPU (node-major seeds, no load-compute pipeline); lanes one after another
  + co-schedule         max(T_spu0 s, T_ntt s', T_net)              SPU lane, NTT lane and network rounds side by side (co-run slowdowns s, s' co-simulated)
  + SPU data layout     max(T_spu1 s, T_ntt s', T_net)              word-major (SIMD-aligned) seeds
  + load-compute pipe   max(T_spu  s, T_ntt s', T_net) = full PCG^2  the LSU overlaps load, compute and store
SPU variants (simulated windows, 16 subtrees of 2^12 leaves per SPU):
  node-major   gen_dpf_tree_trace.py --node-major: same SPU, no shuffle unit; a 256-bit register (one word of 8 seeds) is gathered
               from / scattered to the 32-bit slots of 4 columns -> 4 x the seed-column reads and writes of an op, compute unchanged   [MODEL]
  no pipeline  controller fpu_gate_issue = true, ggm_compute_overlap = false: an op's compute starts when its last load has arrived and
               the unit takes the next op's last load only when that compute is done.  The op's stores are not ordered after its
               compute by the simulator, so the cost of the missing pipeline is a LOWER bound                                         [MODEL]
Each variant's lanes and co-run slowdowns: its own pipelined co-simulation (abl_nopipe_nm, abl_nopipe, win32_stall*); while a
variant's co-simulation has not finished, its SPU lane = the full design's x (its window alone / the full design's window alone) with
the full design's slowdowns (printed as "window only").
T_net = (tree levels + 2) x alpha.   Usage: ablation_components.py [OUT_DIR]   -> OUT_DIR/ablation_components.{txt,tex}"""
import io, contextlib, json, math, os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm      # the cells measured on each GPU
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
GPUS = [("L40S", "GDDR6", "l40s", "win32_stall"), ("RTX PRO 6000", "GDDR7", "pro6000", "win32_stall_pro6000"), ("A100", "HBM2e", "a100", "win32_stall"), ("B200", "HBM3e", "b200", "win32_stall")]
VAR = [("abl_nopipe_nm", "rmwnm"), ("abl_nopipe", "rmw")]          # basic SPU; + data layout
ROWS = ["GPU baseline", "$+$ SPU", "$+$ co-schedule", "$+$ SPU data layout", "$+$ SPU load-compute pipeline (full \\sys)"]
alpha_bw = lambda c, t, beta: 2 * c * c * 16 * t * t * 8 / beta * 1e3     # ms (e2e/lanes.py)
rounds = lambda k: k[2] + 1 - int(math.log2(k[1])) + 2
NET = [("alpha = 500 us", lambda k: 0.5), ("40 Gbps", lambda k: alpha_bw(k[0], k[1], 40e9)), ("400 Mbps", lambda k: alpha_bw(k[0], k[1], 400e6))]


def load(wd, org):
    p = os.path.join(W, wd, "e2e.json")
    return {(r["c"], r["t"], r["logN"]): r for r in json.load(open(p)) if r["org"] == org and r["design"] == "olepb" and r["tier"] == "fast"} if os.path.exists(p) else None


def window_ck(wd, org, tag):
    m = re.search(r"pim_done_cycles:\s*(\d+)", open(os.path.join(W, wd, f"spu_{org}_chacha_x1_i16_n12_{tag}_u16_sb_clk.out")).read())
    return int(m.group(1))


L = [__doc__.split("Usage")[0].strip(), ""]; TAB = {}
for name, mem, org, wfull in GPUS:
    G, NT = gpu_times(org); F = load(wfull, org); ks = sorted(k for k in F if k in G); full_ck = F[ks[0]]["spu_alone_ck"]
    V = []; note = []
    for wd, tag in VAR:
        R = load(wd, org); ck = window_ck(wd, org, tag)
        if R: V.append({k: (R[k]["spu_ms"], R[k]["spu_slow"], R[k]["ntt_ms"], R[k]["ntt_slow"]) for k in ks}); assert abs(R[ks[0]]["spu_alone_ck"] - ck) < 1
        else: V.append({k: (F[k]["spu_ms"] * ck / full_ck, F[k]["spu_slow"], F[k]["ntt_ms"], F[k]["ntt_slow"]) for k in ks}); note.append(wd)
        L.append(f"{name}: SPU window {wd}: {ck:,} CK = x{ck / full_ck:.3f} of the full design's {full_ck:,.0f}" + ("" if R else "   (window only: co-simulation not finished)"))
    V.append({k: (F[k]["spu_ms"], F[k]["spu_slow"], F[k]["ntt_ms"], F[k]["ntt_slow"]) for k in ks})
    L.append(f"{name}: co-run slowdowns, geomean (SPU lane / NTT lane): " + " | ".join(f"{lab} x{gm(v[k][1] for k in ks):.4f} / x{gm(v[k][3] for k in ks):.3f}" for lab, v in zip(("basic", "+ layout", "full"), V)))
    for lab, al in NET:
        nic = {k: rounds(k) * al(k) for k in ks}; cos = lambda v: gm(max(v[k][0] * v[k][1], v[k][2] * v[k][3], nic[k]) for k in ks)
        vals = [gm(max(G[k] + NT[(k[2], k[0] ** 2)], nic[k]) for k in ks), gm(V[0][k][0] + V[0][k][2] + nic[k] for k in ks), cos(V[0]), cos(V[1]), cos(V[2])]
        inc = [None] + [vals[i - 1] / vals[i] for i in range(1, 5)]; TAB[(org, lab)] = (vals, inc)
        L.append(f"{name} {lab} ({len(ks)} cells): " + " | ".join(f"{r.replace('$', '').replace(chr(92) + 'sys', 'PCG^2')} {v:.1f} ms {vals[0] / v:.2f}x" + (f" inc {i:.3f}" if i else "") for r, v, i in zip(ROWS, vals, inc)))
    L.append("")

lab = NET[0][0]; T = ["\\begin{table*}[t]", "\\centering",
     "\\caption{Component ablation at $\\alpha=500\\,\\mu$s. We report the numbers as the geometric mean over the benchmark suite.}", "\\label{tab:component_ablation}",
     "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}l rr rr rr rr rrrr@{}}", "\\toprule",
     " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n} ({m})}}" for n, m, *_ in GPUS) + " & \\multicolumn{4}{c}{incremental gain} \\\\",
     "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)) + "\\cmidrule(lr){10-13}",
     "configuration & " + " & ".join(["ms & vs.\\ base"] * 4) + " & " + " & ".join(n.replace("RTX ", "") for n, *_ in GPUS) + " \\\\", "\\midrule"]
for i, r in enumerate(ROWS):
    c1 = " & ".join(f"{TAB[(o, lab)][0][i]:.1f} & ${TAB[(o, lab)][0][0] / TAB[(o, lab)][0][i]:.2f}\\times$" for *_n, o, _w in GPUS)
    c2 = " & ".join("---" if i == 0 else f"${TAB[(o, lab)][1][i]:.3f}\\times$" for *_n, o, _w in GPUS)
    T.append(f"{r}\n    & {c1}\n    & {c2} \\\\")
T += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
txt = "\n".join(L); open(os.path.join(OUT, "ablation_components.txt"), "w").write(txt + "\n"); open(os.path.join(OUT, "ablation_components.tex"), "w").write("\n".join(T) + "\n")
print(txt); print("\n".join(T))
