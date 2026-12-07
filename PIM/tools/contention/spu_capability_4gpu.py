#!/usr/bin/env python3
"""Sensitivity of the end-to-end speedup to the SPU compute capability on four platforms (L40S, RTX PRO 6000, A100, B200),
CURRENT configuration (one SPU per bank at 1 GHz, no DRU, olepb pipeline on the SMs).  compute_ratio_sweep.py's method: only the
SPU's functional-unit cycles (ChaCha8 expansion, fused conversion, accumulation) are scaled, capability x0.5 / x0.75 / x1 =
arithmetic latency x2 / x1.33 / x1; DRAM timing, the GPU request streams and the network are unchanged; the SPU window and the
contention are re-co-simulated at every point (e2e_window.py --alu-mult; cap_x0.5, cap_x0.75; x1 = win32_stall, win32_stall_pro6000).
Per cell: baseline = max(T_dpf + T_ntt, T_net) (measured GPU), PCG^2 = max(T_spu s, T_ntt s', T_net); speedup = their ratio,
geomean over the cells measured on that GPU.  Aggregate SPU throughput = leaves of the cell (2 c^2 t N) / SPU lane, geomean.
GPU ChaCha throughput = the same leaves / the measured GPU DPF time of the cell (T_dpf, the GPU's ChaCha8 tree expansion), geomean;
SPU vs. GPU = geomean of T_dpf / SPU lane over the same cells (= the ratio of the two geomean throughputs).
Usage: spu_capability_4gpu.py [OUT_DIR]   -> OUT_DIR/spu_capability_4gpu.{txt,tex}"""
import io, contextlib, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm      # the cells measured on each GPU
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
GPUS = [("L40S", "l40s", "win32_stall"), ("RTX PRO 6000", "pro6000", "win32_stall_pro6000"), ("A100", "a100", "win32_stall"), ("B200", "b200", "win32_stall")]
CAPS = [("0.5", "cap_x0.5"), ("0.75", "cap_x0.75"), ("1.0", None)]

L = [__doc__.split("Usage")[0].strip(), "", "platform      capability cells | SPU window CK | SPU lane ms  SPU slow  NTT slow | agg. SPU G leaves/s | GPU ChaCha G leaves/s | SPU / GPU | speedup 40 Gbps | speedup 400 Mbps | SPU-bound cells (40 Gbps)"]
TAB = {}
for name, org, wfull in GPUS:
    G, NT = gpu_times(org)
    for cap, wd in CAPS:
        p = os.path.join(W, wd or wfull, "e2e.json")
        if not os.path.exists(p): L.append(f"{name:13s} x{cap:<5s}  (co-simulation not finished)"); continue
        R = [r for r in json.load(open(p)) if r["org"] == org and r["design"] == "olepb" and (r["c"], r["t"], r["logN"]) in G]
        sp = {}
        for tier in ("fast", "slow"):
            sp[tier] = gm(max(G[(r["c"], r["t"], r["logN"])] + NT[(r["logN"], r["c"] ** 2)], r["nic_ms"]) / max(r["spu_ms"] * r["spu_slow"], r["ntt_ms"] * r["ntt_slow"], r["nic_ms"]) for r in R if r["tier"] == tier)
        F = [r for r in R if r["tier"] == "fast"]
        thr = gm(2 * r["c"] ** 2 * r["t"] * (1 << r["logN"]) / (r["spu_ms"] * 1e-3) / 1e9 for r in F)
        nb = sum(1 for r in F if r["spu_ms"] * r["spu_slow"] >= max(r["ntt_ms"] * r["ntt_slow"], r["nic_ms"]))
        key = lambda r: (r["c"], r["t"], r["logN"])
        gthr = gm(2 * r["c"] ** 2 * r["t"] * (1 << r["logN"]) / (G[key(r)] * 1e-3) / 1e9 for r in F); rel = gm(G[key(r)] / r["spu_ms"] for r in F)
        TAB[(org, cap)] = (thr, sp["fast"], sp["slow"], rel)
        L.append(f"{name:13s} x{cap:<5s} {len(F):5d}   | {F[0]['spu_alone_ck']:13,.0f} | {gm(r['spu_ms'] for r in F):11.1f} {gm(r['spu_slow'] for r in F):9.4f} {gm(r['ntt_slow'] for r in F):9.3f} | {thr:19.1f} | {gthr:21.1f} | {rel:8.2f}x | {sp['fast']:14.2f}x | {sp['slow']:15.2f}x | {nb}/{len(F)}")

B = lambda x: f"\\textcolor{{blue}}{{{x}}}"
T = ["\\begin{table}[htbp]", "\\centering",
     "\\caption{" + B("Sensitivity to the SPU compute capability. SPU/GPU is the aggregate SPU throughput over the GPU's ChaCha throughput. End-to-end speedups are reported as geometric means over baseline.") + "}",
     "\\label{tab:spu_compute_sensitivity}", "\\small", "\\setlength{\\tabcolsep}{2pt}", "\\renewcommand{\\arraystretch}{1.05}",
     "\\begin{tabularx}{\\columnwidth}{@{}l" + ">{\\centering\\arraybackslash}X" * 5 + "@{}}", "\\toprule",
     B("\\textbf{Platform}") + " &", B("\\textbf{PIM Compute ratio}") + " &", B("\\textbf{Agg. SPU Thruput. (G leaves/s)}") + " &", B("\\textbf{SPU/GPU ChaCha Thruput.}") + " &",
     B("\\textbf{Speedup at 40 Gbps}") + " &", B("\\textbf{Speedup at 400 Mbps}") + " \\\\", "\\midrule"]
for i, (name, org, _w) in enumerate(GPUS):
    T.append(f"\\multirow{{3}}{{*}}{{{B(name.replace('RTX ', ''))}}}")
    for cap, _d in CAPS:
        v = TAB.get((org, cap))
        T.append(" & ".join([""] + [B(x) for x in ([f"${cap}\\times$"] + ([f"${v[0]:.1f}$", f"${v[3]:.2f}\\times$", f"${v[1]:.2f}\\times$", f"${v[2]:.2f}\\times$"] if v else ["--"] * 4))]).strip() + " \\\\")
    T.append("\\midrule" if i < len(GPUS) - 1 else "\\bottomrule")
T += ["\\end{tabularx}", "\\end{table}"]
txt = "\n".join(L); open(os.path.join(OUT, "spu_capability_4gpu.txt"), "w").write(txt + "\n"); open(os.path.join(OUT, "spu_capability_4gpu.tex"), "w").write("\n".join(T) + "\n")
print(txt); print(); print("\n".join(T))
