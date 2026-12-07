#!/usr/bin/env python3
"""Sensitivity of the end-to-end speedup to the SPU compute capability on four platforms (L40S, RTX PRO 6000, A100, B200),
CURRENT configuration (one SPU per bank at 1 GHz, no DRU, olepb pipeline on the SMs).  compute_ratio_sweep.py's method: only the
SPU's functional-unit cycles (ChaCha8 expansion, fused conversion, accumulation) are scaled, capability x0.5 / x0.75 / x1 =
arithmetic latency x2 / x1.33 / x1; DRAM timing, the GPU request streams and the network are unchanged; the SPU window and the
contention are re-co-simulated at every point (e2e_window.py --alu-mult; cap_x0.5, cap_x0.75; x1 = win32_stall, win32_stall_pro6000).
Per cell: baseline = max(T_dpf + T_ntt, T_net) (measured GPU), PCG^2 = max(T_spu s, T_ntt s', T_net); speedup = their ratio,
geomean over the cells measured on that GPU.  Aggregate SPU throughput = leaves of the cell (2 c^2 t N) / SPU lane, geomean.
ChaCha compute capability (absolute, no memory traffic), G ChaCha8 blocks/s:
  GPU        the THEORETICAL compute roof of that GPU (GPU_baseline/roofline_theory.txt): SMs x INT32 cores per SM x SM clock / 256 operations
             per ChaCha8 block.  (Measured register-only ChaCha8 kernel, for reference: L40S 79.20, PRO 6000 89.83, A100 34.78, B200 69.13.)
  SPU array  the simulated datapath: 8 lanes = 8 ChaCha8 blocks per 155-cycle expand op (gen_dpf_tree_trace.py: 144 ticks per block + feed-forward
             and load/store) at 1 GHz, x the capability ratio, x the SPUs of the platform (16 per channel = one per bank) [datapath MODEL, not measured]
  SPU / GPU  their ratio
Usage: spu_capability_4gpu.py [OUT_DIR]   -> OUT_DIR/spu_capability_4gpu.{txt,tex}"""
import io, contextlib, json, os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, W, gm      # the cells measured on each GPU
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
GPUS = [("L40S", "l40s", "win32_stall"), ("RTX PRO 6000", "pro6000", "win32_stall_pro6000"), ("A100", "a100", "win32_stall"), ("B200", "b200", "win32_stall")]
CAPS = [("0.5", "cap_x0.5"), ("0.75", "cap_x0.75"), ("1.0", None)]
NSPU = {"l40s": 16 * 24, "pro6000": 16 * 64, "a100": 16 * 80, "b200": 16 * 256}; SPU_HZ, LANES, CL = 1e9, 8, 155
GB = os.path.join(HERE, "..", "..", "..", "GPU_baseline")
TH = {"l40s": "L40S", "pro6000": "RTX PRO 6000", "a100": "A100", "b200": "B200"}
roof = lambda org: float(re.search(rf"^{TH[org]}:.*compute roof [^=]*= ([\d.]+) G blocks/s", open(os.path.join(GB, "roofline_theory.txt")).read(), re.M).group(1))

L = [__doc__.split("Usage")[0].strip(), "", "platform      capability cells | SPU window CK | SPU lane ms  SPU slow  NTT slow | agg. SPU G leaves/s | ChaCha8 G blocks/s: SPU array   GPU roof   SPU / GPU | speedup 40 Gbps | speedup 400 Mbps | SPU-bound cells (40 Gbps)"]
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
        sblk = NSPU[org] * LANES * SPU_HZ / CL * float(cap) / 1e9; gblk = roof(org); rel = sblk / gblk
        TAB[(org, cap)] = (thr, sp["fast"], sp["slow"], rel)
        L.append(f"{name:13s} x{cap:<5s} {len(F):5d}   | {F[0]['spu_alone_ck']:13,.0f} | {gm(r['spu_ms'] for r in F):11.1f} {gm(r['spu_slow'] for r in F):9.4f} {gm(r['ntt_slow'] for r in F):9.3f} | {thr:19.1f} | {sblk:29.2f} {gblk:10.2f} {rel:10.3f}x | {sp['fast']:14.2f}x | {sp['slow']:15.2f}x | {nb}/{len(F)}")

B = lambda x: x
T = ["\\begin{table}[htbp]", "\\centering",
     "\\caption{" + B("Sensitivity to the SPU compute capability. SPU/GPU compute is the ChaCha8 compute capability (blocks/s) of the SPU array over that of the GPU. End-to-end speedups are reported as geometric means over baseline.") + "}",
     "\\label{tab:spu_compute_sensitivity}", "\\small", "\\setlength{\\tabcolsep}{2pt}", "\\renewcommand{\\arraystretch}{1.05}",
     "\\begin{tabularx}{\\columnwidth}{@{}l" + ">{\\centering\\arraybackslash}X" * 5 + "@{}}", "\\toprule",
     B("\\textbf{Platform}") + " &", B("\\textbf{PIM Compute ratio}") + " &", B("\\textbf{Agg. SPU Thruput. (G leaves/s)}") + " &", B("\\textbf{SPU/GPU ChaCha compute}") + " &",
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
