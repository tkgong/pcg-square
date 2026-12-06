#!/usr/bin/env python3
"""Speedup, power and energy efficiency of PCG^2 over the GPU baseline on four platforms (L40S, RTX PRO 6000, A100, B200) at
40 Gbps and 400 Mbps: geomean and maximum over the cells measured on each GPU.  Per cell, plot_fig6_energy_4gpu.py's rules
(same runtimes, same energies, same assumptions):
  runtime   baseline T_b = max(T_dpf + T_ntt, T_net)        PCG^2 T_p = max(T_spu', T_ntt', T_net)
  energy    baseline E_b = P_dpf T_dpf + P_ntt T_ntt + P_idle max(0, T_net - T_dpf - T_ntt)
            PCG^2    E_p = P_ntt T_ntt' + P_idle (T_p - T_ntt') + P_pim T_spu'
  speedup = T_b / T_p;   average power = E / T (W);   power reduction = (E_b / T_b) / (E_p / T_p);   energy efficiency = E_b / E_p
  (energy efficiency = speedup x power reduction, cell by cell, hence also for the geomeans)
Usage: energy_table_4gpu.py [OUT_DIR]   -> OUT_DIR/energy_table_4gpu.{txt,tex}"""
import io, contextlib, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    from plot_fig6_energy_4gpu import gpu_times, power, p_ntt, GPUS, SPU_MW, TIER, W, gm
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")

RES = {}; L = [__doc__.split("Usage")[0].strip(), "",
               "platform      tier     cells | speedup geo / max | average power W (geomean) baseline -> PCG^2 | power reduction geo / max | energy efficiency geo / max (cell of the max)"]
for name, tag, wdir, org, nspu, pdir in GPUS:
    G, NT = gpu_times(tag); P = power(pdir); ppim = nspu * SPU_MW / 1e3; dkey = "gpudpf" if any(k.startswith("gpudpf_") for k in P) else "dpf"; pi = P["idle_context"]
    for tier, tname in TIER:
        v = []
        for r in json.load(open(os.path.join(W, wdir, "e2e.json"))):
            k = (r["c"], r["t"], r["logN"])
            if r["org"] != org or r["design"] != "olepb" or r["tier"] != tier or k not in G: continue
            c, t, lg = k; td, tn, net = G[k], NT[(lg, c * c)], r["nic_ms"]; ts_, tq = r["spu_ms"] * r["spu_slow"], r["ntt_ms"] * r["ntt_slow"]
            tb, tp = max(td + tn, net), max(ts_, tq, net); pn = p_ntt(P, lg, c * c); pd = P[f"{dkey}_c{c}t{t}"]
            eb = (pd * td + pn * tn + pi * max(0.0, net - td - tn)) / 1e3; ep = (pn * tq + pi * (tp - tq) + ppim * ts_) / 1e3
            v.append(dict(k=k, sp=tb / tp, pb=eb / tb * 1e3, pp=ep / tp * 1e3, pr=(eb / tb) / (ep / tp), er=eb / ep))
        g = lambda key: gm(x[key] for x in v); mx = lambda key: max(x[key] for x in v); kmax = max(v, key=lambda x: x["er"])["k"]
        RES[(tag, tier)] = dict(sp=(g("sp"), mx("sp")), pr=(g("pr"), mx("pr")), er=(g("er"), mx("er")), pb=g("pb"), pp=g("pp"))
        assert abs(g("sp") * g("pr") / g("er") - 1) < 1e-9
        L.append(f"{name:13s} {tname:8s} {len(v):3d}   | {g('sp'):5.2f}x / {mx('sp'):5.2f}x | {g('pb'):6.1f} -> {g('pp'):6.1f} | {g('pr'):5.2f}x / {mx('pr'):5.2f}x | {g('er'):5.2f}x / {mx('er'):5.2f}x {kmax}"
                 + ("   [DPF power: the archived half-tree bench's phase]" if dkey == "dpf" else ""))

x = lambda v: f"${v:.2f}\\times$"
T = ["\\begin{table}[htbp]", "\\centering",
     "\\caption{Speedup, average-power reduction, and energy-efficiency improvement of \\sys over the GPU-only baseline. Results report the geometric mean and maximum across the evaluated benchmark suite.}",
     "\\label{tab:energy_efficiency}", "\\normalsize", "\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
     "& & \\multicolumn{2}{c}{\\textbf{40 Gbps}}", "& \\multicolumn{2}{c}{\\textbf{400 Mbps}} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
     "\\textbf{Platform} & \\textbf{Metric}", "& \\textbf{Geomean}", "& \\textbf{Max.}", "& \\textbf{Geomean}", "& \\textbf{Max.} \\\\", "\\midrule"]
for i, (name, tag, *_r) in enumerate(GPUS):
    for j, (key, lab) in enumerate((("sp", "Speedup"), ("pr", "Power"), ("er", "Energy eff."))):
        T.append((f"\\multirow{{3}}{{*}}{{{name.replace('RTX ', '')}}}" if j == 0 else "") + f" & {lab} & " + " & ".join(x(RES[(tag, tier)][key][m]) for tier, _ in TIER for m in (0, 1)) + " \\\\")
    T.append("\\midrule" if i < len(GPUS) - 1 else "\\bottomrule")
T += ["\\end{tabular}", "\\end{table}"]
txt = "\n".join(L); open(os.path.join(OUT, "energy_table_4gpu.txt"), "w").write(txt + "\n"); open(os.path.join(OUT, "energy_table_4gpu.tex"), "w").write("\n".join(T) + "\n")
print(txt); print(); print("\n".join(T))
