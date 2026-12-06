#!/usr/bin/env python3
"""DPF side and NTT side, GPU baseline against PCG^2, with the PCG^2 bars split into IDEAL (the lane alone) and CONTENTION
(what the co-run adds), for the four GPUs in one figure (a row per GPU, 40 Gbps | 400 Mbps).  Linear axis, to scale: each
side is normalised to its GPU baseline (baseline DPF = 1, baseline NTT = 1); mean over logN.  Four bars per (c,t):
  GPU baseline DPF   measured GPU baseline (GPU_baseline/gpudpf) [+ waiting for the network]
  PCG^2 DPF          the SPU lane: ideal = the simulated lane alone; contention = lane x (co-run slowdown - 1), in a
                     lighter shade [+ waiting for the network]
  GPU baseline NTT   fastest measured SM-only NTT pipeline of the cell
  PCG^2 NTT          the olepb pipeline on the SMs: ideal = alone; contention = alone x (co-run slowdown - 1), lighter
The network rounds belong to the DPF protocol and are co-scheduled with the computation: "waiting for the network" is the
part of the network lane the computation does not hide (baseline: network - DPF - NTT; PCG^2: network - the longer lane).
Co-run slowdowns: the pipelined co-simulation with two copies of g (e2e_window.py --batches 3; win31_pipe, win31_pipe_pro6000).
On the bars: the runtime in ms (geomean over logN) and, for PCG^2, the contention in % of the ideal lane.
Usage: plot_dpf_ntt_contention_4gpu.py [OUT_DIR]   -> OUT_DIR/dpf_ntt_contention_4gpu.{png,pdf,txt}"""
import io, contextlib, json, math, os, sys, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
_a, sys.argv = sys.argv, [sys.argv[0], tempfile.mkdtemp()]   # the imported script draws its own figures on import: into a scratch directory
with contextlib.redirect_stdout(io.StringIO()):
    import plot_fig6_energy_4gpu as F                        # gpu_times (measured DPF and NTT), CFG, ALPHA, TIER, W
sys.argv = _a
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
GPUS = [("L40S", "l40s", "win31_pipe", "l40s"), ("RTX PRO 6000", "pro6000", "win31_pipe_pro6000", "pro6000"), ("A100", "a100", "win31_pipe", "a100"), ("B200", "b200", "win31_pipe", "b200")]
C = dict(bd="#C8322B", pd="#F2A5A0", pdc="#FBE3E0", bn="#D9A21B", pn="#F6E9AB", pnc="#FDF8E2", net="#c9cdd2")     # contention: a lighter shade of its PCG^2 bar
LEG = [("bd", "GPU baseline DPF"), ("bn", "GPU baseline NTT"), ("pd", "PCG$^2$ DPF, ideal"), ("pn", "PCG$^2$ NTT, ideal"), ("pdc", "PCG$^2$ DPF, contention"), ("pnc", "PCG$^2$ NTT, contention"),
       ("net", "Waiting for the network")]   # column by column: the DPF side on the first row, the NTT side on the second
gm = F.gm; mean = lambda v: sum(v) / len(v)

rows = []; L = []
for name, tag, wdir, org in GPUS:
    G, NT = F.gpu_times(tag); RR = [r for r in json.load(open(os.path.join(F.W, wdir, "e2e.json"))) if r["org"] == org and r["design"] == "olepb"]
    D = {}; L += [f"{name}: ms, geomean over logN (the DPF bars include the wait for the network); contention in % of the ideal lane, mean over logN",
                  "  tier     (c,t)   cells | DPF: baseline   PCG^2 ideal  + contention      total | NTT: baseline   PCG^2 ideal  + contention      total"]
    for tier, tname in F.TIER:
        D[tier] = []
        for (c, t) in F.CFG:
            v = []
            for r in RR:
                k = (r["c"], r["t"], r["logN"])
                if r["tier"] != tier or k[:2] != (c, t) or k not in G: continue
                net = r["nic_ms"]; bd, bn = G[k], NT[(k[2], c * c)]; si, ni = r["spu_ms"], r["ntt_ms"]; sc, nc = si * (r["spu_slow"] - 1), ni * max(0.0, r["ntt_slow"] - 1)
                wb, wp = max(0.0, net - bd - bn), max(0.0, net - max(si + sc, ni + nc)); B = bd + wb
                v.append(dict(B=B, P=si + sc + wp, bn=bn, pn=ni + nc, si=si, sc=sc, ni=ni, nc=nc, f_bd=bd / B, f_wb=wb / B, f_si=si / B, f_sc=sc / B, f_wp=wp / B, f_ni=ni / bn, f_nc=nc / bn,
                              cs=r["spu_slow"] - 1, cn=max(0.0, r["ntt_slow"] - 1)))
            m = {k_: mean([x[k_] for x in v]) for k_ in v[0] if k_.startswith(("f_", "c"))}
            m.update(n=len(v), **{k_: gm(x[k_] for x in v) for k_ in ("B", "P", "bn", "pn", "si", "ni")}, sc=mean([x["sc"] for x in v]), nc=mean([x["nc"] for x in v])); D[tier].append(m)
            L.append(f"  {tname:8s} ({c},{t}){'':{5 - len(str(t))}s} {m['n']}     | {m['B']:13.1f} {m['si']:13.2f}  +{100 * m['cs']:5.2f}% {m['P']:10.2f} | {m['bn']:13.3f} {m['ni']:13.3f}  +{100 * m['cn']:5.1f}% {m['pn']:10.3f}")
    rows.append((name, D)); L.append("")

nr = len(rows); row_h, top_in, bot_in, gap = 0.95, 0.40, 0.40, 0.06; H = top_in + bot_in + nr * row_h + (nr - 1) * gap; YMAX = 3.7
fig, axes = plt.subplots(nr, 2, figsize=(7.16, H), sharex="col", sharey=True, gridspec_kw=dict(wspace=0.03, hspace=gap / row_h, left=0.06, right=0.995, top=1 - top_in / H, bottom=bot_in / H))
n = len(F.CFG); span, nser = 0.86, 4; w = span / nser * 0.92
txt_kw = dict(rotation=90, ha="center", va="bottom", fontsize=5.0, color="0.15", zorder=8)
num = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"
pct = lambda p: f"+{p:.2f}%" if p < 1 else f"+{p:.1f}%" if p < 10 else f"+{p:.0f}%"
for ri, (name, D) in enumerate(rows):
    for ci, (tier, title) in enumerate(F.TIER):
        ax = axes[ri][ci]
        for i, m in enumerate(D[tier]):
            xs = [i + (si - (nser - 1) / 2) * (span / nser) for si in range(4)]
            stacks = [[("bd", m["f_bd"]), ("net", m["f_wb"])], [("pd", m["f_si"]), ("pdc", m["f_sc"]), ("net", m["f_wp"])], [("bn", 1.0)], [("pn", m["f_ni"]), ("pnc", m["f_nc"])]]
            labs = [num(m["B"]), f"{num(m['P'])}  {pct(100 * m['cs'])}", num(m["bn"]), f"{num(m['pn'])}  {pct(100 * m['cn'])}"]
            for x, st, lab in zip(xs, stacks, labs):
                b = 0.0
                for key, h in st:
                    if h > 0: ax.bar(x, h, w, bottom=b, color=C[key], edgecolor="black", linewidth=0.3, zorder=3); b += h
                ax.annotate(lab, (x, b), xytext=(0, 1.2), textcoords="offset points", **txt_kw)
        ax.set_ylim(0, YMAX); ax.set_yticks([0, 1, 2, 3]); ax.set_xticks(range(n)); ax.set_xlim(-0.58, n - 0.42)
        ax.set_xticklabels([f"{c},{t}\n" + (f"{a:.0f}µs" if a < 1000 else f"{a / 1000:.1f}ms") for (c, t), a in zip(F.CFG, F.ALPHA[tier])], fontsize=6.4)
        ax.text(0.012, 0.955, f"{name}, BW {title}", transform=ax.transAxes, fontsize=7.0, ha="left", va="top", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax.grid(axis="y", lw=0.4, color="0.9", zorder=0); ax.set_axisbelow(True); ax.tick_params(labelsize=6.4, pad=1.5, length=2)
        if ri == nr - 1: ax.set_xlabel(r"$(c,t)$  /  resulting $\alpha$", fontsize=7.6, labelpad=1)
fig.text(0.008, (bot_in + (H - top_in)) / 2 / H, "runtime, normalised to the side's GPU baseline;  on the bars: ms, and PCG$^2$'s contention", rotation=90, fontsize=7.2, ha="left", va="center")
hs = [matplotlib.patches.Patch(facecolor=C[k], edgecolor="black", linewidth=0.3, label=l) for k, l in LEG]
fig.legend(handles=hs, fontsize=6.2, ncol=4, loc="lower center", bbox_to_anchor=(0.53, 1 - top_in / H), frameon=False, columnspacing=1.2, handlelength=1.2, handletextpad=0.5, borderaxespad=0.15)
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"dpf_ntt_contention_4gpu.{ext}"), bbox_inches="tight", dpi=300, pad_inches=0.02)
txt = "\n".join(L); open(os.path.join(OUT, "dpf_ntt_contention_4gpu.txt"), "w").write(txt + "\n"); print(txt)
