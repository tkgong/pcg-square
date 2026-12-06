#!/usr/bin/env python3
"""One figure per GPU (L40S, RTX PRO 6000, A100, B200) in the submitted end-to-end figure's format and colours: runtime of
the GPU baseline and of PCG^2 on the left axis and, instead of the speedup lines, their ENERGY on the right axis; four bars
per (c,t): baseline runtime, PCG^2 runtime, baseline energy, PCG^2 energy.  Geomean over logN 20 .. 24 (the cells the GPU's
memory holds; their number per (c,t) is in the table).  Current configuration: one SPU per bank at 1 GHz, no DRU, binary tree, A = 1.

Runtime (aim_ext.py's rule):  baseline = max(T_dpf + T_ntt, T_net),  PCG^2 = max(T_spu', T_ntt', T_net)
  T_dpf   measured GPU baseline (GPU_baseline/gpudpf), T_ntt = fastest measured SM-only NTT pipeline of the cell
  T_spu'  simulated SPU lane x its co-run slowdown, T_ntt' = the olepb pipeline on the SMs x its co-run slowdown
          (pipelined co-simulation with two copies of g: win31_pipe, win31_pipe_pro6000)
Energy (power_energy.py's rule: a unit is charged its measured active power while it works, the GPU its context-idle power otherwise):
  baseline  E = P_dpf(c,t) T_dpf + P_ntt(logN, c^2) T_ntt + P_idle max(0, T_net - T_dpf - T_ntt)
  PCG^2     E = P_ntt T_ntt' + P_idle (T_pcg - T_ntt') + P_pim T_spu'
  P_dpf   board power of the GPU baseline's DPF phase (run_power.sh gpudpf_c*t*, logN 22); a GPU whose power run predates
          that phase: the archived half-tree bench's DPF phase (dpf_c*t*)                                    [ASSUMPTION, B200]
  P_ntt   board power of the GPU-NTT merge multiply at (logN, batch = c^2): the power bench has no olepb phase, the merge
          kernel's power stands for every NTT pipeline, on both sides                                         [ASSUMPTION]
  P_pim   SPUs x 34.391 mW x 1 GHz / 2.25 GHz: the synthesised SPU power at 2.25 GHz scaled with the clock; SPU idle
          power and the DRAM's own access energy are not charged (as in power_energy.py)                      [ASSUMPTION]
  phase power = NVML energy counter / phase time where recorded, else the nvidia-smi mean over [start + 1 s, end - 0.5 s].
A GPU without power samples (A100: the power trace was not pushed) is drawn without its energy bars.
Usage: plot_fig6_energy_4gpu.py [OUT_DIR]   -> OUT_DIR/fig6_energy_4gpu.{png,pdf} (the four GPUs in one figure, a row per GPU),
       OUT_DIR/fig6_energy_<tag>.{png,pdf} (each GPU alone), OUT_DIR/fig6_energy_4gpu.txt"""
import csv, glob, io, contextlib, json, math, os, re, sys
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from plot_bw_bars import CFG, ALPHA, TIER
GB = os.path.join(HERE, "..", "..", "..", "GPU_baseline"); W = os.path.join(HERE, "..", "..", "results", "contention", "final_window", "cheddar")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
gm = lambda v: (lambda v: math.exp(sum(map(math.log, v)) / len(v)))(list(v))
# name, results tag, co-simulated window (directory, org), SPUs, power directory
GPUS = [("L40S", "l40s", "win31_pipe", "l40s", 384, "results_l40s/power_gpudpf"), ("RTX PRO 6000", "pro6000", "win31_pipe_pro6000", "pro6000", 1024, "results_pro6000/power"),
        ("A100", "a100", "win31_pipe", "a100", 1280, "results_a100/power"), ("B200", "b200", "win31_pipe", "b200", 4096, "results_b200/power")]
SPU_MW = 34.391 * 1.0 / 2.25
PER_MUL = ("merge", "cheddar", "f4c_full"); PER_OUT = ("ole", "ole_t", "olep", "olepb", "tpf", "tptf", "tpcf", "mpf", "strmf")   # aim_ext.py's
HEIGHT = 1.40                                                              # inches; the submitted figure is 2.35
COL = ["#C8322B", "#F2A5A0", "#D9A21B", "#F6E9AB"]                         # the submitted figure's four colours
LAB = ["GPU baseline runtime", "PCG$^2$ runtime", "GPU baseline energy", "PCG$^2$ energy"]


def gpu_times(tag):
    """-> ({(c,t,logN): DPF ms}, {(logN, batch): fastest SM-only NTT ms per output}); csvs, or the job's reports where the csvs are missing"""
    R = os.path.join(GB, f"results_{tag}"); G, NT = {}, {}
    p = os.path.join(R, f"gpudpf_baseline_{tag}.csv")
    if os.path.exists(p):
        G = {(int(r["c"]), int(r["t"]), int(r["logN"])): float(r["total_ms"]) for r in csv.DictReader(open(p)) if r["status"] == "OK"}
    else:
        for l in open(os.path.join(R, f"gpudpf_vs_halftree_{tag}.txt")):
            m = re.match(r"\s+\((\d+), (\d+), (\d+)\)\s+\|\s+[\d.]+\s+[\d.]+\s+([\d.]+) \|", l)
            if m: G[tuple(map(int, m.groups()[:3]))] = float(m.group(4))
    cs = sorted(glob.glob(os.path.join(R, f"cheddar_bigN_{tag}*.csv")))
    for p in cs:
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            d = r.get("design")
            if d not in PER_MUL + PER_OUT or r.get("mismatches") != "0": continue
            k = (int(r["logN"]), int(r["batch"])); NT[k] = min(NT.get(k, 1e30), float(r["ms_per_poly"]) * k[1] * (2 if d in PER_MUL else 1))
    if not cs:   # the report's best per design (gpu_measured.py's reading)
        sec = 0
        for l in open(os.path.join(R, f"cheddar_bigN_{tag}.txt")):
            if l.startswith("PCG output"): sec = 1
            f = [x.strip() for x in l.split("|")]; h = f[0].split(); num = lambda s: float(s.split()[0])
            if sec == 0 and len(h) == 2 and h[0].isdigit() and len(f) >= 5: k = (int(h[0]), int(h[1])); NT[k] = min(NT.get(k, 1e30), 2 * k[1] * min(num(f[1]), num(f[2]), num(f[4])))
            if sec == 1 and len(h) == 3 and h[0].isdigit(): k = (int(h[0]), int(h[1])); NT[k] = min(NT.get(k, 1e30), k[1] * min(num(f[i]) for i in (2, 3, 4, 5)))
    return G, NT


def power(pdir):
    """-> {phase: W} or {} when the directory has no power samples"""
    P = {}; ph = os.path.join(GB, pdir, "phases.csv"); tr = os.path.join(GB, pdir, "power_trace.csv"); trace = []
    if not os.path.exists(ph): return P
    ts = lambda s: datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
    if os.path.exists(tr):
        for r in csv.reader(open(tr)):
            try: trace.append((ts(r[0]), float(r[1].replace(" W", ""))))
            except Exception: pass
    pp = os.path.join(GB, pdir, "phase_power.csv")   # phase,watts: the same mean computed beside the trace (the trace itself not in the repository)
    if not trace and os.path.exists(pp): return {r["phase"]: float(r["watts"]) for r in csv.DictReader(open(pp)) if r["watts"] not in ("", "nan", "NA")}
    for r in csv.DictReader(open(ph)):
        s, e = float(r["start"]), float(r["end"]); en = r.get("energy_mJ", "NA")
        if en not in ("NA", "", None): P[r["phase"]] = float(en) / 1e3 / (e - s)
        else:
            v = [p for t, p in trace if s + 1.0 <= t <= e - 0.5]
            if v: P[r["phase"]] = sum(v) / len(v)
    return P


def p_ntt(P, lg, b):
    lo, hi = max(x for x in (20, 22, 24) if x <= lg), min(x for x in (20, 22, 24) if x >= lg)
    a, c = P[f"ntt_merge_lg{lo}_b{b}"], P[f"ntt_merge_lg{hi}_b{b}"]
    return a if lo == hi else a + (c - a) * (lg - lo) / (hi - lo)


YTOP = 200000       # ms; headroom above the tallest bars for their labels
def annot(ax, x, vals):
    """the value on top of each bar: runtime in ms, energy in J (vertical, so that two neighbouring bars' labels do not touch)"""
    for xi, v in zip(x, vals):
        ax.annotate(f"{v:.0f}" if v >= 10 else f"{v:.1f}", (xi, v), xytext=(0, 1.2), textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize=5.0, color="0.15", zorder=8)


def figure(name, D, ncell, has_e, path):
    # compact: the least height that keeps 6.4 pt labels apart (panel titles inside the axes, tick labels at the decades only)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, HEIGHT), sharey=True, gridspec_kw=dict(wspace=0.06, left=0.075, right=0.925, top=0.86, bottom=0.34))
    n = len(CFG); span, nser = 0.86, 4; w = span / nser * 0.92
    ev = [D[t][i][k] for t in D for i in range(n) for k in (2, 3)] if has_e else [1.0]
    elo = 10 ** math.floor(math.log10(min(ev) / 1.5)); ehi = elo * YTOP / 15             # as many decades as the runtime axis
    for ax, (tier, title) in zip(axes, TIER):
        rax = ax.twinx(); rax.set_yscale("log"); rax.set_ylim(elo, ehi)
        for si in range(4):
            x = np.arange(n) + (si - (nser - 1) / 2) * (span / nser); a_ = ax if si < 2 else rax
            if si >= 2 and not has_e: continue
            a_.bar(x, [D[tier][i][si] for i in range(n)], w, color=COL[si], edgecolor="black", linewidth=0.35, zorder=3, label=LAB[si] if ax is axes[0] else None)
            annot(a_, x, [D[tier][i][si] for i in range(n)])
        if not has_e: ax.text(0.985, 0.95, "energy: no power samples", transform=ax.transAxes, fontsize=6.0, ha="right", va="top", color="0.35")
        tk = [t_ for e_ in range(-2, 6) for t_ in (10 ** e_, 2 * 10 ** e_, 5 * 10 ** e_) if elo <= t_ <= ehi]
        rax.set_yticks(tk); rax.set_yticklabels([(f"{t_:g}" if abs(math.log10(t_) - round(math.log10(t_))) < 1e-9 else "") for t_ in tk] if ax is axes[1] else []); rax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        rax.tick_params(labelsize=6.4, pad=1.5)
        if ax is axes[1]: rax.set_ylabel("energy (J, log)", fontsize=7.6, labelpad=2)
        ax.set_yscale("log"); ax.set_ylim(15, YTOP)
        ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000]); ax.set_yticklabels(["0.02", "", "0.1", "", "", "1", "", "", "10", "", "", "100", ""])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks(range(n))
        ax.set_xticklabels([f"{c},{t}\n" + (f"{a:.0f}µs" if a < 1000 else f"{a / 1000:.1f}ms") for (c, t), a in zip(CFG, ALPHA[tier])], fontsize=6.4)
        ax.set_xlabel(r"$(c,t)$  /  resulting $\alpha$", fontsize=7.6, labelpad=1); ax.text(0.012, 0.95, f"{name}, Comm. BW {title}", transform=ax.transAxes, fontsize=7.0, ha="left", va="top", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax.grid(axis="y", lw=0.4, color="0.9", zorder=0); ax.set_axisbelow(True); ax.tick_params(labelsize=6.4, pad=1.5); ax.set_xlim(-0.58, n - 0.42)
    axes[0].set_ylabel("runtime (ms, log)", fontsize=7.6, labelpad=2)
    axes[0].text(0.0, 1.02, r"$\times10^3$", transform=axes[0].transAxes, fontsize=6.4, ha="left", va="bottom")
    hs = [matplotlib.patches.Patch(facecolor=COL[i], edgecolor="black", linewidth=0.35, label=LAB[i]) for i in range(4 if has_e else 2)]
    fig.legend(handles=hs, fontsize=6.4, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.86), frameon=False, borderaxespad=0.15, columnspacing=1.4, handlelength=1.2, handletextpad=0.5)
    for ext in ("png", "pdf"): fig.savefig(f"{path}.{ext}", bbox_inches="tight", dpi=300, pad_inches=0.02)
    plt.close(fig)


def figure_all(rows, path, row_h=0.62):
    """every GPU in ONE figure: a row per GPU (40 Gbps | 400 Mbps), one legend, one set of x labels, one energy scale"""
    nr = len(rows); top_in, bot_in, gap = 0.20, 0.40, 0.045; H = top_in + bot_in + nr * row_h + (nr - 1) * gap
    fig, axes = plt.subplots(nr, 2, figsize=(7.16, H), sharex="col", sharey=True,
                             gridspec_kw=dict(wspace=0.06, hspace=gap / row_h, left=0.075, right=0.925, top=1 - top_in / H, bottom=bot_in / H))
    n = len(CFG); span, nser = 0.86, 4; w = span / nser * 0.92
    ev = [D[t][i][k] for _, D, he in rows if he for t in D for i in range(n) for k in (2, 3)]
    elo = 10 ** math.floor(math.log10(min(ev) / 1.5)); ehi = elo * YTOP / 15                     # as many decades as the runtime axis
    tk = [t_ for e_ in range(-2, 6) for t_ in (10 ** e_, 2 * 10 ** e_, 5 * 10 ** e_) if elo <= t_ <= ehi]
    for ri, (name, D, has_e) in enumerate(rows):
        for ci, (tier, title) in enumerate(TIER):
            ax = axes[ri][ci]; rax = ax.twinx(); rax.set_yscale("log"); rax.set_ylim(elo, ehi)
            for si in range(4 if has_e else 2):
                x = np.arange(n) + (si - (nser - 1) / 2) * (span / nser)
                (ax if si < 2 else rax).bar(x, [D[tier][i][si] for i in range(n)], w, color=COL[si], edgecolor="black", linewidth=0.35, zorder=3)
                annot(ax if si < 2 else rax, x, [D[tier][i][si] for i in range(n)])
            if not has_e: ax.text(0.985, 0.93, "energy: no power samples", transform=ax.transAxes, fontsize=6.0, ha="right", va="top", color="0.35")
            rax.set_yticks(tk); rax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); rax.tick_params(labelsize=6.4, pad=1.5, length=2)
            rax.set_yticklabels([(f"{t_:g}" if abs(math.log10(t_) - round(math.log10(t_))) < 1e-9 and t_ < ehi / 3 else "") for t_ in tk] if ci == 1 else [])
            ax.set_yscale("log"); ax.set_ylim(15, YTOP)
            ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000]); ax.set_yticklabels(["", "", "0.1", "", "", "1", "", "", "10", "", "", "100", ""])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks(range(n))
            ax.set_xticklabels([f"{c},{t}\n" + (f"{a:.0f}µs" if a < 1000 else f"{a / 1000:.1f}ms") for (c, t), a in zip(CFG, ALPHA[tier])], fontsize=6.4)
            ax.text(0.012, 0.93, f"{name}, BW {title}", transform=ax.transAxes, fontsize=7.0, ha="left", va="top", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            ax.grid(axis="y", lw=0.4, color="0.9", zorder=0); ax.set_axisbelow(True); ax.tick_params(labelsize=6.4, pad=1.5, length=2); ax.set_xlim(-0.58, n - 0.42)
            if ri == nr - 1: ax.set_xlabel(r"$(c,t)$  /  resulting $\alpha$", fontsize=7.6, labelpad=1)
    mid = (bot_in + (H - top_in)) / 2 / H
    fig.text(0.028, mid, r"runtime ($\times10^3$ ms, log; on the bars: ms)", rotation=90, fontsize=7.6, ha="left", va="center")
    fig.text(0.988, mid, "energy (J, log; on the bars: J)", rotation=90, fontsize=7.6, ha="right", va="center")
    hs = [matplotlib.patches.Patch(facecolor=COL[i], edgecolor="black", linewidth=0.35, label=LAB[i]) for i in range(4)]
    fig.legend(handles=hs, fontsize=6.4, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1 - top_in / H), frameon=False, columnspacing=1.4, handlelength=1.2, handletextpad=0.5, borderaxespad=0.15)
    for ext in ("png", "pdf"): fig.savefig(f"{path}.{ext}", bbox_inches="tight", dpi=300, pad_inches=0.02)
    plt.close(fig)


with contextlib.redirect_stdout(io.StringIO()):
    sys.path.insert(0, os.path.join(HERE, "e2e")); from lanes import alpha_bw; from fig8 import BETA
L = []; ROWS = []
for name, tag, wdir, org, nspu, pdir in GPUS:
    G, NT = gpu_times(tag); P = power(pdir); ppim = nspu * SPU_MW / 1e3
    dkey = "gpudpf" if any(k.startswith("gpudpf_") for k in P) else "dpf"; has_e = "idle_context" in P and any(k.startswith(dkey + "_c") for k in P)
    R = [r for r in json.load(open(os.path.join(W, wdir, "e2e.json"))) if r["org"] == org and r["design"] == "olepb"]
    L += [f"{name}: {nspu} SPUs, PIM power {ppim:.2f} W; " + (f"GPU board power: idle with a context {P['idle_context']:.1f} W, DPF ({dkey}_c*t*) " + ", ".join(f"({c},{t}) {P[f'{dkey}_c{c}t{t}']:.0f}" for c, t in CFG)
          + f" W, NTT (merge, logN 22) " + ", ".join(f"b{b} {P[f'ntt_merge_lg22_b{b}']:.0f}" for b in (4, 16, 64)) + " W" + ("  [DPF power: the archived half-tree bench's phase]" if dkey == "dpf" else "") if has_e else "no power samples: energy not computed"),
          "  tier     (c,t)   cells | baseline ms   PCG^2 ms  speedup | baseline J   PCG^2 J  energy ratio"]
    D = {}; ncell = []
    for tier, tname in TIER:
        D[tier] = []
        for (c, t) in CFG:
            v = []
            for r in R:
                k = (r["c"], r["t"], r["logN"])
                if r["tier"] != tier or k[:2] != (c, t) or k not in G: continue
                td, tn, net = G[k], NT[(k[2], c * c)], r["nic_ms"]; ts_, tq = r["spu_ms"] * r["spu_slow"], r["ntt_ms"] * r["ntt_slow"]
                tb, tp = max(td + tn, net), max(ts_, tq, net); eb = ep = float("nan")
                if has_e:
                    pn = p_ntt(P, k[2], c * c); pd = P[f"{dkey}_c{c}t{t}"]; pi = P["idle_context"]
                    eb = (pd * td + pn * tn + pi * max(0.0, net - td - tn)) / 1e3; ep = (pn * tq + pi * (tp - tq) + ppim * ts_) / 1e3
                v.append((tb, tp, eb, ep))
            row = tuple(gm(x[i] for x in v) for i in range(4)) if has_e else (gm(x[0] for x in v), gm(x[1] for x in v), float("nan"), float("nan")); D[tier].append(row)
            if tier == "fast": ncell.append(len(v))
            L.append(f"  {tname:8s} ({c},{t}){'':{5 - len(str(t))}s} {len(v)} | {row[0]:11.1f} {row[1]:10.1f} {gm(x[0] / x[1] for x in v):7.2f}x | " + (f"{row[2]:10.1f} {row[3]:9.2f} {gm(x[2] / x[3] for x in v):8.2f}x" if has_e else "      -         -        -"))
    figure(name, D, ncell, has_e, os.path.join(OUT, f"fig6_energy_{tag}")); L.append(""); ROWS.append((name, D, has_e))
figure_all(ROWS, os.path.join(OUT, "fig6_energy_4gpu"))
txt = "\n".join(L); open(os.path.join(OUT, "fig6_energy_4gpu.txt"), "w").write(txt + "\n"); print(txt)
