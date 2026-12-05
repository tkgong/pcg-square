#!/usr/bin/env python3
"""Roofline of the GPU baseline's DPF stage on four GPUs with THEORETICAL roofs (the submitted paper's Figure 2 rule,
PIM/tools/plot_dpf_roofline_l40s_b200.py), and the measured points of the current baseline on top.
  memory roof  = nominal bandwidth of the card's memory interface (channels x rate per channel)
  compute roof = SMs x INT32 cores per SM (one operation per core per clock) x SM clock / 256 operations per ChaCha8 block
x = ChaCha8 blocks per byte of the stage (roofline_report.py's accounting: tree expansion 1/96, output layer 2 per
32 + 8/t B), y = G blocks/s, kernel-only; one block of t^2 DPFs at 2^28 leaves, tree depth 16 .. 24.
A GPU without a measurement (no results_TAG roofline files) is drawn as its roof alone.
Usage: plot_roofline_theory.py   -> ../roofline_theory.{png,pdf}, ../roofline_theory.txt"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import roofline_txt
# tag: name, memory GB/s (source), SMs, INT32 cores per SM, SM clock GHz (source of each figure)
TH = [("l40s", "L40S", 864.0, "24 GDDR6 channels x 36 GB/s", 142, 64, 2.520, "142 SMs and 2520 MHz read on the card; 64 INT32 cores per SM (Ada: half of the 128 FP32 cores)"),
      ("pro6000", "RTX PRO 6000", 1792.0, "512-bit GDDR7 at 28 Gbps", 188, 128, 2.617, "188 SMs, 2617 MHz boost clock (third-party databases, not read on a card); 128 INT32 cores per SM (NVIDIA's RTX Blackwell paper: INT32 unified with FP32)"),
      ("a100", "A100", 2048.0, "80 HBM2e pseudo-channels x 25.6 GB/s", 108, 64, 1.410, "108 SMs and 1410 MHz read on the card; 64 cores per SM (6912 CUDA cores / 108)"),
      ("b200", "B200", 8192.0, "256 HBM3e pseudo-channels x 32 GB/s", 148, 128, 1.965, "1965 MHz read on the card; 148 SMs (the paper's figure; not read on the card); 128 INT32 cores per SM (B200 SM description)")]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"l40s": "#2a78d6", "a100": "#eb6834", "b200": "#1baf7a", "pro6000": "#8a5cd0"}      # as in plot_roofline_all.py, one more
ST = [("Tree expansion", "^"), ("Output layer", "s"), ("Whole DPF", "o")]


def points(tag):
    D = os.path.join(HERE, "..", f"results_{tag}"); pp = os.path.join(D, f"gpudpf_roofline_{tag}.csv")
    if os.path.exists(pp):
        return [tuple(float(r[k]) for k in ("leaves", "nodes", "g_elems", "hash_ms", "level_ms", "sum_ms", "scatter_ms"))
                for r in csv.DictReader(open(pp)) if r["kind"] == "const_leaves" and r["status"] == "OK"]
    pt = os.path.join(D, f"gpudpf_roofline_{tag}.txt")
    return roofline_txt.read(pt)[4] if os.path.exists(pt) else []


def stage_xy(p):
    lv, nd, ge, h, c, s, sc = p; be, bc = nd * 96, lv * 32 + ge * 16
    return [(nd / be, nd / (h + c) / 1e6), (2 * lv / bc, 2 * lv / (s + sc) / 1e6), ((nd + 2 * lv) / (be + bc), (nd + 2 * lv) / (h + c + s + sc) / 1e6)]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(figsize=(7.6, 5.7), facecolor=SURF); ax.set_facecolor(SURF)
X0, X1 = 3e-3, 1.0; L = ["Theoretical roofs: memory = nominal bandwidth; compute = SMs x INT32 cores per SM x SM clock / 256 operations per ChaCha8 block", ""]; hg = []
for tag, name, bw, bws, sms, lanes, clk, src in TH:
    pk = sms * lanes * clk / 256; ridge = pk / bw; col = COL[tag]; P = points(tag)
    ax.plot([X0, ridge, X1], [bw * X0, pk, pk], color=col, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    ax.plot([ridge, ridge], [1.5, pk], color=col, lw=0.8, ls=(0, (1, 2.5)), zorder=2)                     # the ridge, down to the axis
    hg.append(Line2D([], [], color=col, lw=2.4, label=f"{name}: {bw:.0f} GB/s, {pk:.0f} G blocks/s" + ("" if P else "  (roof only: not measured)")))
    L += [f"{name}: memory roof {bw:.0f} GB/s ({bws}); compute roof {sms} x {lanes} x {clk} GHz / 256 = {pk:.1f} G blocks/s; ridge {ridge:.4f} blocks/B = {1 / ridge:.0f} B per block",
          f"    {src}"]
    if not P: L += ["    no measurement on this GPU", ""]; continue
    XY = [stage_xy(p) for p in P]; tt = [sum(p[3:]) for p in P]
    for si, (sn, mk) in enumerate(ST):
        xs = [q[si][0] for q in XY]; ys = [q[si][1] for q in XY]; bound = [min(pk, bw * x) for x in xs]
        ax.scatter(xs, ys, s=58, marker=mk, color=col, edgecolors=SURF, linewidths=1.5, zorder=5)
        side = "memory roof (left of the ridge)" if max(xs) < ridge else "compute roof (right of the ridge)" if min(xs) > ridge else "across the ridge"
        share = "" if si == 2 else f"; {100 * min((p[3] + p[4] if si == 0 else p[5] + p[6]) / t for p, t in zip(P, tt)):.0f} - {100 * max((p[3] + p[4] if si == 0 else p[5] + p[6]) / t for p, t in zip(P, tt)):.0f} % of the DPF's kernel time"
        L.append(f"    {sn:15s} x = {min(xs):.4f} - {max(xs):.4f}: under the {side}; measured {min(ys):.1f} - {max(ys):.1f} G blocks/s = {min(100 * y / b for y, b in zip(ys, bound)):.0f} - {max(100 * y / b for y, b in zip(ys, bound)):.0f} % of that roof{share}")
    L.append("")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(X0, X1); ax.set_ylim(1.5, 500)
ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_yticks([2, 5, 10, 20, 50, 100, 200, 500]); ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200", "500"])
ax.minorticks_off(); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("Operation intensity (ChaCha8 blocks per byte moved)"); ax.set_ylabel("Throughput (G ChaCha8 blocks/s)")
ax.set_title("Roofline of the GPU baseline's DPF stage, theoretical roofs", fontsize=10, color=INK, loc="left", pad=22)
ax.text(0, 1.035, "Roofs: nominal memory bandwidth; SMs × INT32 cores × clock / 256.  Points: measured, kernel-only, 2²⁸ leaves, tree depth 16–24",
        transform=ax.transAxes, fontsize=7.4, color=INK2, ha="left", va="bottom")
hs = [Line2D([], [], color="none", marker=mk, ms=6.5, mfc=INK2, mec=SURF, mew=1.2, label=sn) for sn, mk in ST]
l2 = ax.legend(handles=hs, loc="upper left", frameon=False, fontsize=8, handletextpad=0.3, borderaxespad=0.6)
fig.tight_layout(rect=(0, 0.1, 1, 1))
l1 = fig.legend(handles=hg, loc="lower center", ncol=2, frameon=False, fontsize=8, handletextpad=0.6, columnspacing=2.2, title="GPU: memory roof, compute roof", title_fontsize=7.6)   # below the plot: the ridge lines run to the axis
l1.get_title().set_color(INK2)
for lg in (l1, l2):
    for t in lg.get_texts(): t.set_color(INK)
out = os.path.join(HERE, "..", "roofline_theory")
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=220, facecolor=SURF)
open(out + ".txt", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("wrote", os.path.abspath(out + ".png"))
