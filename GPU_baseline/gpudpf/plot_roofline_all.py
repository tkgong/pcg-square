#!/usr/bin/env python3
"""The rooflines of the GPU baseline's DPF stage on several GPUs in one figure (plot_roofline.py's data and accounting).
x = ChaCha8 blocks per byte of the stage, y = G blocks/s (kernel-only).  One roof per GPU (colour): memory = largest
measured bandwidth x blocks per byte, compute = measured ChaCha8 block rate without memory traffic.  One marker shape
per stage; a GPU with run_roofline.sh's csvs shows one block of t^2 DPFs at 2^28 leaves for every tree depth 16 .. 24,
a GPU with the rounds sweep's report only (gpudpf_rounds_TAG.txt) shows that sweep's one block (8 rounds).
Usage: plot_roofline_all.py [TAG ...]   (default l40s pro6000 a100 b200)   -> ../roofline_all.{png,pdf}"""
import csv, math, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); TAGS = sys.argv[1:] or ["l40s", "pro6000", "a100", "b200"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLT = {"l40s": "#2a78d6", "a100": "#eb6834", "b200": "#1baf7a", "pro6000": "#8a5cd0"}   # colour follows the GPU, not its position
COL = [COLT.get(t, "#52514e") for t in TAGS]
ST = [("Tree expansion", "^"), ("Output layer", "s"), ("Whole DPF", "o")]   # stage -> marker


def load(tag):
    """-> (name, memory roof GB/s, ChaCha8 roof, with mod p, points [(leaves, nodes, g, hash, children, sums, scatter ms)], one block only?)"""
    D = os.path.join(HERE, "..", f"results_{tag}"); pr, pp = os.path.join(D, f"gpudpf_roofs_{tag}.csv"), os.path.join(D, f"gpudpf_roofline_{tag}.csv")
    if os.path.exists(pr) and os.path.exists(pp):
        R = list(csv.DictReader(open(pr))); pk = {r["name"]: float(r["value"]) for r in R if r["kind"] == "compute"}
        P = [tuple(float(r[k]) for k in ("leaves", "nodes", "g_elems", "hash_ms", "level_ms", "sum_ms", "scatter_ms"))
             for r in csv.DictReader(open(pp)) if r["kind"] == "const_leaves" and r["status"] == "OK"]
        return R[0]["gpu"], max(float(r["value"]) for r in R if r["kind"] == "memory"), pk["chacha8"], pk["chacha8_convert"], P, False
    if os.path.exists(os.path.join(D, f"gpudpf_roofline_{tag}.txt")):   # the job's text report (csvs not in the repository): the same points
        import roofline_txt; return roofline_txt.read(os.path.join(D, f"gpudpf_roofline_{tag}.txt")) + (False,)
    T = open(os.path.join(D, f"gpudpf_rounds_{tag}.txt")).read(); h = re.search(r": (.*?), the GPU baseline.*t = (\d+), logN = (\d+), ([\d,]+) leaves", T)
    m = re.search(r"^\s+8 \|\s+([\d.]+) \(\s*([\d.]+)\)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+) \(.*?\)\s+([\d.]+) \(.*?\)\s+([\d.]+) \(.*?\)\s+([\d.]+) \(", T, re.M)
    t, lg, lv = int(h.group(2)), int(h.group(3)), int(h.group(4).replace(",", ""))
    return h.group(1), float(m.group(3)), float(m.group(1)), float(m.group(2)), [(lv, lv - t * t, 1 << lg) + tuple(float(m.group(i)) for i in (4, 5, 6, 7))], True


def stage_xy(p):
    lv, nd, ge, h, c, s, sc = p; be, bc = nd * 96, lv * 32 + ge * 16
    return [(nd / be, nd / (h + c) / 1e6), (2 * lv / bc, 2 * lv / (s + sc) / 1e6), ((nd + 2 * lv) / (be + bc), (nd + 2 * lv) / (h + c + s + sc) / 1e6)]


G = [load(t) for t in TAGS]; short = lambda n: n.replace("NVIDIA ", "").replace("-SXM4-80GB", "").replace(" Blackwell Server Edition", "")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(figsize=(7.4, 5.6), facecolor=SURF); ax.set_facecolor(SURF)
X0, X1 = 3e-3, 1.0; rows = []
for gi, (name, bw, ph, pc, P, one) in enumerate(G):
    col = COL[gi]; ridge = ph / bw
    ax.plot([X0, ridge, X1], [bw * X0, ph, ph], color=col, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    XY = [stage_xy(p) for p in P]
    for si, (sn, mk) in enumerate(ST):
        xs = [q[si][0] for q in XY]; ys = [q[si][1] for q in XY]; bound = [min((ph, pc, 3 / (1 / ph + 2 / pc))[si], bw * x) for x in xs]
        ax.scatter(xs, ys, s=58, marker=mk, color=col, edgecolors=SURF, linewidths=1.5, zorder=5)
        rows.append((short(name), sn, min(ys), max(ys), min(100 * y / b for y, b in zip(ys, bound)), max(100 * y / b for y, b in zip(ys, bound))))
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(X0, X1); ax.set_ylim(1.5, 200)
ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_yticks([2, 5, 10, 20, 50, 100, 200]); ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
ax.minorticks_off(); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("Operation intensity (ChaCha8 blocks per byte moved)"); ax.set_ylabel("Throughput (G ChaCha8 blocks/s)")
ax.set_title(f"Roofline of the GPU baseline's DPF stage on {len(G)} GPUs, measured roofs", fontsize=10, color=INK, loc="left", pad=22)
ones = [short(g[0]) for g in G if g[5]]
ax.text(0, 1.035, "Roofs (lines) and points measured on each GPU; kernel-only time; one block of t² DPFs, 2²⁸ leaves, tree depth 16–24"
        + (f" ({', '.join(ones)}: 20)" if ones else ""), transform=ax.transAxes, fontsize=7.4, color=INK2, ha="left", va="bottom")
hg = [Line2D([], [], color=COL[i], lw=2.4, label=f"{short(g[0])}: {g[1]:.0f} GB/s, {g[2]:.1f} G blocks/s") for i, g in enumerate(G)]
hs = [Line2D([], [], color="none", marker=mk, ms=6.5, mfc=INK2, mec=SURF, mew=1.2, label=sn) for sn, mk in ST]
l2 = ax.legend(handles=hs, loc="upper left", frameon=False, fontsize=8, handletextpad=0.3, borderaxespad=0.6)
fig.tight_layout(rect=(0, 0.1, 1, 1))
l1 = fig.legend(handles=hg, loc="lower center", ncol=2, frameon=False, fontsize=8, handletextpad=0.6, columnspacing=2.2, title="GPU: measured memory roof, measured compute roof", title_fontsize=7.6)   # the roofs' values: four roofs leave no room on the lines
l1.get_title().set_color(INK2)
for lg in (l1, l2):
    for t in lg.get_texts(): t.set_color(INK)
out = os.path.join(HERE, "..", "roofline_all")
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=220, facecolor=SURF)
print("wrote", os.path.abspath(out + ".png"))
print("GPU, stage: G blocks/s (min - max over the points), % of the stage's bound min(compute roof, memory roof x blocks per byte)")
for r in rows: print(f"  {r[0]:5s} {r[1]:15s} {r[2]:5.1f} - {r[3]:5.1f}   {r[4]:3.0f} - {r[5]:3.0f}%")
