#!/usr/bin/env python3
"""Roofline figure of the GPU baseline's DPF stage from run_roofline.sh's csvs (all values measured on the GPU).
x = ChaCha8 blocks per byte of the stage (roofline_report.py's accounting), y = G blocks/s (kernel-only).
Roofs: memory = largest measured bandwidth x blocks per byte; compute = measured ChaCha8 block rate without memory traffic.
Points: one block of t^2 DPFs at 2^28 leaves, tree depth 16 .. 24 (one marker per depth and stage).
Usage: plot_roofline.py TAG   -> ../results_TAG/gpudpf_roofline_TAG.{png,pdf}"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1]; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f"results_{tag}")
roofs = list(csv.DictReader(open(os.path.join(D, f"gpudpf_roofs_{tag}.csv"))))
pts = [r for r in csv.DictReader(open(os.path.join(D, f"gpudpf_roofline_{tag}.csv"))) if r["kind"] == "const_leaves" and r["status"] == "OK"]
BW = max(float(r["value"]) for r in roofs if r["kind"] == "memory")
PK = {r["name"]: float(r["value"]) for r in roofs if r["kind"] == "compute"}
PH, PC = PK["chacha8"], PK["chacha8_convert"]; gpu = roofs[0]["gpu"].replace("NVIDIA ", "")

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# stage -> (colour, marker); fixed order, the palette's first three slots (distinct for every pair), shape as second cue
ST = [("Tree expansion", "#2a78d6", "^"), ("Output layer", "#eb6834", "s"), ("Whole DPF", "#1baf7a", "o")]


def stage_xy(r):
    lv, nd, ge = float(r["leaves"]), float(r["nodes"]), float(r["g_elems"])
    ex = float(r["hash_ms"]) + float(r["level_ms"]); cv = float(r["sum_ms"]) + float(r["scatter_ms"])
    be, bc = nd * 96, lv * 32 + ge * 16
    return [(nd / be, nd / ex / 1e6), (2 * lv / bc, 2 * lv / cv / 1e6), ((nd + 2 * lv) / (be + bc), (nd + 2 * lv) / (ex + cv) / 1e6)]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(figsize=(6.6, 4.5), facecolor=SURF); ax.set_facecolor(SURF)
X0, X1 = 3e-3, 1.0; ridge = PH / BW
ax.plot([X0, ridge], [BW * X0, PH], color=INK, lw=2, solid_capstyle="round", zorder=3)
ax.plot([ridge, X1], [PH, PH], color=INK, lw=2, solid_capstyle="round", zorder=3)
ax.plot([PC / BW, X1], [PC, PC], color=INK2, lw=1, zorder=2)

XY = [stage_xy(r) for r in pts]
rng = lambda lo, hi, f: f"{lo:{f}}" if f"{lo:{f}}" == f"{hi:{f}}" else f"{lo:{f}}–{hi:{f}}"
LAB = []   # (text, anchor in data units), placed after the layout is final
for i, (name, col, mk) in enumerate(ST):
    xs = [p[i][0] for p in XY]; ys = [p[i][1] for p in XY]
    ax.scatter(xs, ys, s=64, marker=mk, color=col, edgecolors=SURF, linewidths=1.6, zorder=5, label=name)
    # share of the stage's bound min(compute roof, memory roof x blocks per byte), direct label beside the cluster
    pk = (PH, PC, 3 / (1 / PH + 2 / PC))[i]
    f = [100 * y / min(pk, BW * x) for x, y in zip(xs, ys)]
    LAB.append((f"{name}\n{rng(min(ys), max(ys), '.1f')} G blocks/s\n{rng(min(f), max(f), '.0f')}% of the roof", (max(xs), (min(ys) * max(ys)) ** 0.5)))

xa = 4.2e-3
mem_label = ax.text(xa, BW * xa * 1.2, f"Memory roof: {BW:.0f} GB/s", rotation_mode="anchor", fontsize=8.5, color=INK, ha="left", va="bottom")
ph_label = ax.text(X1 * 0.93, PH * 1.1, f"Compute roof: {PH:.1f} G ChaCha8 blocks/s", fontsize=8.5, color=INK, ha="right", va="bottom")
pc_label = ax.text(X1 * 0.93, PC / 1.12, f"with mod p: {PC:.1f}", fontsize=7.5, color=INK2, ha="right", va="top")

ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(X0, X1); ax.set_ylim(1.5, 200)
ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_yticks([2, 5, 10, 20, 50, 100, 200]); ax.set_yticklabels(["2", "5", "10", "20", "50", "100", "200"])
ax.minorticks_off(); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("Operation intensity (ChaCha8 blocks per byte moved)")
ax.set_ylabel("Throughput (G ChaCha8 blocks/s)")
# where each stage sits: within 1.25x of its ridge (compute roof / memory roof) = at the ridge, else under the roof on its side
def where(i):
    r = max(p[i][0] for p in XY) * BW / (PH, PC, 3 / (1 / PH + 2 / PC))[i]
    return "at the ridge" if 0.8 < r < 1.25 else "under the memory roof" if r < 1 else "under the compute roof"
W = [where(i) for i in range(3)]; G = {}
for (name, _, _), w in zip(ST, W): G.setdefault(w, []).append(name.lower().replace("dpf", "DPF"))
ttl = (f"every stage of the GPU baseline's DPF sits {W[0]}" if len(G) == 1 else
       "; ".join(" and ".join(v) + " " + w for w, v in G.items()))
ax.set_title(f"{gpu}: {ttl}", fontsize=10 if len(G) == 1 else 9.2, color=INK, loc="left", pad=22)
ax.text(0, 1.035, "Roofs and points measured on this GPU; kernel-only time; one block of t² DPFs, 2²⁸ leaves, tree depth 16–24",
        transform=ax.transAxes, fontsize=7.6, color=INK2, ha="left", va="bottom")
leg = ax.legend(loc="lower right", frameon=False, fontsize=8, handletextpad=0.3, borderaxespad=0.6)
for t in leg.get_texts(): t.set_color(INK)
fig.tight_layout()
import math   # the label follows the memory roof's slope on the page
(u0, v0), (u1, v1) = ax.transData.transform([(X0, BW * X0), (ridge, PH)])
mem_label.set_rotation(math.degrees(math.atan2(v1 - v0, u1 - u0)))
# stage labels: the first position (right of the cluster, then below it, then further below with a leader) that is clear of
# the labels already placed, of the other clusters, of the roof texts and of the roof lines
fig.canvas.draw(); R = fig.canvas.get_renderer(); inv = ax.transData.inverted()
taken = [t.get_window_extent(R) for t in (pc_label, ph_label)] + [leg.get_window_extent(R)]
dots = [ax.transData.transform((x, y)) for p in XY for x, y in p]
def clear(bb, own):
    if any(bb.expanded(1.1, 1.5).overlaps(o) for o in taken): return False
    if any(bb.x0 - 6 < u < bb.x1 + 6 and bb.y0 - 6 < v < bb.y1 + 6 for k, (u, v) in enumerate(dots) if k % 3 != own): return False
    (xl, yb), (xr, yt) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return xl > X0 and xr < X1 and (yt < min(PC, BW * xl) / 1.06 or yb > PH * 1.06)
CAND = [(10, -2, "left", "center"), (0, -12, "center", "top"), (10, -30, "left", "top"), (-10, -2, "right", "center"), (-10, -30, "right", "top"),
        (10, -60, "left", "top"), (-10, -60, "right", "top"), (10, -95, "left", "top"), (10, -130, "left", "top")]
for i, (txt, xy) in enumerate(LAB):
    for dx, dy, ha, va in CAND:
        far = abs(dy) > 20
        t = ax.annotate(txt, xy=xy, xytext=(dx, dy), textcoords="offset points", va=va, ha=ha, fontsize=8, color=INK, linespacing=1.25,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=6) if far else None)
        t.update_positions(R); bb = matplotlib.text.Text.get_window_extent(t, R)   # the text alone, without the leader
        if clear(bb, i): taken.append(bb); break
        t.remove()
    else: raise SystemExit(f"no clear position for the label of {ST[i][0]}")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(D, f"gpudpf_roofline_{tag}.{ext}"), dpi=220, facecolor=SURF)
print("wrote", os.path.abspath(os.path.join(D, f"gpudpf_roofline_{tag}.png")))
