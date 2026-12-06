#!/usr/bin/env python3
"""DPF side and NTT side, GPU baseline against PCG^2, PCG^2 split into ideal and contention; four GPUs, self-contained
(needs only matplotlib; the data is in this file).  Linear axis, to scale: each side is normalised to its GPU baseline.
Usage: python3 plot_dpf_ntt_contention_4gpu_standalone.py [OUT_BASENAME]   -> OUT.png, OUT.pdf"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CFG = [(8, 4), (4, 16), (8, 8), (2, 64), (2, 128)]
ALPHA = {"fast": [6.6, 26.2, 26.2, 104.9, 419.4], "slow": [655.4, 2621.4, 2621.4, 10485.8, 41943.0]}     # resulting alpha, us
TIER = [("fast", "40 Gbps"), ("slow", "400 Mbps")]
# One tuple per (c,t), in the order of CFG.  ms: geomean over logN; shares and %: mean over logN.
#   DPF side, as shares of the GPU baseline's DPF bar (= 1):
#     B ms   the GPU baseline's DPF bar (DPF + waiting for the network)        b_dpf, b_net   its two parts
#     P ms   PCG^2's DPF bar (ideal + contention + waiting for the network)    p_ideal, p_cont, p_net   its three parts
#   NTT side, as shares of the GPU baseline's NTT (= 1):
#     N ms   the GPU baseline's NTT        Q ms   PCG^2's NTT (ideal + contention)        q_ideal, q_cont   its two parts
#   cs %, cn %   contention of the SPU lane / of the NTT lane, in % of the ideal lane
#           (B,  b_dpf, b_net,  P,  p_ideal, p_cont, p_net,  N,  Q,  q_ideal, q_cont,  cs, cn)
DATA = {
    "L40S": {
        "fast": [
            (561.0, 1.0000, 0.0000, 223.57, 0.39804, 0.000579, 0.0000, 8.553, 9.533, 1.0005, 0.1161, 0.145, 11.60),
            (473.4, 1.0000, 0.0000, 223.57, 0.47174, 0.000686, 0.0000, 2.513, 3.092, 1.0007, 0.2372, 0.145, 23.70),
            (1002.4, 1.0000, 0.0000, 447.30, 0.44545, 0.000971, 0.0000, 8.553, 10.399, 1.0000, 0.2222, 0.218, 22.22),
            (322.1, 1.0000, 0.0000, 157.97, 0.49020, 0.000265, 0.0000, 0.544, 0.863, 1.0128, 0.5790, 0.055, 57.09),
            (454.1, 1.0000, 0.0000, 223.27, 0.49155, 0.000179, 0.0000, 0.353, 0.690, 1.0752, 0.8807, 0.036, 81.74),
        ],
        "slow": [
            (561.0, 1.0000, 0.0000, 223.57, 0.39804, 0.000579, 0.0000, 8.553, 9.533, 1.0005, 0.1161, 0.145, 11.60),
            (473.4, 1.0000, 0.0000, 223.57, 0.47174, 0.000686, 0.0000, 2.513, 3.092, 1.0007, 0.2372, 0.145, 23.70),
            (1002.4, 1.0000, 0.0000, 447.30, 0.44545, 0.000971, 0.0000, 8.553, 10.399, 1.0000, 0.2222, 0.218, 22.22),
            (362.0, 0.9067, 0.0933, 240.70, 0.44350, 0.000265, 0.2564, 0.544, 0.863, 1.0128, 0.5790, 0.055, 57.09),
            (764.0, 0.6545, 0.3455, 712.21, 0.31937, 0.000116, 0.6173, 0.353, 0.690, 1.0752, 0.8807, 0.036, 81.74),
        ],
    },
    "RTX PRO 6000": {
        "fast": [
            (282.4, 1.0000, 0.0000, 84.35, 0.29789, 0.001078, 0.0000, 4.615, 4.820, 1.0084, 0.0363, 0.362, 3.63),
            (221.4, 1.0000, 0.0000, 84.26, 0.37963, 0.000970, 0.0000, 1.427, 1.737, 1.0003, 0.2249, 0.255, 22.48),
            (481.2, 1.0000, 0.0000, 168.50, 0.34941, 0.000862, 0.0000, 4.615, 4.987, 1.0084, 0.0739, 0.246, 7.39),
            (206.3, 1.0000, 0.0000, 84.14, 0.40742, 0.000442, 0.0000, 0.505, 0.653, 1.0012, 0.3005, 0.109, 29.99),
            (287.5, 1.0000, 0.0000, 118.94, 0.41338, 0.000299, 0.0000, 0.341, 0.510, 1.0000, 0.5004, 0.072, 50.04),
        ],
        "slow": [
            (282.4, 1.0000, 0.0000, 84.35, 0.29789, 0.001078, 0.0000, 4.615, 4.820, 1.0084, 0.0363, 0.362, 3.63),
            (221.4, 1.0000, 0.0000, 104.54, 0.37963, 0.000970, 0.1204, 1.427, 1.737, 1.0003, 0.2249, 0.255, 22.48),
            (481.2, 1.0000, 0.0000, 176.05, 0.34941, 0.000862, 0.0163, 4.615, 4.987, 1.0084, 0.0739, 0.246, 7.39),
            (298.5, 0.7665, 0.2335, 216.27, 0.31222, 0.000339, 0.4648, 0.505, 0.653, 1.0012, 0.3005, 0.109, 29.99),
            (738.4, 0.4918, 0.5082, 732.50, 0.20287, 0.000147, 0.7892, 0.341, 0.510, 1.0000, 0.5004, 0.072, 50.04),
        ],
    },
    "A100": {
        "fast": [
            (527.9, 1.0000, 0.0000, 68.69, 0.13004, 0.000539, 0.0000, 10.810, 10.820, 1.0000, 0.0009, 0.412, 0.09),
            (356.6, 1.0000, 0.0000, 68.60, 0.19193, 0.000528, 0.0000, 3.275, 3.275, 1.0000, 0.0000, 0.275, 0.00),
            (827.8, 1.0000, 0.0000, 137.05, 0.16531, 0.000470, 0.0000, 10.810, 10.944, 1.0000, 0.0125, 0.284, 1.25),
            (232.9, 1.0000, 0.0000, 48.45, 0.20837, 0.000227, 0.0000, 0.864, 0.889, 1.0000, 0.0303, 0.110, 3.03),
            (313.4, 1.0000, 0.0000, 68.41, 0.21817, 0.000183, 0.0000, 0.603, 0.646, 1.0000, 0.0730, 0.083, 7.30),
        ],
        "slow": [
            (527.9, 1.0000, 0.0000, 68.69, 0.13004, 0.000539, 0.0000, 10.810, 10.820, 1.0000, 0.0009, 0.412, 0.09),
            (356.6, 1.0000, 0.0000, 92.37, 0.19193, 0.000528, 0.0893, 3.275, 3.275, 1.0000, 0.0000, 0.275, 0.00),
            (827.8, 1.0000, 0.0000, 149.22, 0.16531, 0.000470, 0.0160, 10.810, 10.944, 1.0000, 0.0125, 0.284, 1.25),
            (284.8, 0.8436, 0.1564, 193.63, 0.17856, 0.000189, 0.5647, 0.864, 0.889, 1.0000, 0.0303, 0.110, 3.03),
            (711.5, 0.4973, 0.5027, 712.21, 0.10942, 0.000106, 0.8914, 0.603, 0.646, 1.0000, 0.0730, 0.083, 7.30),
        ],
    },
    "B200": {
        "fast": [
            (281.6, 1.0000, 0.0000, 21.24, 0.07615, 0.000115, 0.0000, 4.005, 5.469, 1.3540, 0.0123, 0.147, 0.90),
            (175.2, 1.0000, 0.0000, 21.21, 0.12130, 0.000000, 0.0000, 1.269, 1.642, 1.2952, 0.0000, 0.000, 0.00),
            (419.0, 1.0000, 0.0000, 42.44, 0.10183, 0.000061, 0.0000, 4.005, 5.498, 1.3540, 0.0194, 0.062, 1.44),
            (150.0, 1.0000, 0.0000, 21.21, 0.14145, 0.000000, 0.0000, 0.520, 0.620, 1.1953, 0.0000, 0.000, 0.00),
            (287.4, 1.0000, 0.0000, 42.41, 0.14761, 0.000000, 0.0000, 0.520, 0.620, 1.1953, 0.0000, 0.000, 0.00),
        ],
        "slow": [
            (281.6, 1.0000, 0.0000, 27.31, 0.07615, 0.000115, 0.0234, 4.005, 5.469, 1.3540, 0.0123, 0.147, 0.90),
            (175.4, 0.9987, 0.0013, 58.81, 0.12116, 0.000000, 0.3215, 1.269, 1.642, 1.2952, 0.0000, 0.000, 0.00),
            (419.0, 1.0000, 0.0000, 75.14, 0.10183, 0.000061, 0.1040, 4.005, 5.498, 1.3540, 0.0194, 0.062, 1.44),
            (258.1, 0.6738, 0.3262, 198.68, 0.09646, 0.000000, 0.7227, 0.520, 0.620, 1.1953, 0.0000, 0.000, 0.00),
            (796.7, 0.4798, 0.5202, 752.64, 0.07202, 0.000000, 0.8786, 0.520, 0.620, 1.1953, 0.0000, 0.000, 0.00),
        ],
    },
}
C = dict(bd="#C8322B", pd="#F2A5A0", pdc="#FBE3E0", bn="#D9A21B", pn="#F6E9AB", pnc="#FDF8E2", net="#c9cdd2")     # contention: a lighter shade of its PCG^2 bar
LEG = [("bd", "GPU baseline DPF"), ("bn", "GPU baseline NTT"), ("pd", "PCG$^2$ DPF, ideal"), ("pn", "PCG$^2$ NTT, ideal"), ("pdc", "PCG$^2$ DPF, contention"), ("pnc", "PCG$^2$ NTT, contention"),
       ("net", "Waiting for the network")]   # column by column: the DPF side on the first row, the NTT side on the second

nr = len(DATA); row_h, top_in, bot_in, gap = 0.95, 0.40, 0.40, 0.06; H = top_in + bot_in + nr * row_h + (nr - 1) * gap; YMAX = 3.7
fig, axes = plt.subplots(nr, 2, figsize=(7.16, H), sharex="col", sharey=True, gridspec_kw=dict(wspace=0.03, hspace=gap / row_h, left=0.06, right=0.995, top=1 - top_in / H, bottom=bot_in / H))
n = len(CFG); span, nser = 0.86, 4; w = span / nser * 0.92
txt_kw = dict(rotation=90, ha="center", va="bottom", fontsize=5.0, color="0.15", zorder=8)
num = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"
pct = lambda p: f"+{p:.2f}%" if p < 1 else f"+{p:.1f}%" if p < 10 else f"+{p:.0f}%"
for ri, (name, D) in enumerate(DATA.items()):
    for ci, (tier, title) in enumerate(TIER):
        ax = axes[ri][ci]
        for i, (B, b_dpf, b_net, P, p_ideal, p_cont, p_net, N, Q, q_ideal, q_cont, cs, cn) in enumerate(D[tier]):
            xs = [i + (si - (nser - 1) / 2) * (span / nser) for si in range(4)]
            stacks = [[("bd", b_dpf), ("net", b_net)], [("pd", p_ideal), ("pdc", p_cont), ("net", p_net)], [("bn", 1.0)], [("pn", q_ideal), ("pnc", q_cont)]]
            labs = [num(B), f"{num(P)}  {pct(cs)}", num(N), f"{num(Q)}  {pct(cn)}"]
            for x, st, lab in zip(xs, stacks, labs):
                b = 0.0
                for key, h in st:
                    if h > 0: ax.bar(x, h, w, bottom=b, color=C[key], edgecolor="black", linewidth=0.3, zorder=3); b += h
                ax.annotate(lab, (x, b), xytext=(0, 1.2), textcoords="offset points", **txt_kw)
        ax.set_ylim(0, YMAX); ax.set_yticks([0, 1, 2, 3]); ax.set_xticks(range(n)); ax.set_xlim(-0.58, n - 0.42)
        ax.set_xticklabels([f"{c},{t}\n" + (f"{a:.0f}µs" if a < 1000 else f"{a / 1000:.1f}ms") for (c, t), a in zip(CFG, ALPHA[tier])], fontsize=6.4)
        ax.text(0.012, 0.955, f"{name}, BW {title}", transform=ax.transAxes, fontsize=7.0, ha="left", va="top", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax.grid(axis="y", lw=0.4, color="0.9", zorder=0); ax.set_axisbelow(True); ax.tick_params(labelsize=6.4, pad=1.5, length=2)
        if ri == nr - 1: ax.set_xlabel(r"$(c,t)$  /  resulting $\alpha$", fontsize=7.6, labelpad=1)
fig.text(0.008, (bot_in + (H - top_in)) / 2 / H, "runtime, normalised to the side's GPU baseline;  on the bars: ms, and PCG$^2$'s contention", rotation=90, fontsize=7.2, ha="left", va="center")
hs = [matplotlib.patches.Patch(facecolor=C[k], edgecolor="black", linewidth=0.3, label=l) for k, l in LEG]
fig.legend(handles=hs, fontsize=6.2, ncol=4, loc="lower center", bbox_to_anchor=(0.53, 1 - top_in / H), frameon=False, columnspacing=1.2, handlelength=1.2, handletextpad=0.5, borderaxespad=0.15)
out = sys.argv[1] if len(sys.argv) > 1 else "dpf_ntt_contention_4gpu"
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=300, pad_inches=0.02)
print("wrote", out + ".png", out + ".pdf")
