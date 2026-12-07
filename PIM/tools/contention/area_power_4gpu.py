#!/usr/bin/env python3
"""Area and power overhead of the SPU array on four platforms (one SPU per bank, SPU clock 1 GHz), and the public AiM figures beside it.
Per SPU: area 0.251120 mm^2 (per-unit area table: Compute 24.993 + LSU 34.877 + Registers 188.009 + other 3.241 e-3 mm^2);
power 34.391 mW at 2.25 GHz scaled linearly with the clock to 1 GHz.
Die areas and SPUs per die (the paper's accounting: the SPUs of the banks on one die against that die's area):
  L40S      GDDR6, 16 banks per channel = per die, 36.32 mm^2                                        (the paper's reference)
  PRO 6000  GDDR7 24 Gb package = 2 dies (DDP), 32 packages -> 64 dies = 64 channels, 16 banks each; 38.85 mm^2/die (Samsung, 1b,
            ISSCC 2025 paper 30.3, Fig. 30.3.7) or 29.10 mm^2 (SK hynix, 1c, "24Gb DDP", ISSCC 2026 paper 15.9, Fig. 15.9.7).
            Samsung's table says "24Gb/PKG" and "38.85 mm2/die" without the die count: two dies is an INFERENCE (24 Gb on 38.85 mm^2
            would be 0.62 Gb/mm^2); which vendor's chips are on the card is not known
  A100      HBM2E 16 GB stack = 8 dies of 16 Gb, 256 banks -> 32 per die; 10 x 11 mm = 110 mm^2 (ISSCC 2020 report on the 16 GB
            HBM2E parts; the report does not say die or package: taken as the die-sized stack footprint)
  B200      HBM3E, 64 banks per die, 121 mm^2                                                         (the paper's reference, AttAcc accounting)
TDP: L40S 350 W, B200 1000 W (the paper's); RTX PRO 6000 600 W, A100 400 W (NVIDIA specifications, not re-verified here).
AiM (SK hynix GDDR6-AiM, public): 1y nm, 8 Gb = 4 Gb DDP, 16 PU per die (one per bank), 1 GHz, MAC on 16 BF16 per 32-byte column,
512 GFLOPS per die, 2 KB global buffer, MAC_REG / AF_REG latches (ASPLOS'23 tutorial, Hot Chips 2024 slides); about 20 % of the die
(Hot Chips 2024, as reported) and 0.19 mm^2 per PU (PIM-GPT, citing SK hynix) -- both SECONDARY sources.
Usage: area_power_4gpu.py [OUT_DIR]   -> OUT_DIR/area_power_4gpu.txt"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "docs", "figures")
A, P = 0.251120, 34.391 * 1.0 / 2.25
ROWS = [("L40S", 384, 16, [(36.32, "GDDR6 die")], 350), ("RTX PRO 6000", 1024, 16, [(38.85, "GDDR7 die, Samsung 1b"), (29.10, "GDDR7 die, SK hynix 1c")], 600),
        ("A100", 1280, 32, [(110.0, "HBM2E die")], 400), ("B200", 4096, 64, [(121.0, "HBM3 die")], 1000)]
L = [__doc__.split("Usage")[0].strip(), "", f"per SPU: {A:.6f} mm2, {P:.3f} mW at 1 GHz", ""]
for name, n, per, dies, tdp in ROWS:
    L.append(f"{name:13s} {n:5d} SPUs: {n * A:8.2f} mm2, {n * P / 1e3:6.2f} W = {100 * n * P / 1e3 / tdp:.2f}% of {tdp} W | {per} SPUs per die = {per * A:.2f} mm2: "
             + "; ".join(f"{100 * per * A / d:.2f}% of {d:g} mm2 ({lab})" for d, lab in dies))
L += ["", f"AiM PU 0.19 mm2 (1y nm, secondary source): the SPU is {A / 0.19:.2f}x; its registers alone (0.188009 mm2) are {0.188009 / 0.19:.2f}x; AiM about 20% of its die for 16 PUs"]
# Samsung HBM-PIM (Lee et al., ISCA 2021, Tables IV and V): PIM execution unit = 16 FP16 multipliers + 16 adders, CRF 32 x 32 b, GRF 16 x 256 b,
# SRF 16 x 16 b, about 200,000 logic gates, 0.712 mm^2 in a 20 nm DRAM process (silicon); 32 units on an 84.4 mm^2 die (one per two banks).
# DRAM process -> DRAM process: area scaled with the square of the feature size.  The feature size of "1z" is an ASSUMPTION (15 nm; 14 and 16 beside it).
HP, HP_NM, HP_DIE, HP_N = 0.712, 20.0, 84.4, 32
L += ["", f"Samsung HBM-PIM execution unit: {HP} mm2 at {HP_NM:g} nm DRAM (silicon), {HP_N} per {HP_DIE} mm2 die = {HP_N * HP:.2f} mm2 = {100 * HP_N * HP / HP_DIE:.1f}% of the die",
      "projected to 1z by (F / 20 nm)^2 [F of 1z ASSUMED]:"]
for F in (15.0, 14.0, 16.0):
    h = HP * (F / HP_NM) ** 2
    L.append(f"   1z = {F:g} nm: unit {h:.3f} mm2 -> SPU {A:.6f} mm2 = {100 * A / h:.1f}% of it ({100 * (A / h - 1):+.1f}%)" + (" | one such unit per bank on our dies against the SPU: "
             + "; ".join(f"{name} {100 * per * h / dies[0][0]:.1f}% vs {100 * per * A / dies[0][0]:.1f}%" for name, n, per, dies, tdp in ROWS) if F == 15.0 else ""))
# The SPU's added logic (Compute 24.993 + LSU 34.877 = 59.870 e-3 mm^2 at 1z) projected to the HBM-PIM unit's 20 nm DRAM process, (20 nm / F)^2,
# and added to that unit: overhead over the 0.712 mm^2 unit and over the 84.4 mm^2 die (32 units as fabricated; 64 = one per bank).
ADD = (24.993 + 34.877) / 1e3
L += ["", f"SPU added logic (Compute + LSU) {ADD:.6f} mm2 at 1z, projected to 20 nm and added to the HBM-PIM unit [F of 1z ASSUMED]:"]
for F in (15.0, 14.0, 16.0):
    x = ADD * (HP_NM / F) ** 2
    L.append(f"   1z = {F:g} nm: {x:.4f} mm2 per unit = +{100 * x / HP:.1f}% of the {HP} mm2 unit | per die: 32 units {32 * x:.2f} mm2 = {100 * 32 * x / HP_DIE:.2f}% of {HP_DIE} mm2, 64 units {64 * x:.2f} mm2 = {100 * 64 * x / HP_DIE:.2f}%")
open(os.path.join(OUT, "area_power_4gpu.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L[-4:]))

# LaTeX: the SPU's added logic over one HBM-PIM execution unit.  Power of the added logic = (Compute 1.907 + LSU 11.242 mW at 2.25 GHz,
# the per-module power table) scaled to 1 GHz; HBM-PIM reports no per-unit power, only the device: +5.4% over HBM (Sec. VII-C).
pr = lambda v, F: v / 1e3 * (HP_NM / F) ** 2
rng = lambda v: f"{pr(v, 15):.4f}\\,mm$^2$"
x15, x14, x16 = (pr(59.870, F) for F in (15, 14, 16))
T = ["\\begin{table}[htbp]", "\\centering",
     "\\caption{Incremental overhead of the SPU's added logic (compute and LSU) over a Samsung HBM-PIM execution unit~\\cite{hbmpim}. The added logic is "
     "projected from 1z to HBM-PIM's 20\\,nm DRAM process by $(20/F)^2$ with $F=15$\\,nm; $F=14$/$16$\\,nm in parentheses. The general registers are shared.}",
     "\\label{tab:hbmpim_overhead}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
     "& \\textbf{HBM-PIM unit} & \\textbf{SPU increment} & \\textbf{Overhead} \\\\", "\\midrule",
     "Datapath & 16 FP16 MUL + 16 ADD & ARX + modular ALU, LSU & -- \\\\",
     "Registers & GRF $256\\text{b}\\times16$, CRF, SRF & shared & -- \\\\",
     "Clock & 250--300\\,MHz & 1\\,GHz & -- \\\\",
     f"Compute area & -- & {rng(24.993)} & -- \\\\",
     f"LSU area & -- & {rng(34.877)} & -- \\\\",
     f"Area per unit & {HP}\\,mm$^2$ & {x15:.4f}\\,mm$^2$ & ${100 * x15 / HP:.1f}\\%$ (${100 * x14 / HP:.1f}$/${100 * x16 / HP:.1f}\\%$) \\\\",
     f"Per die, 32 units & {HP_N * HP:.2f}\\,mm$^2$ ({100 * HP_N * HP / HP_DIE:.1f}\\% of die) & {32 * x15:.2f}\\,mm$^2$ & ${100 * 32 * x15 / HP_DIE:.2f}\\%$ of die \\\\",
     f"Per die, 64 units & -- & {64 * x15:.2f}\\,mm$^2$ & ${100 * 64 * x15 / HP_DIE:.2f}\\%$ of die \\\\",
     f"Power & device $+5.4\\%$ over HBM & {(1.907 + 11.242) / 2.25:.3f}\\,mW per unit & -- \\\\",
     "\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "hbmpim_overhead.tex"), "w").write("\n".join(T) + "\n"); print("\n".join(T))

# LaTeX: area and power of the SPU array per platform, with the HBM-PIM reference = one HBM-PIM execution unit per bank on the same
# dies, its 0.712 mm^2 projected from 20 nm to 1z by (F / 20 nm)^2, F = 15 nm ASSUMED.  HBM-PIM reports no per-unit power.
H15 = HP * (15.0 / HP_NM) ** 2
T = ["\\begin{table*}[t]", "\\centering",
     f"\\caption{{Area and power overhead of the SPU array (one SPU per bank, {A:.6f}\\,mm$^2$ and {P:.3f}\\,mW per SPU at 1\\,GHz). "
     f"HBM-PIM ref.: one Samsung HBM-PIM execution unit~\\cite{{hbmpim}} per bank on the same dies, its 0.712\\,mm$^2$ at 20\\,nm projected to 1z "
     f"({H15:.3f}\\,mm$^2$, $F=15$\\,nm); its per-unit power is not reported.}}", "\\label{tab:area_power}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{@{}l rr rr rr rr@{}}", "\\toprule",
     "& & & \\multicolumn{2}{c}{\\textbf{Area per die}} & \\multicolumn{2}{c}{\\textbf{Power}} & \\multicolumn{2}{c}{\\textbf{HBM-PIM ref.}} \\\\",
     "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
     "\\textbf{Platform} & \\textbf{SPUs} & \\textbf{Total (mm$^2$)} & \\textbf{mm$^2$} & \\textbf{\\% of die} & \\textbf{W} & \\textbf{\\% of TDP} & \\textbf{mm$^2$/die} & \\textbf{\\% of die} \\\\",
     "\\midrule"]
for name, n, per, dies, tdp in ROWS:
    d, lab = dies[0]
    T.append(f"{name.replace('RTX ', '')} ({lab.split(',')[0].replace(' die', '')}, {per}/die, {d:g}\\,mm$^2$) & {n:,} & {n * A:.2f} & {per * A:.2f} & ${100 * per * A / d:.2f}\\%$ & "
             f"{n * P / 1e3:.2f} & ${100 * n * P / 1e3 / tdp:.2f}\\%$ & {per * H15:.2f} & ${100 * per * H15 / d:.2f}\\%$ \\\\")
T += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
open(os.path.join(OUT, "area_power_4gpu.tex"), "w").write("\n".join(T) + "\n"); print("\n".join(T))

# LaTeX (single column): SPU area / power breakdown, the HBM-PIM unit rebuilt in the SPU's own area accounting, and the SPU's added logic over it.
# HBM-PIM unit (ISCA 2021, Sec. VI): "consists of 16 16-bit SIMD lanes, each with a FP multiplier, a FP adder, a 32-entry CRF, a 16-entry GRF and
# a 16-entry SRF.  It is implemented with approximately 200,000 logic gates consuming 0.712 mm^2" -> the 200,000 gates are the WHOLE unit, registers included.
# The SPU's accounting (the synthesis table behind Table III): logic = ASAP7 area x (10/7)^2 x 10 (DRAM-process density), 1z = 10 nm.
#   unit       200,000 gates x ASAP7 NAND2x1 0.08748 um^2 (asap7sc7p5t RVT TT liberty) x (10/7)^2 x 10   [one gate = one NAND2x1: ASSUMED]
#   registers  the same GRF / SRF as the SPU -> 188.009e-3 mm^2;   MAC logic = unit - registers
#   SPU added over the unit = (Compute + LSU) / unit: the same accounting on both sides, no projection of Samsung's silicon area.
# Power: per-module power at 2.25 GHz (1.907 / 11.242 / 20.989 / 0.253 = 34.391 mW) scaled linearly to 1 GHz.
SPU_A = [("Compute (ChaCha)", 24.993, 1.907), ("LSU", 34.877, 11.242), ("Registers (GRF/SRF)", 188.009, 20.989), ("Other logic", 3.241, 0.253)]
REG, K = 188.009, (10 / 7) ** 2 * 10
unit = lambda nand2: 200000 * nand2 * K / 1e3                     # 1e-3 mm^2
tot = unit(0.08748); t5 = unit(0.05832)
print(f"\nHBM-PIM in the SPU's accounting (1e-3 mm2): unit 200,000 x 0.08748 um2 x {K:.3f} = {tot:.3f}; registers {REG:.3f}; MAC logic {tot - REG:.3f}; "
      f"SPU added {ADD * 1e3:.3f} = +{100 * ADD * 1e3 / tot:.1f}% (Compute +{100 * 24.993 / tot:.1f}%, LSU +{100 * 34.877 / tot:.1f}%)")
print(f"   one gate = NAND2xp5 0.05832 um2 instead: unit {t5:.3f}, MAC logic {t5 - REG:.3f}, SPU added +{100 * ADD * 1e3 / t5:.1f}%")
pc = lambda a: f"{100 * a / tot:.1f}\\%"
T = ["\\begin{table}[htbp]", "\\centering",
     "\\caption{Area and power breakdown of the SPU (1z, 1\\,GHz) and its added logic over the Samsung HBM-PIM execution unit~\\cite{hbmpim}. "
     "The HBM-PIM unit (200k gates) is projected like the SPU logic; it uses the same GRF/SRF registers, and the remainder is its MAC logic.}",
     "\\label{tab:spu_hbmpim}", "\\footnotesize", "\\setlength{\\tabcolsep}{3.2pt}", "\\renewcommand{\\arraystretch}{1.02}",
     "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}llrr@{}}", "\\toprule",
     "\\textbf{Unit} & \\textbf{Module} & \\textbf{Area ($10^{-3}$ mm$^2$)} & \\textbf{Power (mW)} \\\\", "\\midrule",
     "\\multirow{5}{*}{\\textbf{SPU}}"]
for m, a, p_ in SPU_A: T.append(f"& {m} & {a:.3f} & {p_ / 2.25:.3f} \\\\")
T += ["\\cmidrule(lr){2-4}", f"& \\textbf{{Total}} & \\textbf{{{A * 1e3:.3f}}} & \\textbf{{{P:.3f}}} \\\\", "\\midrule",
      "\\multirow{3}{*}{\\textbf{HBM-PIM}}", f"& Registers (GRF/SRF) & {REG:.3f} & -- \\\\", f"& MAC logic & {tot - REG:.3f} & -- \\\\", "\\cmidrule(lr){2-4}",
      f"& \\textbf{{Total (200k gates)}} & \\textbf{{{tot:.3f}}} & -- \\\\", "\\midrule",
      "\\multirow{3}{*}{\\shortstack[l]{\\textbf{SPU added}\\\\\\textbf{over HBM-PIM}}}",
      f"& Compute (ChaCha) & {24.993:.3f} ({pc(24.993)}) & {1.907 / 2.25:.3f} \\\\", f"& LSU & {34.877:.3f} ({pc(34.877)}) & {11.242 / 2.25:.3f} \\\\", "\\cmidrule(lr){2-4}",
      f"& \\textbf{{Total}} & \\textbf{{{ADD * 1e3:.3f} ({pc(ADD * 1e3)})}} & \\textbf{{{(1.907 + 11.242) / 2.25:.3f}}} \\\\",
      "\\bottomrule", "\\end{tabular*}", "\\end{table}"]
open(os.path.join(OUT, "spu_hbmpim_table.tex"), "w").write("\n".join(T) + "\n"); print("\n".join(T))

# Platform overhead split: (a) the PCG^2-only SPU (ChaCha only, one per bank); (b) a full unit = the HBM-PIM unit (in the SPU's accounting, above)
# extended with the SPU's added logic, one per bank; and the increment of (b) over a die that already carries one HBM-PIM unit per bank.
# Added logic in two readings: Compute + LSU (the table), or everything of the SPU except the shared registers (Compute + LSU + Other logic).
# Power of the HBM-PIM unit is not published: only the SPU-only power and the added-logic power are given.
S = ["Platform overhead split (one unit per bank, SPUs at 1 GHz; per-die area share = units of one die / die area)", ""]
for lab, add, addp in (("Compute + LSU", 59.870, (1.907 + 11.242) / 2.25), ("Compute + LSU + Other logic (all but the registers)", 63.111, (1.907 + 11.242 + 0.253) / 2.25)):
    full = tot + add
    S.append(f"added = {lab}: {add:.3f}e-3 mm2 = +{100 * add / tot:.1f}% of the HBM-PIM unit ({tot:.3f}); full unit {full:.3f}e-3 mm2; added power {addp:.3f} mW")
    for name, n, per, dies, tdp in ROWS:
        d = dies[0][0]
        S.append(f"   {name:13s} SPU only: area {100 * per * A / d:5.2f}% of the die, power {n * P / 1e3:6.2f} W = {100 * n * P / 1e3 / tdp:.2f}% of TDP | "
                 f"HBM-PIM unit {100 * per * tot / 1e3 / d:5.2f}% | full unit {100 * per * full / 1e3 / d:5.2f}% | increment over HBM-PIM: area {100 * per * add / 1e3 / d:.2f}% of the die, "
                 f"power {n * addp / 1e3:5.2f} W = {100 * n * addp / 1e3 / tdp:.2f}% of TDP")
    S.append("")
open(os.path.join(OUT, "overhead_split.txt"), "w").write("\n".join(S) + "\n"); print("\n".join(S))
