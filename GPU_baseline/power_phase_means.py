#!/usr/bin/env python3
"""Mean board power per phase of a run_power.sh directory, for a machine whose power_trace.csv cannot be pushed:
phase power = NVML energy counter / phase time where the run recorded it, else the nvidia-smi mean over
[start + 1 s, end - 0.5 s] (the rule of PIM/tools/contention/power_energy.py and plot_fig6_energy_4gpu.py).
Writes DIR/phase_power.csv (phase,watts,samples,source,seconds) and prints it.  Run it on the machine that recorded the
trace (the trace's timestamps are local time).
Usage: power_phase_means.py DIR      e.g. GPU_baseline/results_a100/power"""
import csv, os, sys
from datetime import datetime
D = sys.argv[1]; ts = lambda s: datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp(); trace = []
for r in csv.reader(open(os.path.join(D, "power_trace.csv"))):
    try: trace.append((ts(r[0]), float(r[1].replace(" W", ""))))
    except Exception: pass
rows = []
for r in csv.DictReader(open(os.path.join(D, "phases.csv"))):
    s, e = float(r["start"]), float(r["end"]); en = r.get("energy_mJ", "NA"); v = [p for t, p in trace if s + 1.0 <= t <= e - 0.5]
    if en not in ("NA", "", None): rows.append((r["phase"], float(en) / 1e3 / (e - s), len(v), "nvml", e - s))
    else: rows.append((r["phase"], sum(v) / len(v) if v else float("nan"), len(v), "smi", e - s))
with open(os.path.join(D, "phase_power.csv"), "w") as f:
    f.write("phase,watts,samples,source,seconds\n")
    for p, w, n, src, d in rows: f.write(f"{p},{w:.2f},{n},{src},{d:.2f}\n")
print(open(os.path.join(D, "phase_power.csv")).read(), end="")
print(f"trace samples: {len(trace)}  phases: {len(rows)}  phases without samples: {sum(1 for r in rows if r[2] == 0 and r[3] == 'smi')}")
