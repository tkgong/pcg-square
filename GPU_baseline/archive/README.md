# Archived GPU baselines

`halftree_baseline/`: the GPU DPF baseline used until 2026-11-29 (commit 5acf9da and earlier): half-tree DPF, ChaCha8,
one keystream block per parent, the last child by XOR fold, variants selected at run time (`CONV_V2`, `--batch-blocks`,
`PCG_NTT`, `--prf`, `--conv`, `--widths`, `--A`). Replaced by `../gpudpf` (built on GPU-DPF), which is 1.23x slower on the
DPF stage (L40S, geomean over the 20 cells measured with both).

- `code/`: the bench drivers, run and job scripts, gate scripts, and `radix/` (mixed-radix / wide-leaf variants of the
  half-tree baseline and the GPU-DPF-style PRF timing variants). They were moved here as they were; to run them, check
  out commit 5acf9da.
- `data_l40s/`, `final_l40s/`, `net_out_l40s_full/`, `dpf_shape/`, `results_l40s/`: its L40S measurements.
- `b200_pcg_baseline/`, `pcg_baseline_out_235933_prev/`, `results_b200/`: its B200 measurements.

Not moved: `../common/dpf_gpu.*` and `../common/leaf_convert_cuda.*` (the half-tree kernels; `CPU_baseline`'s GPU
dispatch includes them), the NTT benches and results, and the power traces under `../results_*/power` (their DPF phases
were measured with the archived baseline and are superseded once the power run is repeated with `../gpudpf`).

Results computed with the archived baseline (everything under `PIM/results` dated before this change, including
`PIM/results/contention/final_window/final/` and `cheddar/aim_ext.txt`) are not comparable with results computed after it.
