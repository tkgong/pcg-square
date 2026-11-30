Repository: <REPO URL>, branch `contention-cosim`, commit `<HASH>` (check it out exactly; do not modify any source).

Goal: measure, on one B200, the GPU baseline's DPF over tree shapes (per-level arity and leaf width), exactly as done on
L40S. Everything is scripted; run the job, do not re-implement anything, do not change shapes, cells or iteration counts.

Environment: the same as the earlier baseline jobs on this machine (CUDA 13.0 nvcc under `$HOME/opt/cuda-13.0`, python3).
No GPU-NTT or Cheddar dependency in this job.

Run from the repository root:

    sbatch GPU_baseline/job_radix_b200.sbatch

One GPU, about 1-2 h. The job runs three steps:

1. `radix/check_radix.sh`: correctness gates (uniform shapes bit-exact against the production kernels; mixed radix and
   wide leaf against a scalar CPU implementation). The log must contain `GATE=PASS`. If it says `GATE=FAIL`, stop and
   report the failing lines; do not continue.
2. `radix/run_radix_sweep.sh results_b200/radix_b200.csv 0`: every suite cell x leaf width (1, 4, 8, 16) x bottom arity
   (2, 4, 8, 16) x conversion mode (two-pass, single-hash), compute only (`PCG_RTT_US=0`), 5 iterations, best iteration.
   The log must contain `SWEEP_DONE`.
3. The network-chosen shapes (`radix_e2e.py --plan b200` prints them), appended to the same csv.

Checks before committing:
- `GATE=PASS` and `SWEEP_DONE` are in `GPU_baseline/job_radix_<jobid>.out`.
- The last lines of the log give `rows`, `OK`, `not OK`; report them. Rows with status `OOM_SKIP` are expected only if the
  GPU's memory was partly taken by another process; say so if that happened (the co-tenancy lines in the log show it).
- No other compute process on the same GPU during the run (the log's `nvidia-smi` and `squeue` lines); if there was one,
  say so.

Then commit `GPU_baseline/results_b200/radix_b200.csv` and `GPU_baseline/job_radix_<jobid>.out` on a branch
`b200-radix-<date>` and push it. Reply with: the commit hash, the job id, the GPU name and driver/CUDA versions from
`nvidia-smi`, the `rows / OK / not OK` line, and any step that exited non-zero (copy its stderr). Do not summarise or
round the numbers; do not fill in missing rows.
