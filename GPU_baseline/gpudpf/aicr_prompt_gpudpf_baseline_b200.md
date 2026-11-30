Repository: <REPO URL>, branch `contention-cosim`, commit `<HASH>` (check it out exactly; do not modify any source).

Goal: measure, on one B200, the GPU baseline of the PCG's DPF stage (`GPU_baseline/gpudpf`, built on GPU-DPF), exactly as
done on L40S. Everything is scripted; run the job, do not re-implement anything, do not change cells or iteration counts.

Environment: CUDA 13.0 nvcc under `$HOME/opt/cuda-13.0` (as the earlier baseline jobs on this machine), git with access
to github.com (the script fetches github.com/facebookresearch/GPU-DPF at commit
ce23a06af884ee54300b5bc5fd5350e445f10b0b into `GPU_baseline/gpudpf/third_party`). No GPU-NTT or Cheddar dependency.

Run from the repository root:

    sbatch GPU_baseline/job_gpudpf_baseline_b200.sbatch

One GPU, about 10 minutes. The job builds two programs, runs the correctness gate (`gpudpf_check`: real GPU-DPF keys,
every leaf against GPU-DPF's own CPU evaluation), and then times the 25 suite cells (5 iterations each).

Checks before committing:
- `GATE=PASS` and `BASELINE_DONE` are in `GPU_baseline/job_gpudpf_baseline_<jobid>.out`. If the gate fails or the build
  fails, stop and report the lines; do not continue.
- The line `rows: 25  OK: ..  not OK: ..`; report it. `OOM_SKIP` rows are expected only if another process held memory
  on the GPU; say so if that happened (the log lists the GPU's compute processes).
- No other compute process on the same GPU during the run; if there was one, say so.

Then commit `GPU_baseline/results_b200/gpudpf_baseline_b200.csv`, `GPU_baseline/results_b200/gpudpf_baseline_b200.out`
and `GPU_baseline/job_gpudpf_baseline_<jobid>.out` on a branch `b200-gpudpf-baseline-<date>` and push it. Reply with: the
commit hash, the job id, the GPU name and driver/CUDA versions, the `rows / OK / not OK` line, and the csv verbatim. Do
not summarise or round the numbers; do not fill in missing rows.
