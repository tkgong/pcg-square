Repository: REPO_URL, branch `contention-cosim`, commit `COMMIT_HASH` (check it out exactly; do not modify any source).

Goal: on one B200, measure (1) the GPU baseline of the PCG's DPF stage (`GPU_baseline/gpudpf`, built on GPU-DPF), and
(2) that baseline and the archived half-tree baseline over the same tree shapes, back to back, so the two can be compared.
Everything is scripted; run the job, do not re-implement anything, do not change cells, shapes or iteration counts.

Environment: CUDA 13.0 nvcc under `$HOME/opt/cuda-13.0` (as the earlier baseline jobs on this machine), python3, git with
access to github.com (the scripts fetch github.com/facebookresearch/GPU-DPF at commit
ce23a06af884ee54300b5bc5fd5350e445f10b0b into `GPU_baseline/gpudpf/third_party`). No GPU-NTT or Cheddar dependency.

Run from the repository root:

    sbatch GPU_baseline/job_gpudpf_baseline_b200.sbatch

One GPU, 1-3 hours. Steps of the job:
1. `gpudpf/run_gpudpf_baseline.sh b200 0`: correctness gate (real GPU-DPF keys, every leaf against GPU-DPF's own CPU
   evaluation), then the 25 suite cells -> `results_b200/gpudpf_baseline_b200.csv`.
2. `gpudpf/run_radix_compare.sh b200 0`: gates of both benches, then every cell x leaf width (1, 8, 16) x bottom arity
   (2, 4, 16) x output-layer mode (2), each shape on the GPU-DPF-based bench and on the half-tree bench back to back ->
   `results_b200/gpudpf_radix_b200.csv`, `results_b200/halftree_radix_b200.csv`.
3. The shapes the network cases pick (`baseline_compare.py b200 --plan`), same two benches, appended to the same csvs.
4. `baseline_compare.py b200` -> `results_b200/baseline_compare_b200.txt` (also printed in the job log).

Checks before committing:
- The job log `GPU_baseline/job_gpudpf_baseline_<jobid>.out` contains `GATE=PASS` twice, `BASELINE_DONE` and `SWEEP_DONE`.
  If a gate or a build fails, stop and report the lines; do not continue and do not edit code to get past it.
- The last lines `gpudpf_baseline: rows .. OK ..`, `gpudpf_radix: ...`, `halftree_radix: ...`; report them. `OOM_SKIP`
  rows are expected only if another process held memory on the GPU; say so if that happened.
- No other compute process on the same GPU during the run (the log's `nvidia-smi` lines); if there was one, say so.
- If step 4's second command (the end-to-end table) prints a Python error on this host, that is acceptable; say so.

Then commit `GPU_baseline/results_b200/gpudpf_baseline_b200.csv`, `gpudpf_baseline_b200.out`, `gpudpf_radix_b200.csv`,
`halftree_radix_b200.csv`, `baseline_compare_b200.txt` and `GPU_baseline/job_gpudpf_baseline_<jobid>.out` on a branch
`b200-gpudpf-baseline-<date>` and push it. Reply with: the commit hash, the job id, the GPU name and driver/CUDA versions,
the three `rows .. OK ..` lines, and `baseline_compare_b200.txt` verbatim. Do not summarise or round the numbers; do not
fill in missing rows.
