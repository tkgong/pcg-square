#!/bin/bash
# The three GPU jobs (job_gpu_ntt, job_gpu_dpf, job_gpu_power) one after another on ONE GPU of a machine without Slurm:
# the NTT job first (step 6 of the DPF job reads its csv), then the DPF job, then the power job, so that no two of them
# ever share the GPU.  Nothing else may run on that GPU meanwhile.
#   bash GPU_baseline/prepare_third_party.sh                                               (once; needs network access)
#   TAG=pro6000 GPU=0 nohup bash GPU_baseline/run_gpu_jobs.sh > /dev/null 2>&1 &           (from the repository root)
#   GPU: the card's index in nvidia-smi (default 0); NVCC=/path/to/nvcc if nvcc is not on the PATH;
#   JOBS="ntt dpf power" (default) selects and orders the jobs; STEPS / SECS / BLOCKS / RUN_TIMEOUT pass through to them.
# Output: GPU_baseline/job_gpu_{ntt,dpf,power}_<stamp>.out (what Slurm would write) and GPU_baseline/run_gpu_jobs_<stamp>.log
# (one line per job start / end; ALL_JOBS_DONE at the end).
set -u
[ -d GPU_baseline/gpudpf ] || { echo "run from the repository root"; exit 1; }
: "${TAG:?set TAG, e.g. TAG=pro6000}"; export TAG CUDA_VISIBLE_DEVICES="${GPU:-0}"; unset SLURM_SUBMIT_DIR
ST=$(date +%Y%m%d_%H%M%S); LOG="GPU_baseline/run_gpu_jobs_$ST.log"
echo "$(date -Is) tag=$TAG gpu=$CUDA_VISIBLE_DEVICES jobs: ${JOBS:-ntt dpf power}  commit $(git rev-parse HEAD)" >> "$LOG"
for j in ${JOBS:-ntt dpf power}; do
  echo "$(date -Is) start $j -> GPU_baseline/job_gpu_${j}_$ST.out" >> "$LOG"
  bash "GPU_baseline/job_gpu_$j.sbatch" > "GPU_baseline/job_gpu_${j}_$ST.out" 2>&1; echo "$(date -Is) end $j exit=$?" >> "$LOG"
done
echo ALL_JOBS_DONE >> "$LOG"
