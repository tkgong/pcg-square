#!/bin/bash
# B200: the GPU baseline of the DPF stage (GPU_baseline/gpudpf, built on GPU-DPF): correctness gate, then every suite cell.
#   sbatch GPU_baseline/job_gpudpf_baseline_b200.sbatch
# Deliverables: GPU_baseline/results_b200/gpudpf_baseline_b200.csv, .out and this job's .out ("GATE=PASS", "BASELINE_DONE").
#SBATCH -p b200-batch
#SBATCH -N 1
#SBATCH --gres=gpu:b200:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 01:00:00
#SBATCH -J pcg-gpudpf-baseline
#SBATCH -o GPU_baseline/job_gpudpf_baseline_%j.out
set -u
export PATH="$HOME/opt/cuda-13.0/bin:$PATH"
export NVCC="$HOME/opt/cuda-13.0/bin/nvcc"
HERE="${SLURM_SUBMIT_DIR:-$PWD}/GPU_baseline"; cd "$HERE"; T0=$(date +%s)
echo "job=${SLURM_JOB_ID:-} node=${SLURM_JOB_NODELIST:-}"; hostname; date -Is
echo "commit: $(git -C "$HERE" rev-parse HEAD)  branch: $(git -C "$HERE" rev-parse --abbrev-ref HEAD)"
echo "---- NODE-LEVEL co-tenancy BEFORE ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
./gpudpf/run_gpudpf_baseline.sh b200 0; RC=$?
echo "---- NODE-LEVEL co-tenancy AFTER ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
T1=$(date +%s); echo "runner exit=$RC  TOTAL WALL CLOCK: $((T1-T0)) s"; exit $RC
