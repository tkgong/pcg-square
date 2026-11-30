#!/bin/bash
# B200, one job: the GPU baseline of the DPF stage (gpudpf: GPU-DPF's breadth-first expansion modified to compute the
# half-tree DPF of the CPU baseline), 25 suite cells, each followed by the archived half-tree bench on the same cell
# (same inputs; fingerprints must be equal).
#   sbatch GPU_baseline/job_gpudpf_baseline_b200.sbatch
# Deliverables: GPU_baseline/results_b200/{gpudpf_baseline_b200.csv,.out, halftree_ref_b200.csv,
# gpudpf_vs_halftree_b200.txt} and this job's .out ("GATE=PASS", "BASELINE_DONE").
#SBATCH -p b200-batch
#SBATCH -N 1
#SBATCH --gres=gpu:b200:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -J pcg-gpudpf-baseline
#SBATCH -o GPU_baseline/job_gpudpf_baseline_%j.out
set -u
export PATH="$HOME/opt/cuda-13.0/bin:$PATH"
export NVCC="$HOME/opt/cuda-13.0/bin/nvcc"
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; HERE="$ROOT/GPU_baseline"; cd "$HERE"; T0=$(date +%s)
echo "job=${SLURM_JOB_ID:-} node=${SLURM_JOB_NODELIST:-}"; hostname; date -Is
echo "commit: $(git -C "$HERE" rev-parse HEAD)  branch: $(git -C "$HERE" rev-parse --abbrev-ref HEAD)"
echo "---- NODE-LEVEL co-tenancy BEFORE ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
./gpudpf/run_gpudpf_baseline.sh b200 0 || { echo "baseline step failed"; exit 1; }
echo "---- NODE-LEVEL co-tenancy AFTER ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
