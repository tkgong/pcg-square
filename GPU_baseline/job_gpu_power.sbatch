#!/bin/bash
# One whole GPU (default: an A100): board power per phase for the system-energy estimate: idle (no process, CUDA context
# held), the DPF phase of the archived half-tree bench and of the current GPU baseline (gpudpf_baseline) per (c,t) at
# logN 22, the GPU-NTT merge multiply and the four-step SM lane at logN 20 / 22 / 24 x batch 4 / 16 / 64.  Every phase
# runs >= 10 s; nvidia-smi power samples every 100 ms and, where pynvml is installed, the NVML energy counter.
#   sbatch GPU_baseline/job_gpu_power.sbatch                     (from the repository root, after prepare_third_party.sh)
# Deliverables: GPU_baseline/results_$TAG/power/{power_trace.csv, phases.csv, gpu.txt, *.log} and this job's .out
# (GPUNTT_READY, "[done]", POWER_JOB_DONE).
# Without Slurm: TAG=<tag> GPU=<index> bash GPU_baseline/run_gpu_jobs.sh runs the three jobs one after another on one GPU.
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH -t 01:30:00
#SBATCH -J pcg-gpu-power
#SBATCH -o GPU_baseline/job_gpu_power_%j.out
set -u
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; HERE="$ROOT/GPU_baseline"; [ -d "$HERE/gpudpf" ] || { echo "submit from the repository root"; exit 1; }
cd "$HERE"; T0=$(date +%s); TAG="${TAG:-a100}"
# compiler: NVCC if exported, else the cluster's cuda module (CUDA_MODULE, default "cuda"), else nvcc on the PATH
if [ -z "${NVCC:-}" ]; then
  type module >/dev/null 2>&1 || { [ -f /etc/profile.d/modules.sh ] && . /etc/profile.d/modules.sh; } || true
  type module >/dev/null 2>&1 && module load "${CUDA_MODULE:-cuda}" 2>&1 | tail -2
  for m in ${EXTRA_MODULES:-}; do module load "$m" 2>&1 | tail -2; done      # e.g. EXTRA_MODULES=cmake
  NVCC="$(command -v nvcc || true)"
fi
[ -x "${NVCC:-}" ] || { echo "no nvcc: export NVCC=/path/to/nvcc or CUDA_MODULE=<module name>"; exit 1; }
export NVCC PATH="$(dirname "$NVCC"):$PATH"
GI="${CUDA_VISIBLE_DEVICES:-0}"; GI="${GI%%,*}"       # the one GPU of this job
export CUDA_DEVICE_ORDER=PCI_BUS_ID                  # CUDA numbers the GPUs as nvidia-smi does (a machine with several different cards)
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$GI" | head -1 | tr -d " ."); export ARCH="sm_$CAP"
echo "job=${SLURM_JOB_ID:-} node=${SLURM_JOB_NODELIST:-} tag=$TAG gpu_index=$GI arch=$ARCH"; hostname; date -Is
echo "commit: $(git -C "$HERE" rev-parse HEAD)  branch: $(git -C "$HERE" rev-parse --abbrev-ref HEAD)"; "$NVCC" --version | tail -2
echo "---- GPUs visible to the job / co-tenancy BEFORE ----"; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-} SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-}"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu,clocks.max.sm --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1 | head -30; echo "loadavg: $(cat /proc/loadavg)"
echo "################ 0. GPU-NTT library ################"
S=$(./setup_gpuntt.sh "${GPUNTT_PREFIX:-$HERE/third_party/gpuntt_install}") || { echo "$S"; echo "GPU-NTT build failed"; exit 1; }
echo "$S"; export GPUNTT_INC=$(echo "$S" | grep '^GPUNTT_INC=' | cut -d= -f2) GPUNTT_LIB=$(echo "$S" | grep '^GPUNTT_LIB=' | cut -d= -f2)
python3 -c "import pynvml" 2>/dev/null && echo "pynvml present" || echo "no pynvml: the NVML energy counter column will be NA, the nvidia-smi power trace is still recorded"
echo "################ 1. power per phase ################"
GPU="$GI" SECS="${SECS:-10}" TAG="$TAG" OUT="$HERE/results_$TAG/power" ./run_power.sh; RC=$?; echo "runner exit=$RC"
[ "$RC" -eq 0 ] && [ -s "results_$TAG/power/phases.csv" ] || { echo "power step failed"; exit 1; }
echo "phases: $(($(wc -l < "results_$TAG/power/phases.csv") - 1))  failed: $(grep -l FAILED results_$TAG/power/*.log 2>/dev/null | wc -l)  power samples: $(($(wc -l < "results_$TAG/power/power_trace.csv") - 1))"
cat "results_$TAG/power/gpu.txt"; cat "results_$TAG/power/phases.csv"
echo "---- co-tenancy AFTER ----"; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv; echo "loadavg: $(cat /proc/loadavg)"
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
echo POWER_JOB_DONE
