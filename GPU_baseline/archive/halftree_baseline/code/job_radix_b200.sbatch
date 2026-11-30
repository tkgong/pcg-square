#!/bin/bash
# B200: GPU baseline DPF over tree shapes (per-level arity, wide leaf): correctness gates, the stage-1 sweep (every suite
# cell x leaf width x bottom arity x conversion mode, compute only), then the network-chosen shapes (stage 2).
#   sbatch GPU_baseline/job_radix_b200.sbatch
# Deliverables: GPU_baseline/results_b200/radix_b200.csv + this job's .out ("GATE=PASS" and "SWEEP_DONE" must appear).
#SBATCH -p b200-batch
#SBATCH -N 1
#SBATCH --gres=gpu:b200:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -J pcg-radix
#SBATCH -o GPU_baseline/job_radix_%j.out
set -u
export PATH="$HOME/opt/cuda-13.0/bin:$PATH"
export NVCC="$HOME/opt/cuda-13.0/bin/nvcc"
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; HERE="$ROOT/GPU_baseline"; cd "$HERE"; T0=$(date +%s)
echo "job=${SLURM_JOB_ID:-} node=${SLURM_JOB_NODELIST:-}"; hostname; date -Is
echo "commit: $(git -C "$HERE" rev-parse HEAD)  branch: $(git -C "$HERE" rev-parse --abbrev-ref HEAD)"
echo "---- NODE-LEVEL co-tenancy BEFORE ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
mkdir -p results_b200; OUT=results_b200/radix_b200.csv
echo "################ gates ################"; ./radix/check_radix.sh 0
echo "################ stage 1 ################"; ./radix/run_radix_sweep.sh $OUT 0
echo "################ stage 2 ################"
SH="$(python3 "$ROOT/PIM/tools/contention/radix_e2e.py" /dev/null --plan b200)"; echo "shapes: $SH"
[ -n "$SH" ] && SHAPES="$SH" ./radix/run_radix_sweep.sh $OUT 0
echo "---- NODE-LEVEL co-tenancy AFTER ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
echo "rows: $(($(wc -l < $OUT) - 1))  OK: $(grep -c ',OK$' $OUT)  not OK: $(grep -vc ',OK$' $OUT)"
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
