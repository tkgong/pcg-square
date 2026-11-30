#!/bin/bash
# B200, one job: (1) the GPU baseline of the DPF stage (gpudpf, built on GPU-DPF), 25 suite cells; (2) the GPU-DPF-based
# baseline and the archived half-tree baseline over the same tree shapes (arity, leaf width), back to back; (3) the shapes
# the network cases pick, for both; (4) the comparison report and the end-to-end table.
#   sbatch GPU_baseline/job_gpudpf_baseline_b200.sbatch
# Deliverables: GPU_baseline/results_b200/{gpudpf_baseline_b200.csv,.out, gpudpf_radix_b200.csv, halftree_radix_b200.csv,
# baseline_compare_b200.txt} and this job's .out ("GATE=PASS" twice, "BASELINE_DONE", "SWEEP_DONE").
#SBATCH -p b200-batch
#SBATCH -N 1
#SBATCH --gres=gpu:b200:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 05:00:00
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
echo "################ 1. baseline ################"
./gpudpf/run_gpudpf_baseline.sh b200 0 || { echo "baseline step failed"; exit 1; }
echo "################ 2. both baselines over the tree shapes ################"
./gpudpf/run_radix_compare.sh b200 0 || { echo "shape sweep failed"; exit 1; }
echo "################ 3. network-chosen shapes ################"
SH="$(python3 "$ROOT/PIM/tools/contention/baseline_compare.py" b200 --plan)"; echo "shapes: $SH"
[ -n "$SH" ] && SHAPES="$SH" ./gpudpf/run_radix_compare.sh b200 0
echo "################ 4. report ################"
python3 "$ROOT/PIM/tools/contention/baseline_compare.py" b200 results_b200/baseline_compare_b200.txt || echo "report failed"
C="$ROOT/PIM/results/contention/final_window/cheddar"
python3 "$ROOT/PIM/tools/contention/aim_ext.py" $C/win28_aimext $C/win23_final,$C/win23_final_b200,$C/win27_tpc,$C/win27_tpc_b200 results_b200/aim_ext_gpudpf_b200host.txt 2>&1 | head -20 || echo "end-to-end table skipped on this host (it is recomputed from the csv after the job)"
echo "---- NODE-LEVEL co-tenancy AFTER ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
for f in gpudpf_baseline gpudpf_radix halftree_radix; do echo "$f: rows $(($(wc -l < results_b200/${f}_b200.csv) - 1))  OK $(grep -c ',OK$' results_b200/${f}_b200.csv)"; done
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
