#!/bin/bash
# B200, one job: (1) the GPU baseline of the DPF stage (gpudpf: GPU-DPF's breadth-first expansion modified to compute
# the half-tree DPF of the CPU baseline), 25 suite cells, each followed by the archived half-tree bench on the same cell;
# (2) the roofline of the baseline's DPF stage: the GPU's measured memory and compute roofs and the kernel-only times of
# the baseline's kernel families; (3) the arity / wide-leaf variants of both over the same tree shapes, back to back;
# (4) the shapes the network cases pick, for both; (5) the comparison report.  Same inputs on the two sides;
# fingerprints must be equal.
#   sbatch GPU_baseline/job_gpudpf_baseline_b200.sbatch
# Deliverables: GPU_baseline/results_b200/{gpudpf_baseline_b200.csv,.out, halftree_ref_b200.csv,
# gpudpf_vs_halftree_b200.txt, gpudpf_roofs_b200.csv, gpudpf_roofline_b200.csv, .txt, .out, gpudpf_radix_b200.csv,
# halftree_radix_b200.csv, baseline_compare_b200.txt} and this job's .out ("GATE=PASS" twice, "BASELINE_DONE",
# "ROOFLINE_DONE", "SWEEP_DONE").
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
echo "################ 2. roofline of the baseline ################"
./gpudpf/run_roofline.sh b200 0 || echo "roofline step failed"
echo "################ 3. both baselines over the tree shapes ################"
./gpudpf/run_radix_compare.sh b200 0 || { echo "shape sweep failed"; exit 1; }
echo "################ 4. network-chosen shapes ################"
SH="$(python3 "$ROOT/PIM/tools/contention/baseline_compare.py" b200 --plan)"; echo "shapes: $SH"
[ -n "$SH" ] && SHAPES="$SH" ./gpudpf/run_radix_compare.sh b200 0
echo "################ 5. report ################"
python3 "$ROOT/PIM/tools/contention/baseline_compare.py" b200 results_b200/baseline_compare_b200.txt || echo "report failed"
for f in gpudpf_baseline gpudpf_radix halftree_radix; do echo "$f: rows $(($(wc -l < results_b200/${f}_b200.csv) - 1))  OK $(grep -c ',OK$' results_b200/${f}_b200.csv)  FP_MISMATCH $(grep -c FP_MISMATCH results_b200/${f}_b200.csv)"; done
echo "---- NODE-LEVEL co-tenancy AFTER ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
