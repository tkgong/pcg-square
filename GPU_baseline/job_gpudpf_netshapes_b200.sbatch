#!/bin/bash
# B200, follow-up of job_gpudpf_baseline_b200.sbatch (its steps 4 and 5): the tree shapes the network cases pick that the
# shape sweep did not measure, for the GPU baseline's variants and the archived half-tree baseline's, back to back, same
# inputs, equal fingerprints required; then the comparison report.  Rows are appended to the sweep's csvs (measured rows
# are skipped).  The plan is recomputed after each round until it is empty (at most 4 rounds).
#   sbatch GPU_baseline/job_gpudpf_netshapes_b200.sbatch
# Before that: the baseline's kernels with the PRF's round count changed (gpudpf/run_rounds_sweep.sh): does a kernel's time
# follow the PRF's work (bound by the computation) or not (bound by the memory).
# And: the device's SM count, the PRF's block rate against the number of thread blocks launched, and the baseline's kernels
# with more thread blocks per launch (gpudpf/run_compute_use.sh): whether every compute unit is busy.
# Deliverables: GPU_baseline/results_b200/{gpudpf_compute_b200.txt, .out, gpudpf_rounds_b200.csv, .txt, .out, gpudpf_radix_b200.csv,
# halftree_radix_b200.csv, baseline_compare_b200.txt} and this job's .out ("COMPUTE_DONE", "ROUNDS_DONE", "NETSHAPES_DONE", "plan left: 0").
#SBATCH -p b200-batch
#SBATCH -N 1
#SBATCH --gres=gpu:b200:1
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 02:00:00
#SBATCH -J pcg-gpudpf-netshapes
#SBATCH -o GPU_baseline/job_gpudpf_netshapes_%j.out
set -u
export PATH="$HOME/opt/cuda-13.0/bin:$PATH"
export NVCC="$HOME/opt/cuda-13.0/bin/nvcc"
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"; HERE="$ROOT/GPU_baseline"; cd "$HERE"; T0=$(date +%s)
echo "job=${SLURM_JOB_ID:-} node=${SLURM_JOB_NODELIST:-}"; hostname; date -Is
echo "commit: $(git -C "$HERE" rev-parse HEAD)  branch: $(git -C "$HERE" rev-parse --abbrev-ref HEAD)"
echo "---- NODE-LEVEL co-tenancy BEFORE ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "################ 0. are all compute units busy ################"
./gpudpf/run_compute_use.sh b200 0 || echo "compute-use step failed"
echo "################ 1. round-count sweep of the baseline's kernels ################"
./gpudpf/run_rounds_sweep.sh b200 0 || echo "rounds step failed"
echo "################ 2. network-chosen shapes ################"
PLAN="$ROOT/PIM/tools/contention/baseline_compare.py"
for round in 1 2 3 4; do
  SH="$(python3 "$PLAN" b200 --plan)" || { echo "plan failed"; exit 1; }
  echo "round $round shapes ($(echo $SH | wc -w)): $SH"; [ -z "$SH" ] && break
  B=$(wc -l < results_b200/gpudpf_radix_b200.csv)
  SHAPES="$SH" ./gpudpf/run_radix_compare.sh b200 0 || { echo "shape run failed"; exit 1; }
  [ "$(wc -l < results_b200/gpudpf_radix_b200.csv)" -eq "$B" ] && { echo "no new row in round $round"; break; }
done
echo "plan left: $(python3 "$PLAN" b200 --plan | wc -w)"
python3 "$PLAN" b200 results_b200/baseline_compare_b200.txt || echo "report failed"
for f in gpudpf_radix halftree_radix; do echo "$f: rows $(($(wc -l < results_b200/${f}_b200.csv) - 1))  OK $(grep -c ',OK$' results_b200/${f}_b200.csv)  FP_MISMATCH $(grep -c FP_MISMATCH results_b200/${f}_b200.csv)  OOM_SKIP $(grep -c OOM_SKIP results_b200/${f}_b200.csv)"; done
echo "---- NODE-LEVEL co-tenancy AFTER ----"; squeue -w "$(hostname -s)" -o "%.10i %.14u %.24j %.8T %.4C %b" 2>&1; echo "loadavg: $(cat /proc/loadavg)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"; echo NETSHAPES_DONE
