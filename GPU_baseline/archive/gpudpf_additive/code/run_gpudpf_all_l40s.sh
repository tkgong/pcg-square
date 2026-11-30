#!/bin/bash
# L40S, one GPU: the same four steps as job_gpudpf_baseline_b200.sbatch.   ./run_gpudpf_all_l40s.sh GPU > results_l40s/gpudpf_all_l40s.out 2>&1
set -u
G="$1"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT/GPU_baseline"; T0=$(date +%s)
hostname; date -Is; echo "commit: $(git rev-parse HEAD)  gpu index $G"
smi() { nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv; }
smi
echo "################ 1. baseline ################"
./gpudpf/run_gpudpf_baseline.sh l40s $G || { echo "baseline step failed"; exit 1; }
smi
echo "################ 2. both baselines over the tree shapes ################"
./gpudpf/run_radix_compare.sh l40s $G || { echo "shape sweep failed"; exit 1; }
smi
echo "################ 3. network-chosen shapes ################"
SH="$(python3 "$ROOT/PIM/tools/contention/baseline_compare.py" l40s --plan)"; echo "shapes: $SH"
[ -n "$SH" ] && SHAPES="$SH" ./gpudpf/run_radix_compare.sh l40s $G
smi
echo "################ 4. report ################"
python3 "$ROOT/PIM/tools/contention/baseline_compare.py" l40s results_l40s/baseline_compare_l40s.txt || echo "report failed"
for f in gpudpf_baseline gpudpf_radix halftree_radix; do echo "$f: rows $(($(wc -l < results_l40s/${f}_l40s.csv) - 1))  OK $(grep -c ',OK$' results_l40s/${f}_l40s.csv)"; done
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"; echo ALL_DONE
