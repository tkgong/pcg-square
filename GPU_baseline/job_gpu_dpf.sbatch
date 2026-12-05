#!/bin/bash
# One whole GPU (default: an A100), the DPF side of every experiment: (1) the GPU baseline of the DPF stage (gpudpf: GPU-DPF's
# breadth-first expansion modified to compute the half-tree DPF), every suite cell, each followed by the archived half-tree
# bench on the same cell; (2) the roofline of the baseline (measured memory and compute roofs, kernel-only times);
# (3) whether every compute unit is busy; (4) the kernels with the PRF at 2 .. 32 rounds (bound by memory or by computation);
# (5) the arity / wide-leaf variants of both baselines over the same tree shapes; (6) the shapes the network cases pick
# and the comparison report.  A cell or shape that does not fit the GPU's memory is recorded as OOM_SKIP.
#   bash GPU_baseline/prepare_third_party.sh                     (once, on a node with network access)
#   sbatch GPU_baseline/job_gpu_dpf.sbatch                       (from the repository root; -p / --gres / -t / TAG, NVCC or
#                                                                 CUDA_MODULE on the command line or in the environment)
#   Step 6 reads the NTT job's csv: submit this job with --dependency=afterany:<NTT job id>, or run step 6 later with
#   --export=ALL,STEPS=6 (STEPS: the steps to run, default "1 2 3 4 5 6").
# Deliverables: GPU_baseline/results_$TAG/{gpudpf_baseline_*, halftree_ref_*, gpudpf_vs_halftree_*, gpudpf_roofs_*,
# gpudpf_roofline_*, gpudpf_compute_*, gpudpf_rounds_*, gpudpf_radix_*, halftree_radix_*, baseline_compare_*} and this
# job's .out ("GATE=PASS" twice, BASELINE_DONE, ROOFLINE_DONE, COMPUTE_DONE, ROUNDS_DONE, SWEEP_DONE, "plan left: 0", DPF_JOB_DONE).
# Without Slurm: TAG=<tag> GPU=<index> bash GPU_baseline/run_gpu_jobs.sh runs the three jobs one after another on one GPU.
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -J pcg-gpu-dpf
#SBATCH -o GPU_baseline/job_gpu_dpf_%j.out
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
# STEPS: the steps to run (default all); a step that is not listed is skipped, the results already on disk stay
STEPS=" ${STEPS:-1 2 3 4 5 6} "; on() { case "$STEPS" in *" $1 "*) return 0;; esac; echo "(step $1 not in STEPS:$STEPS)"; return 1; }
echo "################ 1. baseline ################"
on 1 && { ./gpudpf/run_gpudpf_baseline.sh "$TAG" "$GI" || echo "baseline step failed"; }
echo "################ 2. roofline of the baseline ################"
on 2 && { ./gpudpf/run_roofline.sh "$TAG" "$GI" || echo "roofline step failed"; }
echo "################ 3. are all compute units busy ################"
on 3 && { ./gpudpf/run_compute_use.sh "$TAG" "$GI" || echo "compute-use step failed"; }
echo "################ 4. round-count sweep of the baseline's kernels ################"
on 4 && { ./gpudpf/run_rounds_sweep.sh "$TAG" "$GI" || echo "rounds step failed"; }
echo "################ 5. both baselines over the tree shapes ################"
on 5 && { ./gpudpf/run_radix_compare.sh "$TAG" "$GI" || echo "shape sweep failed"; }
echo "################ 6. network-chosen shapes, report ################"
# the network cases add the NTT time on the SMs to the DPF time: this step reads the NTT job's results_$TAG/cheddar_bigN_$TAG*.csv
PLAN="$ROOT/PIM/tools/contention/baseline_compare.py"; NTTROWS=$(cat "results_$TAG"/cheddar_bigN_${TAG}*.csv 2>/dev/null | grep -c ',0$' || true)
if ! on 6; then :
elif [ "${NTTROWS:-0}" -eq 0 ]; then echo "step 6 not run: no NTT timing in results_$TAG/cheddar_bigN_$TAG*.csv; run it after the NTT job (STEPS=6)"
else
echo "NTT rows with 0 mismatches: $NTTROWS"
for round in 1 2 3 4; do
  SH="$(python3 "$PLAN" "$TAG" --plan)" || { echo "plan failed"; break; }
  echo "round $round shapes ($(echo $SH | wc -w)): $SH"; [ -z "$SH" ] && break
  B=$(wc -l < "results_$TAG/gpudpf_radix_$TAG.csv")
  SHAPES="$SH" ./gpudpf/run_radix_compare.sh "$TAG" "$GI" || { echo "shape run failed"; break; }
  [ "$(wc -l < "results_$TAG/gpudpf_radix_$TAG.csv")" -eq "$B" ] && { echo "no new row in round $round"; break; }
done
echo "plan left: $(python3 "$PLAN" "$TAG" --plan | wc -w)"
python3 "$PLAN" "$TAG" "results_$TAG/baseline_compare_$TAG.txt" > /dev/null || echo "report failed"
fi
for f in gpudpf_baseline gpudpf_radix halftree_radix; do c="results_$TAG/${f}_$TAG.csv"; echo "$f: rows $(($(wc -l < "$c") - 1))  OK $(grep -c ',OK$' "$c")  FP_MISMATCH $(grep -c FP_MISMATCH "$c")  OOM_SKIP $(grep -c OOM_SKIP "$c")"; done
echo "---- co-tenancy AFTER ----"; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv; echo "loadavg: $(cat /proc/loadavg)"
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
echo DPF_JOB_DONE
