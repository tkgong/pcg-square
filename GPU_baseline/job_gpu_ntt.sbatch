#!/bin/bash
# One whole GPU (default: an A100), the NTT side of every experiment: (0) the GPU-NTT library (setup_gpuntt.sh, sources
# fetched beforehand by prepare_third_party.sh); (1) Cheddar's NTT, the four-step on Cheddar's kernels and GPU-NTT merge
# per negacyclic multiply at logN 20 .. 24, batch 4 / 16 / 64, configs swept, every product checked; (2) the PCG output
# pipelines on the SMs alone (ole, olep, olepb), same sweep, every output checked; (3) the pipelines whose transposes run
# on the DRU (tpc, tp) beside olepb; (4) the output pipeline timed beside the stream / row-burst / sleep-only aggressors
# (interference).  A size that does not fit the GPU's memory is reported and skipped.
#   sbatch GPU_baseline/job_gpu_ntt.sbatch                       (from the repository root, after prepare_third_party.sh)
#   --export=ALL,STEPS="1 4"  runs only those steps (step 1 keeps step 2's rows of the csv);  EXTRA_MODULES="cmake ..."
#   loads more modules (the GPU-NTT build needs cmake >= 3.26 on the PATH)
# Deliverables: GPU_baseline/results_$TAG/{cheddar_bigN_$TAG.csv, cheddar_bigN_$TAG.txt, cheddar_bigN_${TAG}_tpc.csv,
# cheddar_interfere_ole_$TAG.csv, cheddar_interfere_ole_$TAG.txt} and this job's .out (GPUNTT_READY, NTT_JOB_DONE).
# Without Slurm: TAG=<tag> GPU=<index> bash GPU_baseline/run_gpu_jobs.sh runs the three jobs one after another on one GPU.
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:a100:1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -J pcg-gpu-ntt
#SBATCH -o GPU_baseline/job_gpu_ntt_%j.out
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
export OUT="../results_$TAG" TAG GPUS="$GI" CUDA_VISIBLE_DEVICES="$GI"; cd cheddar
# STEPS: the steps to run (default all); a step that is not listed is skipped, the results already on disk stay
STEPS=" ${STEPS:-1 2 3 4} "; on() { case "$STEPS" in *" $1 "*) return 0;; esac; echo "(step $1 not in STEPS:$STEPS)"; return 1; }
echo "################ 1. NTT per multiply: Cheddar, four-step on Cheddar's kernels, merge ################"
on 1 && { LOGNS="20 21 22 23 24" ./run_cheddar_bigN.sh || echo "bigN step failed"; }
echo "################ 2. PCG output pipelines on the SMs alone ################"
on 2 && { LOGNS="20 21 22 23 24" DESIGNS=ole,olep,olepb ./run_cheddar_ole.sh || echo "ole step failed"; }
echo "################ 3. pipelines with the transposes on the DRU ################"
on 3 && { LOGNS="20 21 22 23 24" REGCAPS="0" DESIGNS=tpc,tp,olepb SUF=_tpc ./run_cheddar_ole.sh || echo "tpc step failed"; }
echo "################ 4. interference (needs step 2's rows) ################"
# aggressor sizes as on the L40S and the B200 (8 .. 64 thread blocks: larger ones leave the victim no SM); 10 minutes per run at most
on 4 && { LOGNS="20 21 22 23 24" BLOCKS="${BLOCKS:-8,16,32,48,64}" RUN_TIMEOUT="${RUN_TIMEOUT:-600}" ./run_cheddar_interfere_ole.sh || echo "interference step failed"; }
cd "$HERE"
for f in "cheddar_bigN_$TAG" "cheddar_bigN_${TAG}_tpc" "cheddar_interfere_ole_$TAG"; do c="results_$TAG/$f.csv"; [ -s "$c" ] && echo "$f: rows $(($(wc -l < "$c") - 1))  mismatch rows $(awk -F, 'NR==1{for(i=1;i<=NF;i++)if($i=="mismatches")m=i} NR>1&&m&&$m!="0"{n++} END{print n+0}' "$c")" || echo "$f: MISSING"; done
echo "---- co-tenancy AFTER ----"; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv; echo "loadavg: $(cat /proc/loadavg)"
T1=$(date +%s); echo "TOTAL WALL CLOCK: $((T1-T0)) s"
echo NTT_JOB_DONE
