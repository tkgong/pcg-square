#!/usr/bin/env bash
# Is a kernel of the GPU baseline bound by the PRF's computation or by the memory?  The baseline's kernels unmodified,
# the same block and the same bytes, with the PRF's round count changed at build time (-DCHACHA_ROUNDS=R, R = 2 .. 32;
# 8 = the baseline).  A kernel bound by the memory keeps its time when the rounds change; a kernel bound by the
# computation follows the rounds.  One block of t^2 = 256 DPFs, 2^28 leaves (t = 16, logN = 23), kernel-only time, best
# of 5; the R = 8 row's fingerprint must equal gpudpf_baseline's.  Only R = 8 computes the PCG's function.
#   ./run_rounds_sweep.sh TAG [GPU]   -> ../results_TAG/gpudpf_rounds_TAG.csv, gpudpf_rounds_TAG.txt (+ .out)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; TAG="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
T="${T:-16}"; LG="${LG:-23}"; RS="${RS:-2 4 8 16 32}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1)
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; mkdir -p "$HERE/bin"; G="$HERE/bin/gpudpf_baseline_sm_$CAP"
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_baseline.cu" -o "$G" 2> "$HERE/bin/gpudpf_baseline.build.log" || { echo "BUILD FAILED: gpudpf_baseline"; exit 1; }
OUT="$ROOT/results_$TAG"; mkdir -p "$OUT"; CSV="$OUT/gpudpf_rounds_$TAG.csv"; LOG="$OUT/gpudpf_rounds_$TAG.out"
{ echo "gpu: $GPU  arch sm_$CAP  repo $(git -C "$HERE" rev-parse HEAD 2>/dev/null)"; nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; } > "$LOG"
echo "gpu,rounds,t,logN,leaves,nodes,g_elems,hash_ms,level_ms,sum_ms,scatter_ms,kernel_ms,prf_Gblocks_s,prf_modp_Gblocks_s,memory_GB_s,fingerprint,status" > "$CSV"
BASEFP=$("$G" --c 1 --t $T --logN $LG --iters 1 2>&1 | grep '^RESULT' | tail -1 | grep -oP '(?<= fp=)[0-9a-f]+')
for R in $RS; do
  B="$HERE/bin/gpudpf_roofline_r${R}_sm_$CAP"
  "$NVCC" -O3 -std=c++17 -arch=sm_$CAP -DCHACHA_ROUNDS=$R -I"$HERE" "$HERE/gpudpf_roofline.cu" -o "$B" 2> "$HERE/bin/gpudpf_roofline_r$R.build.log" || { echo "BUILD FAILED: rounds $R"; tail -8 "$HERE/bin/gpudpf_roofline_r$R.build.log"; exit 1; }
  ro=$("$B" --roofs --iters 5 2>&1 | tee -a "$LOG"); r=$("$B" --t $T --logN $LG --iters 5 2>&1 | tee -a "$LOG" | grep '^POINT' | tail -1)
  f() { echo "$r" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
  pk() { echo "$ro" | grep "name=$1 " | grep -oP '(?<=Gblocks_per_s=)[^ ]+'; }
  bw=$(echo "$ro" | grep 'kind=memory' | grep -oP '(?<=GB_per_s=)[^ ]+' | sort -g | tail -1)
  st=$(f STATUS); [ "$R" = 8 ] && [ "$(f fp)" != "$BASEFP" ] && st=FP_MISMATCH
  echo "$GPU,$R,$T,$LG,$(f leaves),$(f nodes),$(f g_elems),$(f hash_ms),$(f level_ms),$(f sum_ms),$(f scatter_ms),$(f kernel_ms),$(pk chacha8),$(pk chacha8_convert),$bw,$(f fp),$st" >> "$CSV"
done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv >> "$LOG"
python3 "$HERE/rounds_report.py" "$TAG" | tee "$OUT/gpudpf_rounds_$TAG.txt" | tee -a "$LOG"
echo "rounds rows: $(($(wc -l < "$CSV") - 1))  OK: $(grep -c ',OK$' "$CSV")  FP_MISMATCH: $(grep -c FP_MISMATCH "$CSV")" | tee -a "$LOG"; echo ROUNDS_DONE | tee -a "$LOG"
