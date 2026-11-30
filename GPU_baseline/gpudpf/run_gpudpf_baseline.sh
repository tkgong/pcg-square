#!/usr/bin/env bash
# The GPU baseline of the DPF stage (gpudpf_baseline.cu: GPU-DPF's breadth-first expansion modified to compute the
# half-tree DPF of CPU_baseline): fetch GPU-DPF at the pinned commit (its dpf_gpu/utils.h is included), build, gate,
# then every suite cell (compute only, 5 iterations, best iteration and mean).  Each cell is followed by the archived
# half-tree bench on the same cell (same inputs): its time, and its fingerprint must equal the baseline's.
#   ./run_gpudpf_baseline.sh TAG [GPU]   -> ../results_TAG/gpudpf_baseline_TAG.csv (+ .out), halftree_ref_TAG.csv,
#                                           gpudpf_vs_halftree_TAG.txt
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; TAG="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
COMMIT=ce23a06af884ee54300b5bc5fd5350e445f10b0b; TP="$HERE/third_party/GPU-DPF"
if [ "$(git -C "$TP" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  mkdir -p "$HERE/third_party"; [ -d "$TP" ] && mv "$TP" "$TP.old.$$"; git clone -q https://github.com/facebookresearch/GPU-DPF.git "$TP" && git -C "$TP" checkout -q "$COMMIT" || { echo "cannot fetch GPU-DPF"; exit 1; }
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1)
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; mkdir -p "$HERE/bin"; G="$HERE/bin/gpudpf_baseline_sm_$CAP"; H="$HERE/bin/halftree_radix_sm_$CAP"
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_baseline.cu" -o "$G" 2> "$HERE/bin/gpudpf_baseline.build.log" || { echo "BUILD FAILED: gpudpf_baseline"; tail -5 "$HERE/bin/gpudpf_baseline.build.log"; exit 1; }
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$ROOT" "$ROOT/archive/halftree_baseline/code/radix/radix_bench.cu" "$ROOT/common/dpf_gpu.cu" "$ROOT/common/aes_gpu.cu" "$ROOT/common/leaf_convert_cuda.cu" -o "$H" 2> "$HERE/bin/halftree_radix.build.log" || { echo "BUILD FAILED: halftree radix_bench"; exit 1; }
OUT="$ROOT/results_$TAG"; mkdir -p "$OUT"; CSV="$OUT/gpudpf_baseline_$TAG.csv"; REF="$OUT/halftree_ref_$TAG.csv"; LOG="$OUT/gpudpf_baseline_$TAG.out"
{ echo "gpu: $GPU  arch sm_$CAP  GPU-DPF $COMMIT  repo $(git -C "$HERE" rev-parse HEAD 2>/dev/null)"; nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; } > "$LOG"
fpof() { grep '^RESULT' | tail -1 | grep -oP '(?<= fp=)[0-9a-f]+'; }
# gate: the half-tree bench against the production kernels (common/dpf_gpu.cu, the CPU baseline's GPU dispatch), then
# this baseline against the half-tree bench (bit-equal g) on five shapes
bad=0
"$H" --c 2 --t 16 --logN 16 --iters 1 --ref | tee -a "$LOG" | grep '^REF' | grep -q " 0 differences" || { echo "halftree ref failed" | tee -a "$LOG"; bad=$((bad + 1)); }
for s in "2 16 16" "4 16 18" "8 4 16" "2 64 17" "8 8 18" "2 128 18"; do set -- $s
  a=$("$G" --c $1 --t $2 --logN $3 --iters 1 | fpof); b=$("$H" --c $1 --t $2 --logN $3 --iters 1 | fpof)
  echo "gate c=$1 t=$2 logN=$3: gpudpf fp=$a halftree fp=$b" | tee -a "$LOG"; [ -n "$a" ] && [ "$a" = "$b" ] || bad=$((bad + 1))
done
[ $bad -eq 0 ] && echo "GATE=PASS" | tee -a "$LOG" || { echo "GATE=FAIL ($bad), not measuring" | tee -a "$LOG"; exit 1; }
echo "gpu,c,t,logN,n,instances_per_block,blocks,leaves,expand_ms,convert_ms,total_ms,mean_total_ms,ns_per_leaf,exchanges,exchange_bytes,fingerprint,status" > "$CSV"
echo "gpu,c,t,logN,expand_ms,convert_ms,total_ms,mean_total_ms,fingerprint,status" > "$REF"
for lg in 20 21 22 23 24; do for ct in 8:4 4:16 8:8 2:64 2:128; do c=${ct%:*}; t=${ct#*:}
  r=$("$G" --c $c --t $t --logN $lg --iters 5 2>&1 | tee -a "$LOG" | grep '^RESULT' | tail -1)
  h=$("$H" --c $c --t $t --logN $lg --iters 5 2>&1 | tee -a "$LOG" | grep '^RESULT' | tail -1)
  f() { echo "$r" | grep -oP "(?<= $1=)[^ ]+" | head -1; }; fh() { echo "$h" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
  st=$(f STATUS); [ "$st" = OK ] && [ "$(fh STATUS)" = OK ] && [ "$(f fp)" != "$(fh fp)" ] && st=FP_MISMATCH
  echo "$GPU,$c,$t,$lg,$(f n),$(f B),$(f blocks),$(f leaves),$(f expand),$(f convert),$(f total),$(f mean_total),$(f ns_per_leaf),$(f exch),$(f exch_bytes),$(f fp),$st" >> "$CSV"
  echo "$GPU,$c,$t,$lg,$(fh expand),$(awk -v a="$(fh sums)" -v b="$(fh scatter)" 'BEGIN{ if (a == "") print ""; else printf "%.4f", a + b }'),$(fh total),$(fh mean_total),$(fh fp),$(fh STATUS)" >> "$REF"
done; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >> "$LOG"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv >> "$LOG"
python3 "$HERE/compare_halftree.py" "$TAG" | tee "$OUT/gpudpf_vs_halftree_$TAG.txt" | tee -a "$LOG"
echo "rows: $(($(wc -l < "$CSV") - 1))  OK: $(grep -c ',OK$' "$CSV")  not OK: $(grep -vc ',OK$' "$CSV" | awk '{print $1-1}')" | tee -a "$LOG"; echo BASELINE_DONE | tee -a "$LOG"
