#!/usr/bin/env bash
# The GPU baseline of the DPF stage (gpudpf_baseline.cu, built on GPU-DPF): fetch GPU-DPF at the pinned commit, build,
# run the correctness gate, then every suite cell (compute only, 5 iterations, best iteration and mean).
#   ./run_gpudpf_baseline.sh TAG [GPU]        -> ../results_TAG/gpudpf_baseline_TAG.csv (+ .out)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; TAG="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
COMMIT=ce23a06af884ee54300b5bc5fd5350e445f10b0b; TP="$HERE/third_party/GPU-DPF"
if [ "$(git -C "$TP" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  mkdir -p "$HERE/third_party"; [ -d "$TP" ] && mv "$TP" "$TP.old.$$"; git clone -q https://github.com/facebookresearch/GPU-DPF.git "$TP" && git -C "$TP" checkout -q "$COMMIT" || { echo "cannot fetch GPU-DPF"; exit 1; }
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1)
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; mkdir -p "$HERE/bin"
for p in gpudpf_baseline gpudpf_check; do "$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/$p.cu" -o "$HERE/bin/${p}_sm_$CAP" 2> "$HERE/bin/$p.build.log" || { echo "BUILD FAILED: $p"; tail -5 "$HERE/bin/$p.build.log"; exit 1; }; done
OUT="$HERE/../results_$TAG"; mkdir -p "$OUT"; CSV="$OUT/gpudpf_baseline_$TAG.csv"; LOG="$OUT/gpudpf_baseline_$TAG.out"
{ echo "gpu: $GPU  arch sm_$CAP  GPU-DPF $COMMIT  repo $(git -C "$HERE" rev-parse HEAD 2>/dev/null)"; nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; } > "$LOG"
"$HERE/bin/gpudpf_check_sm_$CAP" | tee -a "$LOG"; grep -q "GATE=PASS" "$LOG" || { echo "gate failed, not measuring"; exit 1; }
echo "gpu,c,t,logN,n,instances_per_block,blocks,leaves,expand_ms,convert_ms,total_ms,mean_total_ms,ns_per_leaf,exchanges,exchange_bytes,fingerprint,status" > "$CSV"
for lg in 20 21 22 23 24; do for ct in 8:4 4:16 8:8 2:64 2:128; do c=${ct%:*}; t=${ct#*:}
  r=$("$HERE/bin/gpudpf_baseline_sm_$CAP" --c $c --t $t --logN $lg --iters 5 2>&1 | tee -a "$LOG" | grep '^RESULT' | tail -1)
  f() { echo "$r" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
  echo "$GPU,$c,$t,$lg,$(f n),$(f B),$(f blocks),$(f leaves),$(f expand),$(f convert),$(f total),$(f mean_total),$(f ns_per_leaf),$(f exch),$(f exch_bytes),$(f fp),$(f STATUS)" >> "$CSV"
done; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >> "$LOG"
echo "rows: $(($(wc -l < "$CSV") - 1))  OK: $(grep -c ',OK$' "$CSV")  not OK: $(grep -vc ',OK$' "$CSV" | awk '{print $1-1}')" | tee -a "$LOG"; echo BASELINE_DONE | tee -a "$LOG"
