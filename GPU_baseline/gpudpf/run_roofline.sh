#!/usr/bin/env bash
# Roofline of the GPU baseline's DPF stage on one GPU (gpudpf_roofline.cu): the GPU's measured memory and compute roofs,
# then kernel-only times per kernel family of the baseline, (1) one block of t^2 DPFs at constant 2^28 leaves with the
# tree depth n = 16, 18, 20, 22, 24, (2) the same at 2^30 leaves, n = 18, 20, 22, 24 (43 GB: OOM_SKIP on a smaller GPU)
# and (3) one block of every (t, logN) of the suite's cells.  Every point's fingerprint must equal gpudpf_baseline's on
# the same block (--c 1).
#   ./run_roofline.sh TAG [GPU]   -> ../results_TAG/gpudpf_roofs_TAG.csv, gpudpf_roofline_TAG.csv, gpudpf_roofline_TAG.txt (+ .out)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; TAG="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
COMMIT=ce23a06af884ee54300b5bc5fd5350e445f10b0b; TP="$HERE/third_party/GPU-DPF"
if [ "$(git -C "$TP" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  mkdir -p "$HERE/third_party"; [ -d "$TP" ] && mv "$TP" "$TP.old.$$"; git clone -q https://github.com/facebookresearch/GPU-DPF.git "$TP" && git -C "$TP" checkout -q "$COMMIT" || { echo "cannot fetch GPU-DPF"; exit 1; }
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1)
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; mkdir -p "$HERE/bin"; R="$HERE/bin/gpudpf_roofline_sm_$CAP"; G="$HERE/bin/gpudpf_baseline_sm_$CAP"
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_roofline.cu" -o "$R" 2> "$HERE/bin/gpudpf_roofline.build.log" || { echo "BUILD FAILED: gpudpf_roofline"; tail -5 "$HERE/bin/gpudpf_roofline.build.log"; exit 1; }
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_baseline.cu" -o "$G" 2> "$HERE/bin/gpudpf_baseline.build.log" || { echo "BUILD FAILED: gpudpf_baseline"; tail -5 "$HERE/bin/gpudpf_baseline.build.log"; exit 1; }
OUT="$ROOT/results_$TAG"; mkdir -p "$OUT"; RC="$OUT/gpudpf_roofs_$TAG.csv"; CSV="$OUT/gpudpf_roofline_$TAG.csv"; LOG="$OUT/gpudpf_roofline_$TAG.out"
{ echo "gpu: $GPU  arch sm_$CAP  GPU-DPF $COMMIT  repo $(git -C "$HERE" rev-parse HEAD 2>/dev/null)"; nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; } > "$LOG"
echo "gpu,kind,name,value,unit,ms" > "$RC"
"$R" --roofs --iters 10 2>&1 | tee -a "$LOG" | grep '^ROOF kind=\(memory\|compute\)' | while read -r l; do
  f() { echo "$l" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
  if [ "$(f kind)" = memory ]; then echo "$GPU,memory,$(f name),$(f GB_per_s),GB/s,$(f ms)"; else echo "$GPU,compute,$(f name),$(f Gblocks_per_s),Gblocks/s,$(f ms)"; fi
done >> "$RC"
echo "gpu,kind,t,logN,instances,n,leaves,nodes,g_elems,hash_ms,level_ms,sum_ms,scatter_ms,kernel_ms,wall_ms,fingerprint,status" > "$CSV"
point() {   # kind t logN
  r=$("$R" --t $2 --logN $3 --iters 5 2>&1 | tee -a "$LOG" | grep '^POINT' | tail -1)
  f() { echo "$r" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
  st=$(f STATUS)
  if [ "$st" = OK ]; then b=$("$G" --c 1 --t $2 --logN $3 --iters 1 2>&1 | grep '^RESULT' | tail -1 | grep -oP '(?<= fp=)[0-9a-f]+'); [ "$b" = "$(f fp)" ] || st=FP_MISMATCH; fi
  echo "$GPU,$1,$2,$3,$(f B),$(f n),$(f leaves),$(f nodes),$(f g_elems),$(f hash_ms),$(f level_ms),$(f sum_ms),$(f scatter_ms),$(f kernel_ms),$(f wall_ms),$(f fp),$st" >> "$CSV"
}
for s in "64 21" "32 22" "16 23" "8 24" "4 25"; do point const_leaves $s; done
for s in "64 23" "32 24" "16 25" "8 26"; do point const_leaves_2p30 $s; done
for lg in 20 21 22 23 24; do for t in 4 8 16 64 128; do point suite $t $lg; done; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >> "$LOG"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv >> "$LOG"
python3 "$HERE/roofline_report.py" "$TAG" | tee "$OUT/gpudpf_roofline_$TAG.txt" | tee -a "$LOG"
echo "roofs: $(($(wc -l < "$RC") - 1))  points: $(($(wc -l < "$CSV") - 1))  OK: $(grep -c ',OK$' "$CSV")  FP_MISMATCH: $(grep -c FP_MISMATCH "$CSV")  OOM_SKIP: $(grep -c OOM_SKIP "$CSV")" | tee -a "$LOG"; echo ROOFLINE_DONE | tee -a "$LOG"
