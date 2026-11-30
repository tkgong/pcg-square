#!/usr/bin/env bash
# The GPU-DPF-based baseline and the archived half-tree baseline over the same tree shapes, back to back on one GPU:
# every suite cell x leaf width A x bottom arity 2^w (uniform, a fix-up level of the remaining bits on top) x output-layer
# mode (two-pass, single-hash); compute only, ITERS iterations, best iteration.  Gates first (both benches).
#   ./run_radix_compare.sh TAG [GPU]      -> ../results_TAG/gpudpf_radix_TAG.csv, ../results_TAG/halftree_radix_TAG.csv
#   SHAPES="c:t:logN:w;w;..:A ..." ./run_radix_compare.sh TAG [GPU]     only these shapes (appended; measured rows are skipped)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; TAG="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
CELLS="${CELLS:-8:4 4:16 8:8 2:64 2:128}"; LGS="${LGS:-20 21 22 23 24}"; AS="${AS:-1 8 16}"; WBS="${WBS:-1 2 4}"; ITERS="${ITERS:-5}"
COMMIT=ce23a06af884ee54300b5bc5fd5350e445f10b0b; TP="$HERE/third_party/GPU-DPF"
if [ "$(git -C "$TP" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  mkdir -p "$HERE/third_party"; [ -d "$TP" ] && mv "$TP" "$TP.old.$$"; git clone -q https://github.com/facebookresearch/GPU-DPF.git "$TP" && git -C "$TP" checkout -q "$COMMIT" || { echo "cannot fetch GPU-DPF"; exit 1; }
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1)
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; mkdir -p "$HERE/bin"; G="$HERE/bin/gpudpf_radix_sm_$CAP"; H="$HERE/bin/halftree_radix_sm_$CAP"; K="$HERE/bin/gpudpf_check_sm_$CAP"
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_radix.cu" -o "$G" 2> "$HERE/bin/gpudpf_radix.build.log" || { echo "BUILD FAILED: gpudpf_radix"; exit 1; }
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_check.cu" -o "$K" 2> "$HERE/bin/gpudpf_check.build.log" || { echo "BUILD FAILED: gpudpf_check"; exit 1; }
A="$ROOT/archive/halftree_baseline/code/radix/radix_bench.cu"
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$ROOT" "$A" "$ROOT/common/dpf_gpu.cu" "$ROOT/common/aes_gpu.cu" "$ROOT/common/leaf_convert_cuda.cu" -o "$H" 2> "$HERE/bin/halftree_radix.build.log" || { echo "BUILD FAILED: halftree radix_bench"; exit 1; }
OUT="$ROOT/results_$TAG"; mkdir -p "$OUT"; CG="$OUT/gpudpf_radix_$TAG.csv"; CH="$OUT/halftree_radix_$TAG.csv"
HDR="gpu,c,t,logN,widths,A,conv,levels,expand_ms,sums_ms,scatter_ms,total_ms,mean_total_ms,exchanges,cw_bytes,fingerprint,status"
[ -s "$CG" ] || echo "$HDR" > "$CG"; [ -s "$CH" ] || echo "$HDR" > "$CH"
if [ -z "${SHAPES:-}" ]; then
  bad=0; echo "== gates"
  "$K" | tail -1 | grep -q "GATE=PASS" || bad=$((bad + 1))
  for s in "1,1,1,1,1,1,1,1,1,1,1,1 1 1" "2,2,2,2,2,2 1 2" "1,2,3,4,2 1 1" "5,6,1 1 2" "4,4,1 8 1" "4,4,1 8 2" "2,2,2,2 16 1" "6,2 16 2"; do set -- $s
    "$G" --c 1 --t 4 --logN 13 --widths $1 --A $2 --conv $3 --iters 1 --check | grep '^CHECK' | grep -q "leaves vs CPU 0 bad | point function 0 bad | pipeline vs CPU 0 bad" || { echo "gpudpf_radix check failed: $s"; bad=$((bad + 1)); }
    "$H" --c 1 --t 4 --logN 13 --widths $1 --A $2 --conv $3 --iters 1 --check | grep '^CHECK' | grep -q ": 0 of" || { echo "halftree check failed: $s"; bad=$((bad + 1)); }
  done
  "$H" --c 2 --t 16 --logN 16 --iters 1 --ref | grep '^REF' | grep -q " 0 differences" || { echo "halftree ref failed"; bad=$((bad + 1)); }
  [ "$("$G" --c 2 --t 16 --logN 16 --iters 1 | grep -o 'fp=[0-9a-f]*')" = "$("$HERE/bin/gpudpf_baseline_sm_$CAP" --c 2 --t 16 --logN 16 --iters 1 | grep -o 'fp=[0-9a-f]*')" ] || { echo "gpudpf_radix (binary) != gpudpf_baseline fingerprint"; bad=$((bad + 1)); }
  [ $bad -eq 0 ] && echo "GATE=PASS" || { echo "GATE=FAIL ($bad)"; exit 1; }
fi
one() {  # c t logN widths(;) A
  for conv in 1 2; do for which in G H; do
    if [ $which = G ]; then BIN="$G"; CSV="$CG"; else BIN="$H"; CSV="$CH"; fi
    grep -qF ",$1,$2,$3,$4,$5,$conv," "$CSV" && continue
    r=$("$BIN" --c $1 --t $2 --logN $3 --widths "${4//;/,}" --A $5 --conv $conv --iters $ITERS 2>&1 | grep '^RESULT' | tail -1)
    f() { echo "$r" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
    echo "$GPU,$1,$2,$3,$4,$5,$conv,$(f levels),$(f expand),$(f sums),$(f scatter),$(f total),$(f mean_total),$(f exch),$(f cw_bytes),$(f fp),$(f STATUS)" >> "$CSV"
  done; done; }
if [ -n "${SHAPES:-}" ]; then for s in $SHAPES; do IFS=: read c t lg w A <<< "$s"; one $c $t $lg "$w" $A; done; echo SHAPES_DONE; exit 0; fi
for lg in $LGS; do for ct in $CELLS; do c=${ct%:*}; t=${ct#*:}; tl=0; while [ $((1 << tl)) -lt $t ]; do tl=$((tl + 1)); done; n=$((lg + 1 - tl))
  for A in $AS; do al=0; while [ $((1 << al)) -lt $A ]; do al=$((al + 1)); done; d=$((n - al))
    for wb in $WBS; do w=""; [ $((d % wb)) -ne 0 ] && w="$((d % wb))"; for ((i = 0; i < d / wb; i++)); do w="${w:+$w;}$wb"; done; one $c $t $lg "$w" $A; done
  done; done; done
echo SWEEP_DONE
