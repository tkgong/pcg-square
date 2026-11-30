#!/usr/bin/env bash
# GPU baseline DPF over tree shapes (radix_bench.cu): every suite cell x leaf width A x bottom arity 2^w (uniform, a fix-up
# level of the remaining bits on top) x conversion mode (two-pass, single-hash); PCG_RTT_US=0 (compute only), --iters 5,
# best iteration.  Extra shapes: SHAPES="c:t:logN:widths:A ..." (stage 2: the network-chosen shapes).
#   ./run_radix_sweep.sh OUT.csv [GPU] [CELLS="c:t ..."]      appends; rows already in OUT.csv are skipped
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
CELLS="${CELLS:-8:4 4:16 8:8 2:64 2:128}"; LGS="${LGS:-20 21 22 23 24}"; AS="${AS:-1 4 8 16}"; WBS="${WBS:-1 2 3 4}"; ITERS="${ITERS:-5}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); BIN="$HERE/bin/radix_bench_sm_$CAP"
[ -x "$BIN" ] || "${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/radix/radix_bench.cu" "$HERE/common/dpf_gpu.cu" "$HERE/common/aes_gpu.cu" "$HERE/common/leaf_convert_cuda.cu" -o "$BIN" 2>/dev/null
[ -s "$OUT" ] || echo "gpu,c,t,logN,widths,A,conv,levels,expand_ms,sums_ms,scatter_ms,total_ms,mean_total_ms,exchanges,cw_bytes,fingerprint,status" > "$OUT"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1)
one() {  # c t logN widths A
  for conv in 1 2; do
    grep -q "^[^,]*,$1,$2,$3,$4,$5,$conv," <(sed 's/;/_/g' "$OUT" | tr '_' ';') 2>/dev/null && continue
    r=$(PCG_RTT_US=0 "$BIN" --c $1 --t $2 --logN $3 --widths "${4//;/,}" --A $5 --conv $conv --iters $ITERS 2>&1 | grep '^RESULT' | tail -1)
    f() { echo "$r" | grep -oP "(?<= $1=)[^ ]+" | head -1; }
    echo "$GPU,$1,$2,$3,$4,$5,$conv,$(f levels),$(f expand),$(f sums),$(f scatter),$(f total),$(f mean_total),$(f exch),$(f cw_bytes),$(f fp),$(f STATUS)" >> "$OUT"
  done; }
if [ -n "${SHAPES:-}" ]; then for s in $SHAPES; do IFS=: read c t lg w A <<< "$s"; one $c $t $lg "$w" $A; done; exit 0; fi
for lg in $LGS; do for ct in $CELLS; do c=${ct%:*}; t=${ct#*:}; tl=0; while [ $((1 << tl)) -lt $t ]; do tl=$((tl + 1)); done; n=$((lg + 1 - tl))
  for A in $AS; do al=0; while [ $((1 << al)) -lt $A ]; do al=$((al + 1)); done; d=$((n - al))
    for wb in $WBS; do w=""; [ $((d % wb)) -ne 0 ] && w="$((d % wb))"; for ((i = 0; i < d / wb; i++)); do w="${w:+$w;}$wb"; done; one $c $t $lg "$w" $A; done
  done; done; done
echo SWEEP_DONE
