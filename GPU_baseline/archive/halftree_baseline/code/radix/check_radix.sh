#!/usr/bin/env bash
# Correctness gates of radix_bench: (1) uniform widths, A = 1 against the production kernels (bit-exact g and sums),
# (2) mixed radix and wide leaf against the scalar CPU implementation.  Prints one line per case and GATE=PASS/FAIL.
#   ./check_radix.sh [GPU]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; export CUDA_VISIBLE_DEVICES="${1:-0}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .'); BIN="$HERE/bin/radix_bench_sm_$CAP"; mkdir -p "$HERE/bin"
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/radix/radix_bench.cu" "$HERE/common/dpf_gpu.cu" "$HERE/common/aes_gpu.cu" "$HERE/common/leaf_convert_cuda.cu" -o "$BIN" 2>/dev/null || { echo "BUILD FAILED"; exit 1; }
bad=0
ref() { r=$("$BIN" --c 2 --t 16 --logN $1 --widths "$2" --conv $3 --iters 1 --ref | grep '^REF'); echo "ref   logN=$1 widths=$2 conv=$3: $r"; echo "$r" | grep -q " 0 differences" || bad=$((bad + 1)); }
chk() { r=$("$BIN" --c 1 --t $1 --logN $2 --widths "$3" --A $4 --conv $5 --iters 1 --check | grep '^CHECK'); echo "check t=$1 logN=$2 widths=$3 A=$4 conv=$5: $r"; echo "$r" | grep -q ": 0 of" || bad=$((bad + 1)); }
ref 16 1,1,1,1,1,1,1,1,1,1,1,1,1 1; ref 16 1,1,1,1,1,1,1,1,1,1,1,1,1 2; ref 17 2,2,2,2,2,2,2 1; ref 18 3,3,3,3,3 1; ref 19 4,4,4,4 1; ref 19 4,4,4,4 2
for conv in 1 2; do
  chk 4 13 1,2,3,4,2 1 $conv; chk 4 13 5,6,1 1 $conv; chk 4 13 6,6 1 $conv; chk 4 13 2,4,4 4 $conv; chk 4 13 4,4,1 8 $conv
  chk 4 13 2,2,2,2 16 $conv; chk 4 13 6,2 16 $conv; chk 4 13 3,2,2,2,2 2 $conv; chk 16 15 5,3 16 $conv; chk 16 15 1,4,4 8 $conv
done
[ $bad -eq 0 ] && echo "GATE=PASS" || echo "GATE=FAIL ($bad cases)"
