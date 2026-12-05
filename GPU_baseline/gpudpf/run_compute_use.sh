#!/usr/bin/env bash
# Does the GPU baseline use all of the GPU's compute units?  (1) the device's SM count and resident-thread capacity;
# (2) the baseline's PRF without memory traffic against the number of thread blocks launched: the block rate stops
# growing once every SM is occupied; (3) the baseline's kernels, unmodified, with 1024, 4096 (the baseline), 16384 and
# 65536 thread blocks per launch: if 4096 already occupies every SM, more thread blocks do not shorten any kernel.
# Fingerprints of (3) must equal gpudpf_baseline's.
#   ./run_compute_use.sh TAG [GPU]   -> ../results_TAG/gpudpf_compute_TAG.txt (+ .out)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; TAG="$1"; export CUDA_VISIBLE_DEVICES="${2:-0}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | head -1 | tr -d ' .')
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"; mkdir -p "$HERE/bin"; R="$HERE/bin/gpudpf_roofline_sm_$CAP"; G="$HERE/bin/gpudpf_baseline_sm_$CAP"
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_roofline.cu" -o "$R" 2> "$HERE/bin/gpudpf_roofline.build.log" || { echo "BUILD FAILED: gpudpf_roofline"; tail -8 "$HERE/bin/gpudpf_roofline.build.log"; exit 1; }
"$NVCC" -O3 -std=c++17 -arch=sm_$CAP -I"$HERE" "$HERE/gpudpf_baseline.cu" -o "$G" 2> "$HERE/bin/gpudpf_baseline.build.log" || { echo "BUILD FAILED: gpudpf_baseline"; exit 1; }
OUT="$ROOT/results_$TAG"; mkdir -p "$OUT"; TXT="$OUT/gpudpf_compute_$TAG.txt"; LOG="$OUT/gpudpf_compute_$TAG.out"
{ echo "repo $(git -C "$HERE" rev-parse HEAD 2>/dev/null)"; nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu,clocks.max.sm --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; } > "$LOG"
{ "$R" --compute --iters 5 2>&1
  bad=0
  for s in "16 23" "4 25" "64 21"; do set -- $s; b=$("$G" --c 1 --t $1 --logN $2 --iters 1 2>&1 | grep '^RESULT' | tail -1 | grep -oP '(?<= fp=)[0-9a-f]+')
    for tb in 1024 4096 16384 65536; do r=$("$R" --t $1 --logN $2 --iters 5 --target-blocks $tb 2>&1 | grep '^POINT' | tail -1)
      fp=$(echo "$r" | grep -oP '(?<= fp=)[0-9a-f]+'); [ "$fp" = "$b" ] && ok=fp_equal || { ok=FP_MISMATCH; bad=$((bad + 1)); }
      echo "TB $(echo "$r" | grep -oP '(t|logN|hash_ms|level_ms|sum_ms|scatter_ms|kernel_ms|tblocks)=[^ ]+' | tr '\n' ' ') $ok"; done; done
  echo "FP_MISMATCH: $bad"; echo COMPUTE_DONE; } 2>&1 | tee "$TXT" | tee -a "$LOG"
