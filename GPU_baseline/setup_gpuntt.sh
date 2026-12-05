#!/usr/bin/env bash
# Builds the GPU-NTT library the NTT benches link against (libntt-1.0, headers GPUNTT-1.0): upstream at the commit used
# for every measurement of this repository + gpuntt_shift_guard.patch (128-bit shifts by >= 64 in the Barrett helpers,
# needed for the PCG's 62-bit prime), installed under PREFIX (default $HOME/.local).
#   NVCC=/path/to/nvcc ./setup_gpuntt.sh [PREFIX]        -> prints GPUNTT_INC and GPUNTT_LIB to export
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; PREFIX="${1:-$HOME/.local}"; COMMIT=95c739c48d11827277e132f5eec4d4e454d60835
SRC="${GPUNTT_SRC:-$HERE/third_party/GPU-NTT}"; NVCC="${NVCC:-$(command -v nvcc)}"
# the job's GPU only (one output line): with several GPUs visible, "nvidia-smi | head -1" can end with SIGPIPE, which under
# pipefail stops this script without a message (seen on a node that shows two cards), and the first card may be another model
GI="${CUDA_VISIBLE_DEVICES:-0}"; GI="${GI%%,*}"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$GI" | tr -d ' .')
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  mkdir -p "$(dirname "$SRC")"; rm -rf "$SRC"; git clone -q https://github.com/Alisah-Ozcan/GPU-NTT.git "$SRC"; git -C "$SRC" checkout -q "$COMMIT"
fi
git -C "$SRC" checkout -q -- . ; git -C "$SRC" apply "$HERE/gpuntt_shift_guard.patch"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES="$CAP" -DCMAKE_INSTALL_PREFIX="$PREFIX" > "$SRC/cmake.log" 2>&1 || { tail -20 "$SRC/cmake.log"; exit 1; }
cmake --build "$SRC/build" -j 8 > "$SRC/build.log" 2>&1 || { tail -30 "$SRC/build.log"; exit 1; }
cmake --install "$SRC/build" > "$SRC/install.log" 2>&1
LIB=$(dirname "$(find "$PREFIX" -maxdepth 2 -name 'libntt-1.0.*' | head -1)")
[ -d "$PREFIX/include/GPUNTT-1.0" ] && [ -n "$LIB" ] || { echo "GPU-NTT install not found under $PREFIX"; exit 1; }
echo "GPUNTT_INC=$PREFIX/include/GPUNTT-1.0"; echo "GPUNTT_LIB=$LIB"; echo GPUNTT_READY
