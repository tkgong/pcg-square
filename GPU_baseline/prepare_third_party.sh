#!/usr/bin/env bash
# Fetches the third-party sources the benches build against, at the pinned commits, so that the jobs need no network
# (run once on a node with internet access, e.g. the login node; nothing is compiled here):
#   GPU-DPF   (gpudpf/third_party/GPU-DPF,  ce23a06)   the GPU baseline's origin, utils.h is included
#   cheddar-fhe (cheddar/cheddar-fhe,       8df8b26)   the NTT kernels of the SM-only NTT baseline
#   GPU-NTT   (third_party/GPU-NTT,         95c739c)   merge NTT library (built in the job by setup_gpuntt.sh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
get() { # dir url commit
  if [ "$(git -C "$1" rev-parse HEAD 2>/dev/null | cut -c1-${#3})" != "$3" ]; then rm -rf "$1"; mkdir -p "$(dirname "$1")"; git clone -q "$2" "$1"; git -C "$1" checkout -q "$3"; fi
  echo "$(basename "$1"): $(git -C "$1" rev-parse HEAD)"; }
get "$HERE/gpudpf/third_party/GPU-DPF" https://github.com/facebookresearch/GPU-DPF.git ce23a06af884ee54300b5bc5fd5350e445f10b0b
get "$HERE/cheddar/cheddar-fhe" https://github.com/scale-snu/cheddar-fhe.git 8df8b26
get "$HERE/third_party/GPU-NTT" https://github.com/Alisah-Ozcan/GPU-NTT.git 95c739c48d11827277e132f5eec4d4e454d60835
echo THIRD_PARTY_READY
