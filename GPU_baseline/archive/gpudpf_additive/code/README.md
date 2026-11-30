# GPU baseline of the DPF stage, built on GPU-DPF

This is the GPU baseline of the PCG's DPF stage, the starting point every PCG^2 result is compared against.
It replaced the half-tree baseline on 2026-11-29; that baseline and all its measurements are in
`../archive/halftree_baseline` (not used by any current result).

**From GPU-DPF** (github.com/facebookresearch/GPU-DPF, Apache-2.0, commit `ce23a06af884ee54300b5bc5fd5350e445f10b0b`;
fetched by `run_gpudpf_baseline.sh`, included unmodified):
- the PRF, `chacha20_12_gpu` (`dpf_gpu/prf/prf.cu`): one call per child, key = parent, position = child index,
  128 of the block's 512 bits used;
- the 128-bit GPU integer and its add (`dpf_gpu/utils.h`);
- the tree recurrence of `dpf_gpu/dpf/dpf_breadth_first.cu`:
  `k_child = PRF(k_parent, idx) + CW_{lsb(k_parent)}[level][idx]`, binary tree, breadth first.

**Added for the PCG** (`gpudpf_kernels.cuh`):
- level-synchronous kernels. GPU-DPF evaluates keys a client generated; the PCG's two parties generate them
  interactively, one codeword exchange per level over the whole level. Per level: PRF of the level, per-instance sums of
  the two child columns (each party's input to the exchange, 2 x 128 b per instance), codeword correction.
  GPU-DPF's memory-bounded depth-first traversal (`dpf_hybrid.cu`) therefore does not apply.
- the PCG output layer on the leaf keys: `C = low64(H'(leaf)) mod P`, `tau = lsb(leaf)`, per-instance sums, two Beaver
  opens, `y = C + (tau ? CW : 0)` scattered into the negacyclically folded polynomial (two passes).

**Bench** (`gpudpf_baseline.cu`): c^2 blocks of t^2 instances, 2N/t leaves each, one block resident at a time. Single
process, the peer's share of every exchange is zero, no network delay injected: the numbers are compute only. Options are
the workload only (`--c --t --logN --iters`); there are no variant switches.

**Correctness** (`gpudpf_check.cu`, run before every measurement): real keys from GPU-DPF's key generation for both
servers; every leaf equals GPU-DPF's `EvaluateFlat`; server 0 - server 1 is beta at alpha and 0 elsewhere; level sums and
the output layer equal a scalar CPU computation.

    ./run_gpudpf_baseline.sh l40s 0      # -> ../results_l40s/gpudpf_baseline_l40s.csv, .out

The NTT stage of the baseline is unchanged: the fastest measured SM-only pipeline per cell (`../cheddar`).

Readers: `PIM/tools/contention/e2e/lanes.py` (`gpu_rows`) takes the DPF lane of every analysis from
`results_<gpu>/gpudpf_baseline_<gpu>.csv`. A GPU without that file has no baseline.

## Comparison against the archived half-tree baseline

`gpudpf_radix.cu` is the same baseline with a per-level arity and a wide leaf (GPU-DPF's construction with m codewords per
level, as its own sqrt(N) scheme: one PRF call per child, m child-column sums per exchange); `--check` verifies it with
dealer keys for both servers (point function) and against the CPU. It is a variant bench for the comparison, not the
baseline. `run_radix_compare.sh TAG [GPU]` runs it and the archived half-tree bench
(`../archive/halftree_baseline/code/radix/radix_bench.cu`) over the same shapes back to back;
`PIM/tools/contention/baseline_compare.py TAG` reports binary, same-shape, best-shape and with-network (serial and
co-scheduled) ratios and counts every case where the GPU-DPF-based side is not slower.
`../job_gpudpf_baseline_b200.sbatch` runs everything on B200 (`aicr_prompt_gpudpf_baseline_b200.md`).
