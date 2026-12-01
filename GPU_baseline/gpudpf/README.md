# GPU baseline of the DPF stage: GPU-DPF, modified to compute the half-tree DPF

`dpf_breadth_first_halftree.cu` is GPU-DPF's breadth-first expansion (github.com/facebookresearch/GPU-DPF, Apache-2.0,
commit ce23a06af884ee54300b5bc5fd5350e445f10b0b: `dpf_gpu/dpf/dpf_breadth_first.cu`, `dpf_gpu/prf/prf.cu`, the
accumulate / tree sum of `dpf_gpu/dpf/dpf_hybrid.cu`), modified so that it computes what `CPU_baseline` and the archived
half-tree GPU baseline compute (the function the SPU runs), with their flow: the parties generate the keys while they
expand; per level the nodes are hashed once, the XOR of the hashes is exchanged, the children are formed from the
stored hashes and the codeword. The file header lists every modification:

1. PRF: `chacha20_12_gpu` -> `chacha8_gpu` (8 rounds, standard constants, key = seed || 0^128, counter, nonce; first
   128 bits of the block).
2. Level loop on the host (one exchange per level); GPU-DPF's level body split at the exchange into
   `dpf_breadth_first_level_hash_kernel` (hash, store, per-DPF XOR) and `dpf_breadth_first_level_kernel` (GPU-DPF's
   loop over the children: child = H(parent) ^ (odd child ? parent : 0) ^ (lsb(parent) ? CW : 0)).
3. Postamble = the PCG output layer (C = low64(H'(leaf)) mod P, tau = lsb; sums; exchange; accumulation into g).
4. `size_t` indices.
5. A DPF may be spread over several thread blocks (`blocks_per_dpf`; the bench uses up to 4096 / t^2). GPU-DPF gives a
   DPF one thread block, which fills the GPU with its batch of 512 DPFs; the PCG's batches have as few as 16 large DPFs
   (t = 4), and with one block each the (8,4) cells ran 3.6x slower than the half-tree baseline with most of the GPU
   idle (commit 92b4549).

Kept from GPU-DPF: 256-thread blocks scanning a level 256 nodes at a time, one child per thread and iteration, key
buffers of batch x num_entries keys, its 128-bit type (`dpf_gpu/utils.h`, included unmodified).

`gpudpf_baseline.cu` is the bench (`--c --t --logN --iters`, no other options): c^2 blocks of t^2 DPFs, one block
resident (batch = t^2), compute only. Its inputs and fingerprint are those of the archived half-tree bench, so equal
fingerprints mean bit-equal output polynomials.

    ./run_gpudpf_baseline.sh TAG [GPU]

fetches GPU-DPF, builds, runs the gate (the half-tree bench against the production kernels `common/dpf_gpu.cu`; this
baseline against the half-tree bench on six shapes), then measures the 25 suite cells, each followed by the archived
half-tree bench on the same cell: `../results_TAG/gpudpf_baseline_TAG.csv` (+ `.out`), `halftree_ref_TAG.csv`,
`gpudpf_vs_halftree_TAG.txt`.

`dpf_breadth_first_halftree_radix.cu` / `gpudpf_radix.cu`: the same kernels with a per-level arity m = 2^w (m - 1
hashed children = chunks of the node's ChaCha8 keystream, 4 per block, the last child their XOR with the node; hash once
and store, exchange, children from the stored hashes) and a leaf of width A (A field elements per leaf key), for the
comparison against the archived half-tree baseline's same variants (`--widths`, `--A`; the baseline program has no such
options). `./run_radix_compare.sh TAG [GPU]`: gate, then every cell x leaf width (1, 8, 16) x bottom arity (2, 4, 16),
each shape on both benches back to back (two-pass output layer on both), `../results_TAG/gpudpf_radix_TAG.csv`,
`halftree_radix_TAG.csv`; a row is OK only if the two fingerprints are equal. `PIM/tools/contention/baseline_compare.py
TAG` reports binary / same shape / best shape / with the network (serial and co-scheduled).

`gpudpf_roofline.cu`: the roofline of the baseline's DPF stage, everything measured on the GPU. Roofs: memory = the
largest bandwidth of a copy kernel, `cudaMemcpy` device to device, `cudaMemset` and a read-only kernel; compute = ChaCha8
blocks per second of the baseline's own PRF with no memory traffic (H, and H' + mod p). Points: the baseline's flow on
one block of t^2 DPFs with the GPU synchronised around every kernel, kernel-only time per kernel family (level hash,
level children, output sums, output scatter). `./run_roofline.sh TAG [GPU]`: roofs, then 2^28 leaves at tree depth
16 .. 24, 2^30 leaves at depth 18 .. 24 and one block of every (t, logN) of the suite; a point is OK only if its
fingerprint equals `gpudpf_baseline --c 1` on the same block. `../results_TAG/gpudpf_roofs_TAG.csv`,
`gpudpf_roofline_TAG.csv`, `gpudpf_roofline_TAG.txt` (`roofline_report.py TAG`: per stage G blocks/s, GB/s and the
share of its bound min(compute roof, memory roof x blocks per byte)).

The first GPU-DPF-based baseline (GPU-DPF's own additive construction: ChaCha 12 rounds, one call per child, 128-bit
add; a different function from the CPU baseline's and the SPU's) is in `../archive/gpudpf_additive`.
