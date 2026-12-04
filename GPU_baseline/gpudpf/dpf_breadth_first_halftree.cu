// Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
//
// Derived from GPU-DPF (github.com/facebookresearch/GPU-DPF, Apache-2.0, commit
// ce23a06af884ee54300b5bc5fd5350e445f10b0b): dpf_gpu/prf/prf.cu (chacha20_12_gpu), dpf_gpu/dpf/dpf_breadth_first.cu
// (dpf_breadth_first_kernel) and the fused accumulate / tree sum of dpf_gpu/dpf/dpf_hybrid.cu.
// dpf_gpu/utils.h (uint128_t_gpu) is included unmodified.
//
// MODIFIED for the Ring-LPN PCG so that the kernels compute what CPU_baseline/half_tree_dpf and the archived half-tree
// GPU baseline compute (bit-exact with both), with the same flow: the two parties generate the keys while they expand
// the tree; per level each party hashes its nodes once, the parties exchange the XOR of the level's hashes, and the
// children are formed from the stored hashes and the level's codeword.
//   1. PRF.  chacha20_12_gpu -> chacha8_gpu: 8 rounds, the standard ChaCha constants, key = seed || 0^128, a 32-bit
//      block counter and a 64-bit nonce (CPU_baseline/chacha8.h); the result is the first 128 bits of the block.
//      H(k) = chacha8_gpu(k, 0, nonce 0).
//   2. The level loop is on the host (one exchange per level), GPU-DPF's level body is split at the exchange:
//      dpf_breadth_first_level_hash_kernel: H of every node of the level, stored (third buffer, DPF_BREADTH_PARALLEL_HASHES),
//        and the per-DPF XOR of them (GPU-DPF's accumulate + tree sum) = the party's codeword share;
//      dpf_breadth_first_level_kernel: GPU-DPF's loop over the children; half-tree recurrence
//        k_i = H(k_{i//2}) ^ (i % 2 ? k_{i//2} : 0) ^ (lsb(k_{i//2}) ? CW : 0), one codeword per level
//        (GPU-DPF: PRF(k_{i//2}, i % 2) + CW_{lsb}[i % 2], 128-bit add, keys given by the client).
//   3. Postamble.  GPU-DPF copies the leaves to the output buffer; here the PCG output layer runs on them:
//      C = low64(H'(leaf)) mod P with H' = chacha8_gpu(leaf, 0, output-domain nonce), tau = lsb(leaf); per-DPF sums
//      of C and tau (pcg_output_sum_kernel), the exchange, then y = C + (tau ? CW : 0) accumulated into the
//      negacyclically folded polynomial (pcg_output_scatter_kernel).
//   4. Indices into the key buffers are size_t (batch * num_entries reaches 2^30 here).
//   5. blocks_per_dpf: a DPF may be spread over several thread blocks (block `part` of a DPF takes every
//      blocks_per_dpf-th batch of DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK nodes of the level; partial sums per block).
//      GPU-DPF gives a DPF one thread block, which fills the GPU with its batch of 512 DPFs; the PCG's batches have
//      as few as 16 large DPFs (t = 4), which would leave most of the GPU idle.  blocks_per_dpf = 1 is GPU-DPF's layout.
// Unchanged from GPU-DPF: thread blocks of DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK threads scanning a level
// DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK nodes at a time, one child per thread and iteration; key buffers of
// batch * num_entries keys; its 128-bit type.

#include "third_party/GPU-DPF/dpf_gpu/utils.h"

// This is like batch size: a block expands _multiple_ dpfs
#define DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK 256
#define DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK 1

static const uint64_t PCG_P = 4611686018326724609ULL;          // 2^62 - 3 * 2^25 + 1
static const uint64_t PCG_OUT_DOMAIN = 0x6f75745f68617368ULL;  // "out_hash": nonce of the output-layer hash H'

// ChaCha20 Source: https://en.wikipedia.org/wiki/Salsa20
#define ROTL_CHA(a,b) (((a) << (b)) | ((a) >> (32 - (b))))
#define QR_CHA(a, b, c, d) (			\
	a += b,  d ^= a,  d = ROTL_CHA(d,16),	\
	c += d,  b ^= c,  b = ROTL_CHA(b,12),	\
	a += b,  d ^= a,  d = ROTL_CHA(d, 8),	\
	c += d,  b ^= c,  b = ROTL_CHA(b, 7))

#ifndef CHACHA_ROUNDS
#define CHACHA_ROUNDS 8
#endif
__host__ __device__ uint128_t_gpu chacha8_gpu(uint128_t_gpu seed, uint32_t pos, uint64_t nonce)
{

  // Set up initial state
  uint32_t in[16] = {0};
  uint32_t out[16] = {0};

  // Only use the lower half of 256-bit key
  in[4] = (seed.x) & 0xFFFFFFFF;
  in[5] = (seed.y) & 0xFFFFFFFF;
  in[6] = (seed.z) & 0xFFFFFFFF;
  in[7] = (seed.w) & 0xFFFFFFFF;

  // Set position in stream (pos actual value is 32-bit), and the nonce
  in[12] = (pos >> 0) & 0xFFFFFFFF;
  in[14] = (nonce >> 0) & 0xFFFFFFFF;
  in[15] = (nonce >> 32) & 0xFFFFFFFF;

  // Rest
  in[0] = 0x61707865;
  in[1] = 0x3320646e;
  in[2] = 0x79622d32;
  in[3] = 0x6b206574;

  int i;
  uint32_t x[16];

  for (i = 0; i < 16; ++i)
    x[i] = in[i];
  // 4 loops × 2 rounds/loop = 8 rounds (CHACHA_ROUNDS: only run_rounds_sweep.sh builds with another value)
  for (i = 0; i < CHACHA_ROUNDS; i += 2) {
    // Odd round
    QR_CHA(x[0], x[4], x[ 8], x[12]); // column 0
    QR_CHA(x[1], x[5], x[ 9], x[13]); // column 1
    QR_CHA(x[2], x[6], x[10], x[14]); // column 2
    QR_CHA(x[3], x[7], x[11], x[15]); // column 3
    // Even round
    QR_CHA(x[0], x[5], x[10], x[15]); // diagonal 1 (main diagonal)
    QR_CHA(x[1], x[6], x[11], x[12]); // diagonal 2
    QR_CHA(x[2], x[7], x[ 8], x[13]); // diagonal 3
    QR_CHA(x[3], x[4], x[ 9], x[14]); // diagonal 4
  }
  for (i = 0; i < 16; ++i)
    out[i] = x[i] + in[i];

  // Use first 128 bits of the block as result of PRF
  uint128_t_gpu result;
  result.x = out[0];
  result.y = out[1];
  result.z = out[2];
  result.w = out[3];
  return result;
}

__host__ __device__ uint128_t_gpu xor_uint128(uint128_t_gpu a, uint128_t_gpu b) {
  uint128_t_gpu res;
  res.x = a.x ^ b.x;
  res.y = a.y ^ b.y;
  res.z = a.z ^ b.z;
  res.w = a.w ^ b.w;
  return res;
}

// Output layer: C = low 64 bits of H'(leaf), reduced mod P
__host__ __device__ uint64_t pcg_convert(uint128_t_gpu leaf) {
  uint128_t_gpu h = chacha8_gpu(leaf, 0, PCG_OUT_DOMAIN);
  return (((uint64_t)h.y << 32) | (uint64_t)h.x) % PCG_P;
}

__host__ __device__ uint64_t pcg_add_mod(uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  return s >= PCG_P ? s - PCG_P : s;
}

uint128_t_gpu *DPF_BREADTH_PARALLEL_KEYS_1, *DPF_BREADTH_PARALLEL_KEYS_2, *DPF_BREADTH_PARALLEL_HASHES;

bool dpf_breadth_first_initialize(int batch_size, size_t num_entries) {
  return cudaMalloc(&DPF_BREADTH_PARALLEL_KEYS_1, sizeof(uint128_t_gpu)*batch_size*num_entries) == cudaSuccess &&
         cudaMalloc(&DPF_BREADTH_PARALLEL_KEYS_2, sizeof(uint128_t_gpu)*batch_size*num_entries) == cudaSuccess &&
         cudaMalloc(&DPF_BREADTH_PARALLEL_HASHES, sizeof(uint128_t_gpu)*batch_size*(num_entries/2)) == cudaSuccess;
}

// One level, before the exchange: H(k) of each of the `end` nodes k of the level in key_read, stored in hashes, and
// their XOR per thread block in out[dpf * blocks_per_dpf + part] (XOR over the parts = the party's share of the
// level's codeword).
__global__ void dpf_breadth_first_level_hash_kernel(uint128_t_gpu *out,
						    uint128_t_gpu *key_read,
						    uint128_t_gpu *hashes,
						    int end, size_t num_entries, int blocks_per_dpf) {

  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  uint128_t_gpu per_thread_accumulate = {0};

  // Inner loop scans the current level of the tree (in parallel batches)
  for (int j = part_idx*parallel_work_per_threadblock_per_dpf; j < end; j += blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = j + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < end) {
      uint128_t_gpu key = key_read[expansion_idx + (size_t)(block_idx+batch_idx)*num_entries];
      uint128_t_gpu value = chacha8_gpu(key, 0, 0);
      hashes[expansion_idx + (size_t)(block_idx+batch_idx)*(num_entries/2)] = value;
      per_thread_accumulate = xor_uint128(value, per_thread_accumulate);
    }
  }

  // Accumulate
  __shared__ uint128_t_gpu shared_accumulates[DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK];

  // Write to shared memory
  shared_accumulates[thread_idx] = per_thread_accumulate;
  __syncthreads();

  // Tree sum
  for (int neighbor = 1; neighbor < DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK; neighbor*=2) {
    if (thread_idx % (neighbor*2) == 0 && thread_idx+neighbor < DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK) {
      shared_accumulates[thread_idx] = xor_uint128(shared_accumulates[thread_idx],
						   shared_accumulates[thread_idx+neighbor]);
    }
    __syncthreads();
  }

  if (thread_idx == 0) {
    out[blockIdx.x] = shared_accumulates[0];
  }
}

// One level, after the exchange: `end` children written to key_write from end/2 parents in key_read and their stored
// hashes.  cw[dpf] = the level's codeword.
__global__ void dpf_breadth_first_level_kernel(uint128_t_gpu *cw,
					       uint128_t_gpu *key_read,
					       uint128_t_gpu *hashes,
					       uint128_t_gpu *key_write,
					       int end, size_t num_entries, int blocks_per_dpf) {

  // Computes one level of the DPF expansion in a breadth parallel way
  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  // This block handles DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK DPF expansions
  int cw_start = block_idx*DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK;

  // Load cw to shared memory
  __shared__ uint128_t_gpu cw_shared[DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK];
  if (thread_idx < DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK) {
    cw_shared[thread_idx] = cw[cw_start+thread_idx];
  }

  __syncthreads();

  // Recurrence relation for expanding the binary half-tree DPF.
  // Nodes numbered with following format:
  //      0
  //    /   \
  //   0     1
  //  / \   / \
  // 0   1 2   3
  //
  // Relation:
  // k_1 = seed
  // k_i = H(k_{i//2}) ^ (i % 2 ? k_{i//2} : 0) ^ (k_{i//2} & 1 ? CW : 0)
  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  // Inner loop scans the current level of the tree (in parallel batches)
  for (int j = part_idx*parallel_work_per_threadblock_per_dpf; j < end; j += blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = j + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < end) {
      int idx_into_codewords = expansion_idx % 2;
      uint128_t_gpu key = key_read[(expansion_idx/2) + (size_t)(block_idx+batch_idx)*num_entries];
      uint128_t_gpu value = hashes[(expansion_idx/2) + (size_t)(block_idx+batch_idx)*(num_entries/2)];
      if (idx_into_codewords == 1) value = xor_uint128(value, key);
      if ((key.x & 1) != 0) value = xor_uint128(value, cw_shared[batch_idx]);
      key_write[expansion_idx + (size_t)(block_idx+batch_idx)*num_entries] = value;
    }
  }
}

// Output layer, pass 1: sum of C (mod P) and of tau over the leaves, per thread block:
// out[dpf * blocks_per_dpf + part], out[batch_size * blocks_per_dpf + dpf * blocks_per_dpf + part]
__global__ void pcg_output_sum_kernel(uint64_t *out,
				      uint128_t_gpu *key_read,
				      int batch_size, int num_entries_int, size_t num_entries, int blocks_per_dpf) {

  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  uint64_t per_thread_accumulate[2] = {0};

  for (int i = part_idx*parallel_work_per_threadblock_per_dpf; i < num_entries_int; i+= blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = i + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < num_entries_int) {
      uint128_t_gpu dpf_output = key_read[expansion_idx + (size_t)(block_idx+batch_idx)*num_entries];
      per_thread_accumulate[0] = pcg_add_mod(per_thread_accumulate[0], pcg_convert(dpf_output));
      per_thread_accumulate[1] += dpf_output.x & 1;
    }
  }

  // Accumulate
  __shared__ uint64_t shared_accumulates[DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK];
  for (int element = 0; element < 2; element++) {

    // Write to shared memory
    shared_accumulates[thread_idx] = per_thread_accumulate[element];
    __syncthreads();

    // Tree sum
    for (int neighbor = 1; neighbor < DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK; neighbor*=2) {
      if (thread_idx % (neighbor*2) == 0 && thread_idx+neighbor < DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK) {
	shared_accumulates[thread_idx] = element == 0 ?
	  pcg_add_mod(shared_accumulates[thread_idx], shared_accumulates[thread_idx+neighbor]) :
	  shared_accumulates[thread_idx] + shared_accumulates[thread_idx+neighbor];
      }
      __syncthreads();
    }

    if (thread_idx == 0) {
      out[blockIdx.x + batch_size*blocks_per_dpf*element] = shared_accumulates[0];
    }
    __syncthreads();
  }
}

// Output layer, pass 2: y = C + (tau ? CW[dpf] : 0), accumulated (mod P) into g at the DPF's offset, X^N = -1.
// DPF b = (i, j) of the t x t instances of a block starts at (i + j) * num_entries / 2.
__global__ void pcg_output_scatter_kernel(uint64_t *g, uint64_t *cw,
					  uint128_t_gpu *key_read,
					  int t, int N, int num_entries_int, size_t num_entries, int blocks_per_dpf) {

  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  for (int i = part_idx*parallel_work_per_threadblock_per_dpf; i < num_entries_int; i+= blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = i + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < num_entries_int) {
      int dpf = block_idx+batch_idx;
      uint128_t_gpu dpf_output = key_read[expansion_idx + (size_t)dpf*num_entries];
      uint64_t y = pcg_convert(dpf_output);
      if ((dpf_output.x & 1) != 0) y = pcg_add_mod(y, cw[dpf]);
      if (y == 0) continue;

      size_t pos = (size_t)(dpf / t + dpf % t) * (num_entries >> 1) + expansion_idx;
      if (pos >= (size_t)N) {
	pos -= N;
	y = PCG_P - y;
      }

      // Modular accumulate (several DPFs of the block overlap in g)
      unsigned long long *a = reinterpret_cast<unsigned long long *>(&g[pos]);
      unsigned long long old = *a, assumed;
      do {
	assumed = old;
	old = atomicCAS(a, assumed, pcg_add_mod((uint64_t)assumed, y));
      } while (old != assumed);
    }
  }
}
