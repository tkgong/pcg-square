// Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
//
// Arity / wide-leaf variants of dpf_breadth_first_halftree.cu (GPU-DPF's breadth-first expansion modified to compute
// the half-tree DPF; see that file for the origin and the list of modifications).  Same kernels with:
//   * a level of arity m = 2^w (w <= 6): the m - 1 hashed children of a node are the 128-bit chunks of the ChaCha8
//     keystream keyed by the node (4 per block, block counter = chunk / 4), the last child is the XOR of them and the
//     node (CPU_baseline/half_tree_dpf/tree_prg.h, ChaCha8TreePRG); m - 1 codewords per level, the last child takes
//     their XOR.  Flow as in the binary kernels: hash once and store, exchange the per-DPF XOR of each chunk column,
//     children from the stored hashes (GPU-DPF's loop, one child per thread and iteration).
//   * a leaf of width A: each leaf key gives A field elements, element j = 64-bit word j of the H' keystream
//     (8 per block) mod P; A correction words per DPF.
// m = 2 on every level and A = 1 is dpf_breadth_first_halftree.cu.

#include "dpf_breadth_first_halftree.cu"

// chacha8_gpu of dpf_breadth_first_halftree.cu, returning the whole block
__host__ __device__ void chacha8_block_gpu(uint128_t_gpu seed, uint32_t pos, uint64_t nonce, uint32_t out[16])
{

  // Set up initial state
  uint32_t in[16] = {0};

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
  // 4 loops × 2 rounds/loop = 8 rounds
  for (i = 0; i < 8; i += 2) {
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
}

// One level of arity n_hashed + 1, before the exchange: the n_hashed hashed children of each of the `end` nodes of
// the level, stored in hashes[node * n_hashed + k], and the XOR of each column k per thread block in
// out[(dpf * blocks_per_dpf + part) * n_hashed + k].  hash_entries = hash slots per DPF.
template <int MAX_HASHED>
__global__ void dpf_breadth_first_level_hash_kernel_radix(uint128_t_gpu *out,
							  uint128_t_gpu *key_read,
							  uint128_t_gpu *hashes,
							  int end, int n_hashed,
							  size_t num_entries, size_t hash_entries, int blocks_per_dpf) {

  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  uint128_t_gpu per_thread_accumulate[MAX_HASHED] = {0};

  // Inner loop scans the current level of the tree (in parallel batches)
  for (int j = part_idx*parallel_work_per_threadblock_per_dpf; j < end; j += blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = j + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < end) {
      uint128_t_gpu key = key_read[expansion_idx + (size_t)(block_idx+batch_idx)*num_entries];
      uint128_t_gpu *dst = &hashes[(size_t)expansion_idx*n_hashed + (size_t)(block_idx+batch_idx)*hash_entries];
      for (int pos = 0; pos*4 < n_hashed; pos++) {
	uint32_t block[16];
	chacha8_block_gpu(key, pos, 0, block);
	for (int chunk = 0; chunk < 4 && pos*4+chunk < n_hashed; chunk++) {
	  uint128_t_gpu value;
	  value.x = block[chunk*4+0];
	  value.y = block[chunk*4+1];
	  value.z = block[chunk*4+2];
	  value.w = block[chunk*4+3];
	  dst[pos*4+chunk] = value;
	  per_thread_accumulate[pos*4+chunk] = xor_uint128(value, per_thread_accumulate[pos*4+chunk]);
	}
      }
    }
  }

  // Accumulate
  __shared__ uint128_t_gpu shared_accumulates[DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK];
  for (int element = 0; element < n_hashed; element++) {

    // Write to shared memory
    shared_accumulates[thread_idx] = per_thread_accumulate[element];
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
      out[(size_t)blockIdx.x*n_hashed + element] = shared_accumulates[0];
    }
    __syncthreads();
  }
}

// One level of arity m, after the exchange: `end` children written to key_write from end/m parents in key_read and
// their stored hashes.  cw[dpf * m + i] = the codeword of child i (i = m - 1: the XOR of the others).
__global__ void dpf_breadth_first_level_kernel_radix(uint128_t_gpu *cw,
						     uint128_t_gpu *key_read,
						     uint128_t_gpu *hashes,
						     uint128_t_gpu *key_write,
						     int end, int m,
						     size_t num_entries, size_t hash_entries, int blocks_per_dpf) {

  // Computes one level of the DPF expansion in a breadth parallel way
  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  // This block handles DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK (= 1) DPF expansions
  int cw_start = block_idx*DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK;

  // Load cw to shared memory
  __shared__ uint128_t_gpu cw_shared[64];
  if (thread_idx < m) {
    cw_shared[thread_idx] = cw[(size_t)cw_start*m+thread_idx];
  }

  __syncthreads();

  // Recurrence relation for expanding the m-ary half-tree DPF.
  // k_1 = seed
  // k_i = H_{i % m}(k_{i//m}) ^ (k_{i//m} & 1 ? CW_{i % m} : 0)                          for i % m < m - 1
  // k_i = H_0(k_{i//m}) ^ ... ^ H_{m-2}(k_{i//m}) ^ k_{i//m} ^ (k_{i//m} & 1 ? CW_{m-1} : 0)  for i % m = m - 1
  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  // Inner loop scans the current level of the tree (in parallel batches)
  for (int j = part_idx*parallel_work_per_threadblock_per_dpf; j < end; j += blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = j + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < end) {
      int idx_into_codewords = expansion_idx % m;
      uint128_t_gpu key = key_read[(expansion_idx/m) + (size_t)(block_idx+batch_idx)*num_entries];
      uint128_t_gpu *src = &hashes[(size_t)(expansion_idx/m)*(m-1) + (size_t)(block_idx+batch_idx)*hash_entries];
      uint128_t_gpu value;
      if (idx_into_codewords < m-1) {
	value = src[idx_into_codewords];
      }
      else {
	value = key;
	for (int k = 0; k < m-1; k++) value = xor_uint128(value, src[k]);
      }
      if ((key.x & 1) != 0) value = xor_uint128(value, cw_shared[idx_into_codewords]);
      key_write[expansion_idx + (size_t)(block_idx+batch_idx)*num_entries] = value;
    }
  }
}

// Output layer: the A field elements of a leaf key
template <int A>
__host__ __device__ void pcg_convert_wide(uint128_t_gpu leaf, uint64_t C[A]) {
  for (int pos = 0; pos*8 < A; pos++) {
    uint32_t block[16];
    chacha8_block_gpu(leaf, pos, PCG_OUT_DOMAIN, block);
    for (int i = 0; i < 8 && pos*8+i < A; i++) {
      C[pos*8+i] = (((uint64_t)block[2*i+1] << 32) | (uint64_t)block[2*i]) % PCG_P;
    }
  }
}

// Output layer, pass 1: sums of C_j (mod P), j < A, and of tau over the leaf keys, per thread block:
// out[element * batch_size * blocks_per_dpf + dpf * blocks_per_dpf + part], element A = tau
template <int A>
__global__ void pcg_output_sum_kernel_wide(uint64_t *out,
					   uint128_t_gpu *key_read,
					   int batch_size, int num_entries_int, size_t num_entries, int blocks_per_dpf) {

  int thread_idx = threadIdx.x;
  int block_idx = blockIdx.x / blocks_per_dpf;   // the DPF(s) of this block
  int part_idx = blockIdx.x % blocks_per_dpf;    // its share of the level

  constexpr int parallel_work_per_threadblock_per_dpf = (DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK/DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK);

  uint64_t per_thread_accumulate[A+1] = {0};

  for (int i = part_idx*parallel_work_per_threadblock_per_dpf; i < num_entries_int; i+= blocks_per_dpf*parallel_work_per_threadblock_per_dpf) {
    int expansion_idx = i + (thread_idx % parallel_work_per_threadblock_per_dpf);
    int batch_idx = thread_idx / parallel_work_per_threadblock_per_dpf;

    if (expansion_idx < num_entries_int) {
      uint128_t_gpu dpf_output = key_read[expansion_idx + (size_t)(block_idx+batch_idx)*num_entries];
      uint64_t C[A];
      pcg_convert_wide<A>(dpf_output, C);
      for (int z = 0; z < A; z++) {
	per_thread_accumulate[z] = pcg_add_mod(per_thread_accumulate[z], C[z]);
      }
      per_thread_accumulate[A] += dpf_output.x & 1;
    }
  }

  // Accumulate
  __shared__ uint64_t shared_accumulates[DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK];
  for (int element = 0; element < A+1; element++) {

    // Write to shared memory
    shared_accumulates[thread_idx] = per_thread_accumulate[element];
    __syncthreads();

    // Tree sum
    for (int neighbor = 1; neighbor < DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK; neighbor*=2) {
      if (thread_idx % (neighbor*2) == 0 && thread_idx+neighbor < DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK) {
	shared_accumulates[thread_idx] = element < A ?
	  pcg_add_mod(shared_accumulates[thread_idx], shared_accumulates[thread_idx+neighbor]) :
	  shared_accumulates[thread_idx] + shared_accumulates[thread_idx+neighbor];
      }
      __syncthreads();
    }

    if (thread_idx == 0) {
      out[blockIdx.x + (size_t)batch_size*blocks_per_dpf*element] = shared_accumulates[0];
    }
    __syncthreads();
  }
}

// Output layer, pass 2: y_j = C_j + (tau ? CW[dpf * A + j] : 0), accumulated (mod P) into g at the DPF's offset,
// X^N = -1.  DPF b = (i, j) of the t x t instances of a block starts at (i + j) * num_entries * A / 2.
template <int A>
__global__ void pcg_output_scatter_kernel_wide(uint64_t *g, uint64_t *cw,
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
      uint64_t C[A];
      pcg_convert_wide<A>(dpf_output, C);

      for (int z = 0; z < A; z++) {
	uint64_t y = C[z];
	if ((dpf_output.x & 1) != 0) y = pcg_add_mod(y, cw[(size_t)dpf*A + z]);
	if (y == 0) continue;

	size_t pos = (size_t)(dpf / t + dpf % t) * ((num_entries * A) >> 1) + (size_t)expansion_idx*A + z;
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
}
