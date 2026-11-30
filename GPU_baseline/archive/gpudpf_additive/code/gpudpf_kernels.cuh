// GPU baseline DPF for the Ring-LPN PCG, built on GPU-DPF (github.com/facebookresearch/GPU-DPF, Apache-2.0, commit
// ce23a06af884ee54300b5bc5fd5350e445f10b0b; Lam et al., "GPU-based Private Information Retrieval for On-Device Machine
// Learning Inference").  From GPU-DPF, included unmodified: its 128-bit GPU integer type and add (dpf_gpu/utils.h), its
// PRF (dpf_gpu/prf/prf.cu, chacha20_12_gpu: one call per child, key = parent, position = child index) and its tree
// recurrence (dpf_gpu/dpf/dpf_breadth_first.cu):
//        k_child = PRF(k_parent, idx) + CW_{lsb(k_parent)}[level][idx]      (128-bit add, binary tree, breadth first)
// Added for the PCG (GPU-DPF evaluates keys a client generated; the PCG's two parties generate them interactively):
//   * level-synchronous kernels: PRF of the whole level, the per-instance sums of the children (the parties' input to the
//     level's codeword exchange), the codeword correction after the exchange.  GPU-DPF's memory-bounded depth-first
//     traversal (dpf_hybrid.cu) does not apply: every level needs one exchange over the whole level.
//   * the PCG output layer on the leaf keys: C = low64(H'(leaf)) mod P, tau = lsb(leaf), per-instance sums, then
//     y = C + (tau ? CW : 0) scattered into the negacyclically folded polynomial (two passes; H' is ChaCha8 with the
//     output-domain nonce, the same output layer the SPU runs).
#ifndef GPUDPF_KERNELS_CUH
#define GPUDPF_KERNELS_CUH
#include "third_party/GPU-DPF/dpf_gpu/prf/prf.cu"      // brings dpf_gpu/utils.h and dpf_base/dpf.h

#define GD_TPB 128
static const uint64_t GD_P = 4611686018326724609ULL;           // 2^62 - 3 * 2^25 + 1
static const uint64_t GD_OUT_DOMAIN = 0x6f75745f68617368ULL;   // "out_hash": nonce of the output-layer hash

// PRF of one level: both children of every parent, written in breadth-first order; per-block partial sums of the two
// child columns.  One block lies inside one instance (bpi = max(1, sz / GD_TPB) blocks per instance).
__global__ void gd_prf_level(const uint128_t_gpu* __restrict__ cur, uint128_t_gpu* __restrict__ nxt, uint128_t_gpu* __restrict__ partials, int sz, int bpi, size_t Ds) {
  __shared__ uint128_t_gpu s0[GD_TPB], s1[GD_TPB];
  const int b = blockIdx.x / bpi, j = (blockIdx.x % bpi) * GD_TPB + threadIdx.x;
  uint128_t_gpu v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
  if (j < sz) {
    const uint128_t_gpu key = cur[(size_t)b * Ds + j];
    v0 = PRF<CHACHA20>(key, 0); v1 = PRF<CHACHA20>(key, 1);
    nxt[(size_t)b * Ds + 2 * (size_t)j] = v0; nxt[(size_t)b * Ds + 2 * (size_t)j + 1] = v1;
  }
  if (partials == nullptr) return;
  s0[threadIdx.x] = v0; s1[threadIdx.x] = v1; __syncthreads();
  for (unsigned off = GD_TPB >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) { s0[threadIdx.x] = add_uint128(s0[threadIdx.x], s0[threadIdx.x + off]); s1[threadIdx.x] = add_uint128(s1[threadIdx.x], s1[threadIdx.x + off]); }
    __syncthreads();
  }
  if (threadIdx.x == 0) { partials[2 * (size_t)blockIdx.x] = s0[0]; partials[2 * (size_t)blockIdx.x + 1] = s1[0]; }
}
// per-instance sums of the two child columns: sums[2 b + idx]
__global__ void gd_fold(const uint128_t_gpu* __restrict__ partials, uint128_t_gpu* __restrict__ sums, int bpi) {
  __shared__ uint128_t_gpu s0[GD_TPB], s1[GD_TPB];
  const int b = blockIdx.x; uint128_t_gpu a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
  for (int i = threadIdx.x; i < bpi; i += GD_TPB) { a0 = add_uint128(a0, partials[2 * ((size_t)b * bpi + i)]); a1 = add_uint128(a1, partials[2 * ((size_t)b * bpi + i) + 1]); }
  s0[threadIdx.x] = a0; s1[threadIdx.x] = a1; __syncthreads();
  for (unsigned off = GD_TPB >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) { s0[threadIdx.x] = add_uint128(s0[threadIdx.x], s0[threadIdx.x + off]); s1[threadIdx.x] = add_uint128(s1[threadIdx.x], s1[threadIdx.x + off]); }
    __syncthreads();
  }
  if (threadIdx.x == 0) { sums[2 * (size_t)b] = s0[0]; sums[2 * (size_t)b + 1] = s1[0]; }
}
// codeword correction of one level, in place: child += CW_{lsb(parent)}[idx];  cw[4 b + 2 sel + idx]
__global__ void gd_correct(const uint128_t_gpu* __restrict__ cur, uint128_t_gpu* __restrict__ nxt, const uint128_t_gpu* __restrict__ cw, int B, int sz, size_t Ds) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (idx >= (size_t)B * sz) return;
  const int b = (int)(idx / sz); const size_t j = idx % sz; const int sel = cur[(size_t)b * Ds + j].x & 1;
  uint128_t_gpu* d = &nxt[(size_t)b * Ds + 2 * j];
  d[0] = add_uint128(d[0], cw[4 * (size_t)b + 2 * sel]); d[1] = add_uint128(d[1], cw[4 * (size_t)b + 2 * sel + 1]);
}

// ---- PCG output layer ------------------------------------------------------------------------------------------------
#define GD_QR(a, b, c, d) a += b; d ^= a; d = (d << 16) | (d >> 16); c += d; b ^= c; b = (b << 12) | (b >> 20); \
                          a += b; d ^= a; d = (d << 8) | (d >> 24);  c += d; b ^= c; b = (b << 7) | (b >> 25);
// low 64 bits of the ChaCha8 block with key = leaf || 0^128, counter 0, nonce = GD_OUT_DOMAIN, reduced mod P
__host__ __device__ __forceinline__ uint64_t gd_out_c(uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3) {
  const uint32_t s0 = 0x61707865u, s1 = 0x3320646eu, s2 = 0x79622d32u, s3 = 0x6b206574u;
  uint32_t x0 = s0, x1 = s1, x2 = s2, x3 = s3, x4 = k0, x5 = k1, x6 = k2, x7 = k3, x8 = 0, x9 = 0, x10 = 0, x11 = 0, x12 = 0, x13 = 0,
           x14 = (uint32_t)GD_OUT_DOMAIN, x15 = (uint32_t)(GD_OUT_DOMAIN >> 32);
  for (int i = 0; i < 4; ++i) {
    GD_QR(x0, x4, x8, x12) GD_QR(x1, x5, x9, x13) GD_QR(x2, x6, x10, x14) GD_QR(x3, x7, x11, x15)
    GD_QR(x0, x5, x10, x15) GD_QR(x1, x6, x11, x12) GD_QR(x2, x7, x8, x13) GD_QR(x3, x4, x9, x14)
  }
  return ((uint64_t)(x0 + s0) | ((uint64_t)(x1 + s1) << 32)) % GD_P;
}
__host__ __device__ __forceinline__ uint64_t gd_madd(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= GD_P ? s - GD_P : s; }
// pass 1: per-instance sum of C (mod P) and of tau.  grid (nparts, B); partials[(lane * B + b) * nparts + block]
__global__ void gd_out_sum(const uint128_t_gpu* __restrict__ leaves, uint64_t* __restrict__ partials, size_t D, int nparts) {
  extern __shared__ uint64_t s[]; uint64_t* sc = s; uint64_t* st = s + blockDim.x;
  const int b = blockIdx.y; const size_t base = (size_t)b * D, stride = (size_t)gridDim.x * blockDim.x;
  uint64_t aC = 0, aT = 0;
  for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < D; d += stride) { const uint128_t_gpu l = leaves[base + d]; aC = gd_madd(aC, gd_out_c(l.x, l.y, l.z, l.w)); aT += l.x & 1; }
  sc[threadIdx.x] = aC; st[threadIdx.x] = aT; __syncthreads();
  for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) { sc[threadIdx.x] = gd_madd(sc[threadIdx.x], sc[threadIdx.x + off]); st[threadIdx.x] += st[threadIdx.x + off]; } __syncthreads(); }
  if (threadIdx.x == 0) { partials[(size_t)b * nparts + blockIdx.x] = sc[0]; partials[((size_t)gridDim.y + b) * nparts + blockIdx.x] = st[0]; }
}
__global__ void gd_out_fold(const uint64_t* __restrict__ partials, uint64_t* __restrict__ sums, int nparts, int B) {
  extern __shared__ uint64_t s[]; uint64_t* sc = s; uint64_t* st = s + blockDim.x; const int b = blockIdx.x; uint64_t aC = 0, aT = 0;
  for (int i = threadIdx.x; i < nparts; i += blockDim.x) { aC = gd_madd(aC, partials[(size_t)b * nparts + i]); aT += partials[((size_t)B + b) * nparts + i]; }
  sc[threadIdx.x] = aC; st[threadIdx.x] = aT; __syncthreads();
  for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) { sc[threadIdx.x] = gd_madd(sc[threadIdx.x], sc[threadIdx.x + off]); st[threadIdx.x] += st[threadIdx.x + off]; } __syncthreads(); }
  if (threadIdx.x == 0) { sums[b] = sc[0]; sums[B + b] = st[0]; }
}
// pass 2: y = C + (tau ? CW[b] : 0), negacyclic fold into g (X^N = -1), modular atomic accumulate
__global__ void gd_out_scatter(const uint128_t_gpu* __restrict__ leaves, const uint64_t* __restrict__ cws, uint64_t* __restrict__ g, size_t D, int t, int N) {
  const int b = blockIdx.y; const size_t base = (size_t)b * D, stride = (size_t)gridDim.x * blockDim.x, pos_base = (size_t)(b / t + b % t) * (D >> 1); const uint64_t cw = cws[b];
  for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < D; d += stride) {
    const uint128_t_gpu l = leaves[base + d]; uint64_t y = gd_out_c(l.x, l.y, l.z, l.w); if (l.x & 1) y = gd_madd(y, cw); if (y == 0) continue;
    size_t pos = pos_base + d; if (pos >= (size_t)N) { pos -= N; y = GD_P - y; }
    auto* a = reinterpret_cast<unsigned long long*>(&g[pos]); unsigned long long old = *a, as;
    do { as = old; old = atomicCAS(a, as, gd_madd((uint64_t)as, y)); } while (old != as);
  }
}
#endif
