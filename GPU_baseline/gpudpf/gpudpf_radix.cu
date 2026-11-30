// Variants of the GPU-DPF-based baseline (gpudpf_baseline.cu) with a per-level arity and a wide leaf, for the comparison
// against the archived half-tree baseline's same variants.  GPU-DPF's construction generalised the way its own
// sqrt(N) scheme does (n_codewords per level): level of arity m = 2^w:
//        k_child[idx] = PRF(k_parent, idx) + CW_{lsb(k_parent)}[level][idx],  idx < m       (one PRF call per child)
// per level the parties exchange the m per-instance child-column sums; 2 m codewords per instance.
// Leaf width A: every leaf key yields A field elements (64-bit words of the H' keystream, 8 per block) mod P.
//   --widths w0,w1,...  top -> bottom, sum(w) + log2(A) = log2(2N/t), 1 <= w <= 6      --A 1|2|4|8|16
//   --conv 1|2          two-pass | single-hash output layer
//   --check             small sizes: (a) dealer keys for both servers, GPU leaves == CPU evaluation and
//                       server 0 - server 1 == beta at alpha, 0 elsewhere; (b) the timed pipeline's g and sums == CPU
// widths all 1, A = 1, conv 1 is gpudpf_baseline.cu (same fingerprint).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "gpudpf_kernels.cuh"
#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

template <int M>
__global__ void gr_prf_level(const uint128_t_gpu* __restrict__ cur, uint128_t_gpu* __restrict__ nxt, uint128_t_gpu* __restrict__ partials, int sz, int bpi, size_t Ds) {
  __shared__ uint128_t_gpu s[GD_TPB];
  const int b = blockIdx.x / bpi, j = (blockIdx.x % bpi) * GD_TPB + threadIdx.x; const bool act = j < sz;
  uint128_t_gpu v[M];
  for (int i = 0; i < M; ++i) v[i] = make_uint4(0, 0, 0, 0);
  if (act) { const uint128_t_gpu key = cur[(size_t)b * Ds + j]; for (int i = 0; i < M; ++i) { v[i] = PRF<CHACHA20>(key, i); nxt[(size_t)b * Ds + (size_t)M * j + i] = v[i]; } }
  if (partials == nullptr) return;
  for (int i = 0; i < M; ++i) {
    s[threadIdx.x] = v[i]; __syncthreads();
    for (unsigned off = GD_TPB >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s[threadIdx.x] = add_uint128(s[threadIdx.x], s[threadIdx.x + off]); __syncthreads(); }
    if (threadIdx.x == 0) partials[(size_t)blockIdx.x * M + i] = s[0];
    __syncthreads();
  }
}
template <int M>
__global__ void gr_fold(const uint128_t_gpu* __restrict__ partials, uint128_t_gpu* __restrict__ sums, int bpi) {
  __shared__ uint128_t_gpu s[GD_TPB]; const int b = blockIdx.x;
  for (int i = 0; i < M; ++i) {
    uint128_t_gpu a = make_uint4(0, 0, 0, 0);
    for (int q = threadIdx.x; q < bpi; q += GD_TPB) a = add_uint128(a, partials[((size_t)b * bpi + q) * M + i]);
    s[threadIdx.x] = a; __syncthreads();
    for (unsigned off = GD_TPB >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s[threadIdx.x] = add_uint128(s[threadIdx.x], s[threadIdx.x + off]); __syncthreads(); }
    if (threadIdx.x == 0) sums[(size_t)b * M + i] = s[0];
    __syncthreads();
  }
}
// cw[b * 2M + sel * M + idx]
template <int M>
__global__ void gr_correct(const uint128_t_gpu* __restrict__ cur, uint128_t_gpu* __restrict__ nxt, const uint128_t_gpu* __restrict__ cw, int B, int sz, size_t Ds) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (idx >= (size_t)B * sz) return;
  const int b = (int)(idx / sz); const size_t j = idx % sz; const int sel = cur[(size_t)b * Ds + j].x & 1;
  uint128_t_gpu* d = &nxt[(size_t)b * Ds + (size_t)M * j]; const uint128_t_gpu* c = &cw[(size_t)b * 2 * M + (size_t)sel * M];
  for (int i = 0; i < M; ++i) d[i] = add_uint128(d[i], c[i]);
}
#define FOR_M(m, CALL) switch (m) { case 2: { CALL(2) } break; case 4: { CALL(4) } break; case 8: { CALL(8) } break; case 16: { CALL(16) } break; case 32: { CALL(32) } break; case 64: { CALL(64) } break; default: std::printf("bad arity\n"); std::exit(2); }

// ---- output layer, A elements per leaf key ------------------------------------------------------------------------------
template <int A> __host__ __device__ __forceinline__ void gr_leaf(uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, uint64_t C[A]) {
  for (int blk = 0; blk < (A + 7) / 8; ++blk) {
    const uint32_t s0 = 0x61707865u, s1 = 0x3320646eu, s2 = 0x79622d32u, s3 = 0x6b206574u, n0 = (uint32_t)GD_OUT_DOMAIN, n1 = (uint32_t)(GD_OUT_DOMAIN >> 32);
    uint32_t x0 = s0, x1 = s1, x2 = s2, x3 = s3, x4 = k0, x5 = k1, x6 = k2, x7 = k3, x8 = 0, x9 = 0, x10 = 0, x11 = 0, x12 = (uint32_t)blk, x13 = 0, x14 = n0, x15 = n1;
    for (int i = 0; i < 4; ++i) {
      GD_QR(x0, x4, x8, x12) GD_QR(x1, x5, x9, x13) GD_QR(x2, x6, x10, x14) GD_QR(x3, x7, x11, x15)
      GD_QR(x0, x5, x10, x15) GD_QR(x1, x6, x11, x12) GD_QR(x2, x7, x8, x13) GD_QR(x3, x4, x9, x14)
    }
    const uint32_t o[16] = {x0 + s0, x1 + s1, x2 + s2, x3 + s3, x4 + k0, x5 + k1, x6 + k2, x7 + k3, x8, x9, x10, x11, x12 + (uint32_t)blk, x13, x14 + n0, x15 + n1};
    for (int i = 0; i < 8; ++i) { const int j = blk * 8 + i; if (j < A) C[j] = ((uint64_t)o[2 * i] | ((uint64_t)o[2 * i + 1] << 32)) % GD_P; }
  }
}
template <int A> __device__ __forceinline__ void gr_reduce(const uint64_t acc[A + 1], uint64_t* s, uint64_t* partials, int b, int nparts, int B) {
  for (int l = 0; l <= A; ++l) {
    s[threadIdx.x] = acc[l]; __syncthreads();
    for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s[threadIdx.x] = l < A ? gd_madd(s[threadIdx.x], s[threadIdx.x + off]) : s[threadIdx.x] + s[threadIdx.x + off]; __syncthreads(); }
    if (threadIdx.x == 0) partials[((size_t)l * B + b) * nparts + blockIdx.x] = s[0];
    __syncthreads();
  }
}
template <int A>
__global__ void gr_sum(const uint128_t_gpu* __restrict__ leaves, uint64_t* __restrict__ partials, size_t Ds, int nparts) {
  extern __shared__ uint64_t s[]; const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x;
  uint64_t acc[A + 1]; for (int l = 0; l <= A; ++l) acc[l] = 0;
  for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
    const uint128_t_gpu l = leaves[base + d]; uint64_t C[A]; gr_leaf<A>(l.x, l.y, l.z, l.w, C);
    for (int j = 0; j < A; ++j) acc[j] = gd_madd(acc[j], C[j]);
    acc[A] += l.x & 1;
  }
  gr_reduce<A>(acc, s, partials, b, nparts, gridDim.y);
}
template <int A>
__global__ void gr_ofold(const uint64_t* __restrict__ partials, uint64_t* __restrict__ sums, int nparts, int B) {
  extern __shared__ uint64_t s[]; const int b = blockIdx.x;
  for (int l = 0; l <= A; ++l) {
    uint64_t a = 0;
    for (int i = threadIdx.x; i < nparts; i += blockDim.x) { const uint64_t v = partials[((size_t)l * B + b) * nparts + i]; a = l < A ? gd_madd(a, v) : a + v; }
    s[threadIdx.x] = a; __syncthreads();
    for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s[threadIdx.x] = l < A ? gd_madd(s[threadIdx.x], s[threadIdx.x + off]) : s[threadIdx.x] + s[threadIdx.x + off]; __syncthreads(); }
    if (threadIdx.x == 0) sums[(size_t)l * B + b] = s[0];
    __syncthreads();
  }
}
__device__ __forceinline__ void gr_put(uint64_t* g, size_t pos, uint64_t y, int N) {
  if (y == 0) return; if (pos >= (size_t)N) { pos -= N; y = GD_P - y; }
  auto* a = reinterpret_cast<unsigned long long*>(&g[pos]); unsigned long long old = *a, as;
  do { as = old; old = atomicCAS(a, as, gd_madd((uint64_t)as, y)); } while (old != as);
}
template <int A>
__global__ void gr_scatter(const uint128_t_gpu* __restrict__ leaves, const uint64_t* __restrict__ cws, uint64_t* __restrict__ g, size_t Ds, int t, int N) {
  const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x, pos_base = (size_t)(b / t + b % t) * ((Ds * A) >> 1);
  uint64_t cw[A]; for (int j = 0; j < A; ++j) cw[j] = cws[(size_t)b * A + j];
  for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
    const uint128_t_gpu l = leaves[base + d]; uint64_t C[A]; gr_leaf<A>(l.x, l.y, l.z, l.w, C);
    for (int j = 0; j < A; ++j) gr_put(g, pos_base + d * A + j, (l.x & 1) ? gd_madd(C[j], cw[j]) : C[j], N);
  }
}
template <int A>
__global__ void gr_sum_scatter(const uint128_t_gpu* __restrict__ leaves, uint64_t* __restrict__ partials, uint8_t* __restrict__ tau, uint64_t* __restrict__ g, size_t Ds, int t, int N, int nparts) {
  extern __shared__ uint64_t s[]; const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x, pos_base = (size_t)(b / t + b % t) * ((Ds * A) >> 1);
  uint64_t acc[A + 1]; for (int l = 0; l <= A; ++l) acc[l] = 0;
  for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
    const uint128_t_gpu l = leaves[base + d]; uint64_t C[A]; gr_leaf<A>(l.x, l.y, l.z, l.w, C); const uint8_t tb = l.x & 1;
    acc[A] += tb; tau[base + d] = tb;
    for (int j = 0; j < A; ++j) { acc[j] = gd_madd(acc[j], C[j]); gr_put(g, pos_base + d * A + j, C[j], N); }
  }
  gr_reduce<A>(acc, s, partials, b, nparts, gridDim.y);
}
template <int A>
__global__ void gr_tau_scatter(const uint8_t* __restrict__ tau, const uint64_t* __restrict__ cws, uint64_t* __restrict__ g, size_t Ds, int t, int N) {
  const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x, pos_base = (size_t)(b / t + b % t) * ((Ds * A) >> 1);
  uint64_t cw[A]; for (int j = 0; j < A; ++j) cw[j] = cws[(size_t)b * A + j];
  for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) { if (!tau[base + d]) continue; for (int j = 0; j < A; ++j) gr_put(g, pos_base + d * A + j, cw[j], N); }
}
#define FOR_A(A, CALL) switch (A) { case 1: { CALL(1) } break; case 2: { CALL(2) } break; case 4: { CALL(4) } break; case 8: { CALL(8) } break; case 16: { CALL(16) } break; default: std::printf("bad A\n"); std::exit(2); }

static std::vector<int> parse_widths(const char* s) { std::vector<int> w; for (const char* p = s; *p;) { w.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return w; }

int main(int argc, char** argv) {
  int c = 4, t = 16, logN = 20, iters = 5, A = 1, conv = 1, check = 0; std::string ws;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--c") && i + 1 < argc) c = atoi(argv[++i]); else if (!strcmp(argv[i], "--t") && i + 1 < argc) t = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--logN") && i + 1 < argc) logN = atoi(argv[++i]); else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--A") && i + 1 < argc) A = atoi(argv[++i]); else if (!strcmp(argv[i], "--conv") && i + 1 < argc) conv = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--widths") && i + 1 < argc) ws = argv[++i]; else if (!strcmp(argv[i], "--check")) check = 1;
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  int tlog = 0; while ((1 << tlog) < t) ++tlog;
  int alog = 0; while ((1 << alog) < A) ++alog;
  const int n = logN + 1 - tlog;
  std::vector<int> W = ws.empty() ? std::vector<int>(n - alog, 1) : parse_widths(ws.c_str());
  int sw = 0, maxm = 2; for (int w : W) { sw += w; maxm = std::max(maxm, 1 << w); if (w < 1 || w > 6) { std::printf("width out of range\n"); return 2; } }
  if (sw + alog != n || (1 << alog) != A) { std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d STATUS=BAD_SHAPE\n", c, t, logN, ws.c_str(), A); return 0; }
  const int L = (int)W.size(), B = t * t, nblk = c * c; const size_t Ds = (size_t)1 << sw, D = Ds * A; const int gN = (int)(t * (D / 2));
  std::vector<int> moff(L + 1, 0); for (int i = 0; i < L; ++i) moff[i + 1] = moff[i] + (1 << W[i]);
  const int rowm = moff[L];
  size_t max_part = 1; { size_t sz = 1; for (int i = 0; i < L; ++i) { max_part = std::max(max_part, std::max<size_t>(1, sz / GD_TPB) * ((size_t)1 << W[i])); sz <<= W[i]; } }
  const int TPBS = 256; const int nparts = (int)std::min<size_t>((Ds + TPBS - 1) / TPBS, 1024);
  cudaFree(0); size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
  const double need_gb = ((double)B * Ds * 16 * 2 + (double)B * max_part * 16 + (double)B * Ds * (conv == 2) + (double)gN * 8) / (1ull << 30);
  std::printf("gpudpf radix c=%d t=%d logN=%d widths=%s A=%d conv=%d | blocks=%d B/blk=%d n=%d levels=%d | need %.2f GB free %.2f GB\n", c, t, logN, ws.c_str(), A, conv, nblk, B, n, L, need_gb, (double)freeb / (1ull << 30));
  uint128_t_gpu *cur = nullptr, *nxt = nullptr, *partials = nullptr, *dsums = nullptr, *dcw = nullptr; uint64_t *op = nullptr, *os = nullptr, *ocw = nullptr, *dg = nullptr; uint8_t* tau = nullptr;
  auto mk = [](auto& p, size_t bytes) { return cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess; };
  if (need_gb * 1.02 + 0.3 > (double)freeb / (1ull << 30) || !(mk(cur, (size_t)B * Ds * 16) && mk(nxt, (size_t)B * Ds * 16) && mk(partials, (size_t)B * max_part * 16) && mk(dsums, (size_t)B * maxm * 16) &&
        mk(dcw, (size_t)B * 2 * maxm * 16) && mk(op, (size_t)(A + 1) * B * nparts * 8) && mk(os, (size_t)(A + 1) * B * 8) && mk(ocw, (size_t)B * A * 8) && mk(dg, (size_t)gN * 8) && mk(tau, conv == 2 ? (size_t)B * Ds : 1))) {
    std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d conv=%d STATUS=OOM_SKIP\n", c, t, logN, ws.c_str(), A, conv); return 0;
  }
  std::vector<uint128_t_gpu> roots(B), dlt((size_t)B * rowm), hsums((size_t)B * maxm), hcw((size_t)B * 2 * maxm);
  for (int b = 0; b < B; ++b) roots[b] = uint128_gpu_from(((uint128_t)(b + 1) << 64) | (uint128_t)(0x9e3779b97f4a7c15ULL * (b + 1)));
  for (size_t i = 0; i < dlt.size(); ++i) dlt[i] = uint128_gpu_from(((uint128_t)i << 64) | (uint128_t)(0x1234567ULL * (i + 1)));
  std::vector<uint64_t> CW((size_t)B * A), sums((size_t)(A + 1) * B), g((size_t)gN);
  for (size_t i = 0; i < CW.size(); ++i) CW[i] = (0xABCDEFULL * (i + 1)) % GD_P;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
  long long exch = 0, exch_bytes = 0;

  // one level on the device: PRF + sums (sums == nullptr: no sums), then correction with the codewords in hcw
  auto level_prf = [&](uint128_t_gpu* a, uint128_t_gpu* z, size_t sz, int m, bool want_sums) {
    const int bpi = (int)std::max<size_t>(1, sz / GD_TPB); const unsigned nb = (unsigned)((size_t)B * bpi);
#define KP(M_) gr_prf_level<M_><<<nb, GD_TPB>>>(a, z, want_sums ? partials : nullptr, (int)sz, bpi, Ds); CKC(cudaGetLastError()); if (want_sums) { gr_fold<M_><<<B, GD_TPB>>>(partials, dsums, bpi); CKC(cudaGetLastError()); }
    FOR_M(m, KP)
    if (want_sums) CKC(cudaMemcpy(hsums.data(), dsums, (size_t)B * m * 16, cudaMemcpyDeviceToHost));
  };
  auto level_correct = [&](uint128_t_gpu* a, uint128_t_gpu* z, size_t sz, int m) {
    CKC(cudaMemcpy(dcw, hcw.data(), (size_t)B * 2 * m * 16, cudaMemcpyHostToDevice));
    const unsigned nb = (unsigned)(((size_t)B * sz + GD_TPB - 1) / GD_TPB);
#define KC(M_) gr_correct<M_><<<nb, GD_TPB>>>(a, z, dcw, B, (int)sz, Ds);
    FOR_M(m, KC)
    CKC(cudaGetLastError());
  };
  auto expand = [&]() -> uint128_t_gpu* {
    uint128_t_gpu *a = cur, *z = nxt; size_t sz = 1;
    CKC(cudaMemcpy2D(a, Ds * 16, roots.data(), 16, 16, (size_t)B, cudaMemcpyHostToDevice));
    for (int lv = 0; lv < L; ++lv) {
      const int m = 1 << W[lv]; level_prf(a, z, sz, m, true);
      ++exch; exch_bytes += (long long)B * m * 16;          // each party sends its m child-column sums; peer share = 0 here
      for (int b = 0; b < B; ++b) for (int i = 0; i < m; ++i) {
        const uint128_t c1 = uint128_from_gpu(dlt[(size_t)b * rowm + moff[lv] + i]), mine = uint128_from_gpu(hsums[(size_t)b * m + i]);
        hcw[(size_t)b * 2 * m + i] = uint128_gpu_from(c1); hcw[(size_t)b * 2 * m + m + i] = uint128_gpu_from(c1 + ((uint128_t)0 - mine));
      }
      level_correct(a, z, sz, m); std::swap(a, z); sz <<= W[lv];
    }
    return a;
  };
  const dim3 grid(nparts, B); const size_t sm = (size_t)TPBS * 8;
  auto pass1 = [&](const uint128_t_gpu* lv) {
    if (conv == 2) {
      CKC(cudaMemset(dg, 0, (size_t)gN * 8));
#define C1(A_) gr_sum_scatter<A_><<<grid, TPBS, sm>>>(lv, op, tau, dg, Ds, t, gN, nparts); CKC(cudaGetLastError()); gr_ofold<A_><<<B, TPBS, sm>>>(op, os, nparts, B);
      FOR_A(A, C1)
    } else {
#define C2(A_) gr_sum<A_><<<grid, TPBS, sm>>>(lv, op, Ds, nparts); CKC(cudaGetLastError()); gr_ofold<A_><<<B, TPBS, sm>>>(op, os, nparts, B);
      FOR_A(A, C2)
    }
    CKC(cudaGetLastError()); CKC(cudaMemcpy(sums.data(), os, sums.size() * 8, cudaMemcpyDeviceToHost));
  };
  auto pass2 = [&](const uint128_t_gpu* lv) {
    CKC(cudaMemcpy(ocw, CW.data(), CW.size() * 8, cudaMemcpyHostToDevice));
    if (conv == 2) {
#define C3(A_) gr_tau_scatter<A_><<<grid, TPBS>>>(tau, ocw, dg, Ds, t, gN);
      FOR_A(A, C3)
    } else {
      CKC(cudaMemset(dg, 0, (size_t)gN * 8));
#define C4(A_) gr_scatter<A_><<<grid, TPBS>>>(lv, ocw, dg, Ds, t, gN);
      FOR_A(A, C4)
    }
    CKC(cudaGetLastError()); CKC(cudaMemcpy(g.data(), dg, (size_t)gN * 8, cudaMemcpyDeviceToHost));
  };

  double best = 1e30, be = 0, bs = 0, bc = 0, mean = 0;
  for (int it = 0; it < iters; ++it) {
    exch = 0; exch_bytes = 0; double e_ms = 0, s_ms = 0, c_ms = 0;
    for (int blk = 0; blk < nblk; ++blk) {
      auto b0 = now(); const uint128_t_gpu* lv = expand(); CKC(cudaDeviceSynchronize());
      auto b1 = now(); pass1(lv); CKC(cudaDeviceSynchronize());
      auto b2 = now(); pass2(lv); CKC(cudaDeviceSynchronize());
      auto b3 = now(); e_ms += ms(b0, b1); s_ms += ms(b1, b2); c_ms += ms(b2, b3);
    }
    const double tot = e_ms + s_ms + c_ms; mean += tot / iters;
    if (tot < best) { best = tot; be = e_ms; bs = s_ms; bc = c_ms; }
  }
  uint64_t fp = 0; for (int i = 0; i < gN; ++i) fp = fp * 0x9E3779B97F4A7C15ULL + g[i];
  for (int b = 0; b < B; ++b) { uint64_t x = 0; for (int l = 0; l <= A; ++l) x += sums[(size_t)l * B + b]; fp = fp * 0x9E3779B97F4A7C15ULL + x; }

  std::string st = "OK";
  if (check) {
    // (b) the timed pipeline on the CPU: same recurrence with GPU-DPF's CPU PRF, same codewords, same output layer
    long badp = 0; { std::vector<uint64_t> gr((size_t)gN, 0);
      for (int b = 0; b < B; ++b) {
        std::vector<uint128_t> fr(1, uint128_from_gpu(roots[b])), nx;
        for (int lv = 0; lv < L; ++lv) {
          const int m = 1 << W[lv]; std::vector<uint128_t> s2(m, 0); nx.assign(fr.size() * m, 0);
          for (size_t j = 0; j < fr.size(); ++j) for (int i = 0; i < m; ++i) { nx[j * m + i] = chacha20_12(fr[j], i); s2[i] += nx[j * m + i]; }
          for (size_t j = 0; j < fr.size(); ++j) for (int i = 0; i < m; ++i) { const uint128_t c1 = uint128_from_gpu(dlt[(size_t)b * rowm + moff[lv] + i]); nx[j * m + i] += (fr[j] & 1) ? c1 - s2[i] : c1; }
          fr.swap(nx);
        }
        const size_t pos_base = (size_t)(b / t + b % t) * (D >> 1); std::vector<uint64_t> sc(A + 1, 0);
        for (size_t d = 0; d < Ds; ++d) {
          uint64_t C[16]; const uint128_t l = fr[d];
          switch (A) { case 1: gr_leaf<1>((uint32_t)l, (uint32_t)(l >> 32), (uint32_t)(l >> 64), (uint32_t)(l >> 96), C); break; case 2: gr_leaf<2>((uint32_t)l, (uint32_t)(l >> 32), (uint32_t)(l >> 64), (uint32_t)(l >> 96), C); break;
                       case 4: gr_leaf<4>((uint32_t)l, (uint32_t)(l >> 32), (uint32_t)(l >> 64), (uint32_t)(l >> 96), C); break; case 8: gr_leaf<8>((uint32_t)l, (uint32_t)(l >> 32), (uint32_t)(l >> 64), (uint32_t)(l >> 96), C); break;
                       default: gr_leaf<16>((uint32_t)l, (uint32_t)(l >> 32), (uint32_t)(l >> 64), (uint32_t)(l >> 96), C); }
          sc[A] += (uint64_t)(l & 1);
          for (int j = 0; j < A; ++j) {
            sc[j] = gd_madd(sc[j], C[j]); uint64_t y = (l & 1) ? gd_madd(C[j], CW[(size_t)b * A + j]) : C[j]; if (y == 0) continue;
            size_t pos = pos_base + d * A + j; if (pos >= (size_t)gN) { pos -= gN; y = GD_P - y; }
            gr[pos] = gd_madd(gr[pos], y);
          }
        }
        for (int l = 0; l <= A; ++l) badp += sc[l] != sums[(size_t)l * B + b];
      }
      for (int i = 0; i < gN; ++i) badp += gr[i] != g[i]; }
    // (a) dealer keys for both servers on this tree shape: GPU leaves == CPU, difference == point function
    long badl = 0, badf = 0; { std::mt19937 gen(77 + L + B); auto rnd = [&] { return ((uint128_t)gen() << 96) | ((uint128_t)gen() << 64) | ((uint128_t)gen() << 32) | gen(); };
      std::vector<std::vector<uint128_t>> cw1(B, std::vector<uint128_t>(rowm)), cw2(B, std::vector<uint128_t>(rowm)); std::vector<uint128_t> rk[2], beta(B); std::vector<size_t> alpha(B);
      rk[0].resize(B); rk[1].resize(B);
      for (int b = 0; b < B; ++b) {
        uint128_t k[2] = {rnd() & ~(uint128_t)1, rnd() | 1}; rk[0][b] = k[0]; rk[1][b] = k[1]; beta[b] = rnd() | 1; alpha[b] = 0;   // k[0]: server 0, lsb 0
        for (int lv = 0; lv < L; ++lv) {
          const int m = 1 << W[lv], a = (int)(gen() % m); alpha[b] = alpha[b] * m + a;
          const int p0 = (k[0] & 1) ? 1 : 0, p1 = 1 - p0;                                   // p0: the server whose key has lsb 0 (uses CW_1)
          const uint128_t dl = lv == L - 1 ? (p0 == 0 ? beta[b] : (uint128_t)0 - beta[b]) : (rnd() | 1);
          for (int i = 0; i < m; ++i) { const uint128_t c1 = rnd(); cw1[b][moff[lv] + i] = c1; cw2[b][moff[lv] + i] = c1 + chacha20_12(k[p0], i) - chacha20_12(k[p1], i) - (i == a ? dl : (uint128_t)0); }
          const uint128_t n0 = chacha20_12(k[p0], a) + cw1[b][moff[lv] + a], n1 = chacha20_12(k[p1], a) + cw2[b][moff[lv] + a];
          k[p0] = n0; k[p1] = n1;
        }
      }
      std::vector<std::vector<uint128_t>> leaves(2, std::vector<uint128_t>((size_t)B * Ds)); std::vector<uint128_t_gpu> out((size_t)B * Ds), rr(B);
      for (int srv = 0; srv < 2; ++srv) {
        std::vector<std::vector<uint128_t>> fr(B); for (int b = 0; b < B; ++b) { rr[b] = uint128_gpu_from(rk[srv][b]); fr[b].assign(1, rk[srv][b]); }
        uint128_t_gpu *a = cur, *z = nxt; size_t sz = 1; CKC(cudaMemcpy2D(a, Ds * 16, rr.data(), 16, 16, (size_t)B, cudaMemcpyHostToDevice));
        for (int lv = 0; lv < L; ++lv) {
          const int m = 1 << W[lv]; level_prf(a, z, sz, m, false);
          for (int b = 0; b < B; ++b) for (int i = 0; i < m; ++i) { hcw[(size_t)b * 2 * m + i] = uint128_gpu_from(cw1[b][moff[lv] + i]); hcw[(size_t)b * 2 * m + m + i] = uint128_gpu_from(cw2[b][moff[lv] + i]); }
          level_correct(a, z, sz, m);
          for (int b = 0; b < B; ++b) { std::vector<uint128_t> nx(fr[b].size() * m); for (size_t j = 0; j < fr[b].size(); ++j) for (int i = 0; i < m; ++i) nx[j * m + i] = chacha20_12(fr[b][j], i) + ((fr[b][j] & 1) ? cw2 : cw1)[b][moff[lv] + i]; fr[b].swap(nx); }
          std::swap(a, z); sz <<= W[lv];
        }
        CKC(cudaMemcpy(out.data(), a, (size_t)B * Ds * 16, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) for (size_t e = 0; e < Ds; ++e) { leaves[srv][(size_t)b * Ds + e] = uint128_from_gpu(out[(size_t)b * Ds + e]); badl += leaves[srv][(size_t)b * Ds + e] != fr[b][e]; }
      }
      for (int b = 0; b < B; ++b) for (size_t e = 0; e < Ds; ++e) badf += (leaves[0][(size_t)b * Ds + e] - leaves[1][(size_t)b * Ds + e]) != (e == alpha[b] ? beta[b] : (uint128_t)0); }
    std::printf("CHECK widths=%s A=%d conv=%d: leaves vs CPU %ld bad | point function %ld bad | pipeline vs CPU %ld bad\n", ws.c_str(), A, conv, badl, badf, badp);
    if (badl + badf + badp) st = "CHECK_FAIL";
  }
  const long long leaves = (long long)B * (long long)D * nblk;
  std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d conv=%d B=%d n=%d levels=%d leaves=%lld expand=%.4f sums=%.4f scatter=%.4f total=%.4f mean_total=%.4f ns_per_leaf=%.5f exch=%lld cw_bytes=%lld fp=%016llx STATUS=%s\n",
              c, t, logN, ws.c_str(), A, conv, B, n, L, leaves, be, bs, bc, best, mean, best * 1e6 / (double)leaves, exch, exch_bytes, (unsigned long long)fp, st.c_str());
  return 0;
}
