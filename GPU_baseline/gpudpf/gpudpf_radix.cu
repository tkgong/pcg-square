// Arity / wide-leaf variants of the GPU baseline (gpudpf_baseline.cu), for the comparison against the archived
// half-tree baseline's same variants (archive/halftree_baseline/code/radix/radix_bench.cu, two-pass output layer).
// Kernels: dpf_breadth_first_halftree_radix.cu.  Same bench structure, inputs and fingerprint as radix_bench.cu: equal
// fingerprints = bit-equal g.
//   --widths w0,w1,...  top -> bottom, sum(w) + log2(A) = log2(2N/t), 1 <= w <= 6      --A 1|2|4|8|16
// widths all 1 and A = 1 is gpudpf_baseline.cu.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "dpf_breadth_first_halftree_radix.cu"

#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
#define FOR_A(A, CALL) switch (A) { case 1: { CALL(1) } break; case 2: { CALL(2) } break; case 4: { CALL(4) } break; case 8: { CALL(8) } break; case 16: { CALL(16) } break; default: std::printf("bad A\n"); std::exit(2); }

static std::vector<int> parse_widths(const char* s) { std::vector<int> w; for (const char* p = s; *p;) { w.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return w; }

int main(int argc, char** argv) {
  int c = 4, t = 16, logN = 20, iters = 5, A = 1; std::string ws;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--c")) c = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--t")) t = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--logN")) logN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--A")) A = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--widths")) ws = argv[i + 1];
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  int tlog = 0; while ((1 << tlog) < t) ++tlog;
  int alog = 0; while ((1 << alog) < A) ++alog;
  const int n = logN + 1 - tlog;                       // log2 of the output elements per DPF
  std::vector<int> W = ws.empty() ? std::vector<int>(n - alog, 1) : parse_widths(ws.c_str());
  int sw = 0, maxw = 0; for (int w : W) { sw += w; maxw = std::max(maxw, w); if (w < 1 || w > 6) { std::printf("width out of range\n"); return 2; } }
  if (sw + alog != n || (1 << alog) != A) { std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d STATUS=BAD_SHAPE\n", c, t, logN, ws.c_str(), A); return 0; }
  const int L = (int)W.size(), B = t * t, nblk = c * c; const size_t Ds = (size_t)1 << sw, D = Ds * A; const int gN = (int)(t * (D / 2));
  std::vector<int> off(L + 1, 0); for (int i = 0; i < L; ++i) off[i + 1] = off[i] + (1 << W[i]) - 1;
  const int rowd = off[L], maxm = 1 << maxw, maxnk = maxm - 1;
  size_t row_hashed = 1; { size_t sz = 1; for (int i = 0; i < L; ++i) { row_hashed = std::max(row_hashed, sz * ((1u << W[i]) - 1)); sz <<= W[i]; } }
  // thread blocks per DPF: enough for DPF_TARGET_BLOCKS thread blocks in a launch, at most one per 256 nodes of the level
  const int DPF_TARGET_BLOCKS = 4096, PT = std::max(1, DPF_TARGET_BLOCKS / B);
  auto parts = [&](size_t nodes) { return (int)std::min<size_t>((size_t)PT, std::max<size_t>(1, (nodes + DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK - 1) / DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK)); };

  cudaFree(0); size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
  const double need_gb = ((double)B * Ds * 16 * 2 + (double)B * row_hashed * 16 + (double)gN * 8) / (1ull << 30);
  std::printf("gpudpf radix c=%d t=%d logN=%d widths=%s A=%d | blocks=%d B/blk=%d n=%d levels=%d leaf keys/DPF=%zu | need %.2f GB free %.2f GB\n",
              c, t, logN, ws.c_str(), A, nblk, B, n, L, Ds, need_gb, (double)freeb / (1ull << 30));
  uint128_t_gpu *K1 = nullptr, *K2 = nullptr, *HS = nullptr, *dsum = nullptr, *dcw = nullptr; uint64_t *os = nullptr, *ocw = nullptr, *dg = nullptr;
  auto mk = [](auto& p, size_t bytes) { return cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess; };
  if (need_gb * 1.02 + 0.3 > (double)freeb / (1ull << 30) || !(mk(K1, (size_t)B * Ds * 16) && mk(K2, (size_t)B * Ds * 16) && mk(HS, (size_t)B * row_hashed * 16) &&
        mk(dsum, (size_t)B * PT * maxnk * 16) && mk(dcw, (size_t)B * maxm * 16) && mk(os, (size_t)(A + 1) * B * PT * 8) && mk(ocw, (size_t)B * A * 8) && mk(dg, (size_t)gN * 8))) {
    std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d conv=1 STATUS=OOM_SKIP\n", c, t, logN, ws.c_str(), A); return 0;
  }
  // inputs of the archived half-tree bench: root keys, per-level codeword shares, output correction words
  std::vector<uint128_t_gpu> roots(B), dlt((size_t)B * rowd), hsum((size_t)B * PT * maxnk), hcw((size_t)B * maxm);
  for (int b = 0; b < B; ++b) roots[b] = uint128_gpu_from(((uint128_t)(uint64_t)(b + 1) << 64) | (uint128_t)(0x9e3779b97f4a7c15ULL * (uint64_t)(b + 1)));
  for (size_t i = 0; i < dlt.size(); ++i) dlt[i] = uint128_gpu_from(((uint128_t)(uint64_t)i << 64) | (uint128_t)(0x1234567ULL * (uint64_t)(i + 1)));
  std::vector<uint64_t> CW((size_t)B * A), sums((size_t)(A + 1) * B), psum((size_t)(A + 1) * B * PT), g((size_t)gN);
  for (size_t i = 0; i < CW.size(); ++i) CW[i] = (0xABCDEFULL * (uint64_t)(i + 1)) % PCG_P;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
  long long exch = 0, exch_bytes = 0;
  const dim3 n_threads_breadth_parallel(DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK);
  auto n_blocks = [&](int p) { return dim3((unsigned)(B / DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK * p)); };

  auto expand = [&]() -> uint128_t_gpu* {
    uint128_t_gpu *key_write = K1, *key_read = K2;
    // Init the first seed
    CKC(cudaMemcpy2D(key_write, Ds * sizeof(uint128_t_gpu), roots.data(), sizeof(uint128_t_gpu), sizeof(uint128_t_gpu), (size_t)B, cudaMemcpyHostToDevice));
    // Outer loop loops from top level of tree down to bottom
    size_t sz = 1;
    for (int lv = 0; lv < L; ++lv) {
      // Swap read and write buffers
      std::swap(key_read, key_write);
      const int m = 1 << W[lv], nk = m - 1, nodes = (int)sz, end = (int)(sz * m);
      const int ph = parts(nodes), pc = parts(end);
      if (nk <= 15) dpf_breadth_first_level_hash_kernel_radix<15><<<n_blocks(ph), n_threads_breadth_parallel>>>(dsum, key_read, HS, nodes, nk, Ds, row_hashed, ph);
      else dpf_breadth_first_level_hash_kernel_radix<63><<<n_blocks(ph), n_threads_breadth_parallel>>>(dsum, key_read, HS, nodes, nk, Ds, row_hashed, ph);
      CKC(cudaGetLastError());
      CKC(cudaMemcpy(hsum.data(), dsum, (size_t)B * ph * nk * 16, cudaMemcpyDeviceToHost));
      // the level's codeword exchange: each party sends its m - 1 shares (128 b each per DPF); peer share = 0 in this bench
      ++exch; exch_bytes += (long long)B * nk * 16;
      for (int b = 0; b < B; ++b) {
        uint128_t_gpu fold = {0};
        for (int k = 0; k < nk; ++k) {
          uint128_t_gpu v = dlt[(size_t)b * rowd + off[lv] + k];
          for (int q = 0; q < ph; ++q) v = xor_uint128(v, hsum[((size_t)b * ph + q) * nk + k]);
          hcw[(size_t)b * m + k] = v; fold = xor_uint128(fold, v);
        }
        hcw[(size_t)b * m + nk] = fold;
      }
      CKC(cudaMemcpy(dcw, hcw.data(), (size_t)B * m * 16, cudaMemcpyHostToDevice));
      dpf_breadth_first_level_kernel_radix<<<n_blocks(pc), n_threads_breadth_parallel>>>(dcw, key_read, HS, key_write, end, m, Ds, row_hashed, pc); CKC(cudaGetLastError());
      sz = (size_t)end;
    }
    return key_write;
  };
  const int po = parts(Ds);
  double best = 1e30, be = 0, bs = 0, bc = 0, mean = 0;
  for (int it = 0; it < iters; ++it) {
    exch = 0; exch_bytes = 0; double e_ms = 0, s_ms = 0, c_ms = 0;
    for (int blk = 0; blk < nblk; ++blk) {
      auto b0 = now(); uint128_t_gpu* lv = expand(); CKC(cudaDeviceSynchronize());
      auto b1 = now();
#define S1(A_) pcg_output_sum_kernel_wide<A_><<<n_blocks(po), n_threads_breadth_parallel>>>(os, lv, B, (int)Ds, Ds, po);
      FOR_A(A, S1)
      CKC(cudaGetLastError());
      CKC(cudaMemcpy(psum.data(), os, (size_t)(A + 1) * B * po * 8, cudaMemcpyDeviceToHost)); CKC(cudaDeviceSynchronize());
      for (int e = 0; e <= A; ++e) for (int b = 0; b < B; ++b) {
        uint64_t s = 0; for (int q = 0; q < po; ++q) { const uint64_t v = psum[(size_t)e * B * po + (size_t)b * po + q]; s = e < A ? pcg_add_mod(s, v) : s + v; }
        sums[(size_t)e * B + b] = s;
      }
      auto b2 = now();                                   // the block's two Beaver opens happen here (no delay injected)
      CKC(cudaMemcpy(ocw, CW.data(), CW.size() * 8, cudaMemcpyHostToDevice)); CKC(cudaMemset(dg, 0, (size_t)gN * 8));
#define S2(A_) pcg_output_scatter_kernel_wide<A_><<<n_blocks(po), n_threads_breadth_parallel>>>(dg, ocw, lv, t, gN, (int)Ds, Ds, po);
      FOR_A(A, S2)
      CKC(cudaGetLastError());
      CKC(cudaMemcpy(g.data(), dg, (size_t)gN * 8, cudaMemcpyDeviceToHost)); CKC(cudaDeviceSynchronize());
      auto b3 = now(); e_ms += ms(b0, b1); s_ms += ms(b1, b2); c_ms += ms(b2, b3);
    }
    const double tot = e_ms + s_ms + c_ms; mean += tot / iters;
    if (tot < best) { best = tot; be = e_ms; bs = s_ms; bc = c_ms; }
  }
  uint64_t fp = 0; for (int i = 0; i < gN; ++i) fp = fp * 0x9E3779B97F4A7C15ULL + g[i];
  const long long leaves = (long long)B * (long long)D * nblk;
  std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d conv=1 B=%d n=%d levels=%d leaves=%lld expand=%.4f sums=%.4f scatter=%.4f total=%.4f mean_total=%.4f ns_per_leaf=%.5f exch=%lld cw_bytes=%lld fp=%016llx STATUS=OK\n",
              c, t, logN, ws.c_str(), A, B, n, L, leaves, be, bs, bc, best, mean, best * 1e6 / (double)leaves, exch, exch_bytes, (unsigned long long)fp);
  return 0;
}
