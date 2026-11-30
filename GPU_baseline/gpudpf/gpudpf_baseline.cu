// GPU baseline of the PCG's DPF stage, built on GPU-DPF (see gpudpf_kernels.cuh).  One expansion = c^2 blocks of t^2 DPF
// instances, 2N/t leaves each, one block resident at a time; per level: PRF of the level, child sums, codeword exchange
// (host; peer share stubbed to zero: single-process timing, as every GPU baseline bench of this repository), correction;
// then the output layer (sums, two Beaver opens, scatter into g).  Compute only: no network delay is injected.
// No runtime options besides the workload: --c --t --logN --iters.  Times: best iteration and mean.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "gpudpf_kernels.cuh"

#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

int main(int argc, char** argv) {
  int c = 4, t = 16, logN = 20, iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--c")) c = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--t")) t = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--logN")) logN = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[i + 1]);
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  int tlog = 0; while ((1 << tlog) < t) ++tlog;
  const int n = logN + 1 - tlog, B = t * t, nblk = c * c; const size_t D = (size_t)1 << n; const int gN = (int)(t * (D / 2));
  const int TPBS = 256; int nparts = (int)std::min<size_t>((D + TPBS - 1) / TPBS, 1024);
  const size_t max_bpi = std::max<size_t>(1, (D / 2) / GD_TPB);
  cudaFree(0); size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
  const double need_gb = ((double)B * D * 16 * 2 + (double)B * max_bpi * 32 + (double)gN * 8) / (1ull << 30);
  std::printf("gpudpf baseline c=%d t=%d logN=%d | blocks=%d B/blk=%d n=%d D=%zu | need %.2f GB free %.2f GB\n", c, t, logN, nblk, B, n, D, need_gb, (double)freeb / (1ull << 30));
  uint128_t_gpu *cur = nullptr, *nxt = nullptr, *partials = nullptr, *dsums = nullptr, *dcw = nullptr; uint64_t *op = nullptr, *os = nullptr, *ocw = nullptr, *dg = nullptr;
  auto mk = [](auto& p, size_t bytes) { return cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess; };
  if (need_gb * 1.02 + 0.3 > (double)freeb / (1ull << 30) || !(mk(cur, (size_t)B * D * 16) && mk(nxt, (size_t)B * D * 16) && mk(partials, (size_t)B * max_bpi * 32) && mk(dsums, (size_t)B * 32) &&
        mk(dcw, (size_t)B * 64) && mk(op, (size_t)2 * B * nparts * 8) && mk(os, (size_t)2 * B * 8) && mk(ocw, (size_t)B * 8) && mk(dg, (size_t)gN * 8))) {
    std::printf("RESULT c=%d t=%d logN=%d STATUS=OOM_SKIP\n", c, t, logN); return 0;
  }
  // inputs: root keys, per-level codeword randomness (the dealer's / protocol's random codeword set), output correction words
  std::vector<uint128_t_gpu> roots(B), dlt((size_t)B * n * 2), hsums((size_t)B * 2), hcw((size_t)B * 4);
  for (int b = 0; b < B; ++b) roots[b] = uint128_gpu_from(((uint128_t)(b + 1) << 64) | (uint128_t)(0x9e3779b97f4a7c15ULL * (b + 1)));
  for (size_t i = 0; i < dlt.size(); ++i) dlt[i] = uint128_gpu_from(((uint128_t)i << 64) | (uint128_t)(0x1234567ULL * (i + 1)));
  std::vector<uint64_t> CW(B), sums((size_t)2 * B), g((size_t)gN);
  for (int b = 0; b < B; ++b) CW[b] = (0xABCDEFULL * (b + 1)) % GD_P;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
  long long exch = 0, exch_bytes = 0;

  auto expand = [&]() -> uint128_t_gpu* {
    uint128_t_gpu *a = cur, *z = nxt;
    CKC(cudaMemcpy2D(a, D * 16, roots.data(), 16, 16, (size_t)B, cudaMemcpyHostToDevice));
    size_t sz = 1;
    for (int lv = 0; lv < n; ++lv) {
      const int bpi = (int)std::max<size_t>(1, sz / GD_TPB);
      gd_prf_level<<<(unsigned)((size_t)B * bpi), GD_TPB>>>(a, z, partials, (int)sz, bpi, D); CKC(cudaGetLastError());
      gd_fold<<<B, GD_TPB>>>(partials, dsums, bpi); CKC(cudaGetLastError());
      CKC(cudaMemcpy(hsums.data(), dsums, (size_t)B * 32, cudaMemcpyDeviceToHost));
      // the level's codeword exchange: each party contributes the sums of its two child columns (2 x 128 b per instance);
      // peer share = 0 in this single-process bench.  CW_1 = the level's random codewords, CW_2 = CW_1 + (peer - mine)
      ++exch; exch_bytes += (long long)B * 32;
      for (int b = 0; b < B; ++b) for (int idx = 0; idx < 2; ++idx) {
        const uint128_t c1 = uint128_from_gpu(dlt[((size_t)b * n + lv) * 2 + idx]), mine = uint128_from_gpu(hsums[(size_t)b * 2 + idx]);
        hcw[(size_t)b * 4 + idx] = uint128_gpu_from(c1); hcw[(size_t)b * 4 + 2 + idx] = uint128_gpu_from(c1 + ((uint128_t)0 - mine));
      }
      CKC(cudaMemcpy(dcw, hcw.data(), (size_t)B * 64, cudaMemcpyHostToDevice));
      gd_correct<<<(unsigned)(((size_t)B * sz + GD_TPB - 1) / GD_TPB), GD_TPB>>>(a, z, dcw, B, (int)sz, D); CKC(cudaGetLastError());
      std::swap(a, z); sz <<= 1;
    }
    return a;
  };
  const dim3 grid(nparts, B);
  double best = 1e30, be = 0, bs = 0, bc = 0, mean = 0;
  for (int it = 0; it < iters; ++it) {
    exch = 0; exch_bytes = 0; double e_ms = 0, s_ms = 0, c_ms = 0;
    for (int blk = 0; blk < nblk; ++blk) {
      auto b0 = now(); const uint128_t_gpu* lv = expand(); CKC(cudaDeviceSynchronize());
      auto b1 = now();
      gd_out_sum<<<grid, TPBS, 2 * TPBS * 8>>>(lv, op, D, nparts); CKC(cudaGetLastError());
      gd_out_fold<<<B, TPBS, 2 * TPBS * 8>>>(op, os, nparts, B); CKC(cudaGetLastError());
      CKC(cudaMemcpy(sums.data(), os, (size_t)2 * B * 8, cudaMemcpyDeviceToHost)); CKC(cudaDeviceSynchronize());
      auto b2 = now();                                   // the block's two Beaver opens happen here (no delay injected)
      CKC(cudaMemcpy(ocw, CW.data(), (size_t)B * 8, cudaMemcpyHostToDevice)); CKC(cudaMemset(dg, 0, (size_t)gN * 8));
      gd_out_scatter<<<grid, TPBS>>>(lv, ocw, dg, D, t, gN); CKC(cudaGetLastError());
      CKC(cudaMemcpy(g.data(), dg, (size_t)gN * 8, cudaMemcpyDeviceToHost)); CKC(cudaDeviceSynchronize());
      auto b3 = now(); e_ms += ms(b0, b1); s_ms += ms(b1, b2); c_ms += ms(b2, b3);
    }
    const double tot = e_ms + s_ms + c_ms; mean += tot / iters;
    if (tot < best) { best = tot; be = e_ms; bs = s_ms; bc = c_ms; }
  }
  uint64_t fp = 0; for (int i = 0; i < gN; ++i) fp = fp * 0x9E3779B97F4A7C15ULL + g[i];
  for (int b = 0; b < B; ++b) fp = fp * 0x9E3779B97F4A7C15ULL + sums[b] + sums[B + b];
  const long long leaves = (long long)B * (long long)D * nblk;
  std::printf("RESULT c=%d t=%d logN=%d B=%d n=%d blocks=%d leaves=%lld expand=%.4f convert=%.4f total=%.4f mean_total=%.4f ns_per_leaf=%.5f exch=%lld exch_bytes=%lld fp=%016llx STATUS=OK\n",
              c, t, logN, B, n, nblk, leaves, be, bs + bc, best, mean, best * 1e6 / (double)leaves, exch, exch_bytes, (unsigned long long)fp);
  return 0;
}
