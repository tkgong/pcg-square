// GPU baseline of the PCG's DPF stage: GPU-DPF's breadth-first expansion, modified to compute what CPU_baseline and
// the archived half-tree GPU baseline compute, with their flow (dpf_breadth_first_halftree.cu lists the modifications).  One expansion = c^2 blocks of t^2 DPFs, 2N/t
// leaves each, one block resident at a time (batch_size = t^2, num_entries = 2N/t; a DPF is spread over up to
// 4096 / t^2 thread blocks); per level: the hash of the level's nodes and the
// party's codeword share (their XOR), the codeword exchange (host; peer share = 0: single-process timing, as every
// GPU baseline bench of this repository), the children from the stored hashes; then the output layer (sums, two Beaver opens,
// accumulation into g).  Compute only: no network delay is injected.
// Inputs (root keys, codeword shares, output correction words) and the fingerprint are those of the archived
// half-tree bench (archive/halftree_baseline/code/radix/radix_bench.cu, binary tree, leaf width 1, two-pass output
// layer): equal fingerprints = bit-equal g.
// No runtime options besides the workload: --c --t --logN --iters.  Times: best iteration and mean.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "dpf_breadth_first_halftree.cu"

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
  cudaFree(0); size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
  const double need_gb = ((double)B * D * 16 * 2.5 + (double)gN * 8) / (1ull << 30);
  std::printf("gpudpf baseline c=%d t=%d logN=%d | blocks=%d B/blk=%d n=%d D=%zu | need %.2f GB free %.2f GB\n", c, t, logN, nblk, B, n, D, need_gb, (double)freeb / (1ull << 30));
  // thread blocks per DPF: enough for DPF_TARGET_BLOCKS thread blocks in a launch, at most one per 256 nodes of the level
  const int DPF_TARGET_BLOCKS = 4096, PT = std::max(1, DPF_TARGET_BLOCKS / B);
  auto parts = [&](size_t nodes) { return (int)std::min<size_t>((size_t)PT, std::max<size_t>(1, (nodes + DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK - 1) / DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK)); };
  uint128_t_gpu *dsum = nullptr, *dcw = nullptr; uint64_t *os = nullptr, *ocw = nullptr, *dg = nullptr;
  auto mk = [](auto& p, size_t bytes) { return cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess; };
  if (need_gb * 1.02 + 0.3 > (double)freeb / (1ull << 30) || !(dpf_breadth_first_initialize(B, D) && mk(dsum, (size_t)B * PT * 16) && mk(dcw, (size_t)B * 16) &&
        mk(os, (size_t)2 * B * PT * 8) && mk(ocw, (size_t)B * 8) && mk(dg, (size_t)gN * 8))) {
    std::printf("RESULT c=%d t=%d logN=%d STATUS=OOM_SKIP\n", c, t, logN); return 0;
  }
  // inputs of the archived half-tree bench: root keys, per-level codeword shares, output correction words
  std::vector<uint128_t_gpu> roots(B), dlt((size_t)B * n), hsum((size_t)B * PT), hcw(B);
  for (int b = 0; b < B; ++b) roots[b] = uint128_gpu_from(((uint128_t)(uint64_t)(b + 1) << 64) | (uint128_t)(0x9e3779b97f4a7c15ULL * (uint64_t)(b + 1)));
  for (size_t i = 0; i < dlt.size(); ++i) dlt[i] = uint128_gpu_from(((uint128_t)(uint64_t)i << 64) | (uint128_t)(0x1234567ULL * (uint64_t)(i + 1)));
  std::vector<uint64_t> CW(B), sums((size_t)2 * B), psum((size_t)2 * B * PT), g((size_t)gN);
  for (int b = 0; b < B; ++b) CW[b] = (0xABCDEFULL * (uint64_t)(b + 1)) % PCG_P;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
  long long exch = 0, exch_bytes = 0;
  const dim3 n_threads_breadth_parallel(DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK);
  auto n_blocks = [&](int p) { return dim3((unsigned)(B / DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK * p)); };

  auto expand = [&]() -> uint128_t_gpu* {
    uint128_t_gpu *key_write = DPF_BREADTH_PARALLEL_KEYS_1, *key_read = DPF_BREADTH_PARALLEL_KEYS_2;
    // Init the first seed
    CKC(cudaMemcpy2D(key_write, D * sizeof(uint128_t_gpu), roots.data(), sizeof(uint128_t_gpu), sizeof(uint128_t_gpu), (size_t)B, cudaMemcpyHostToDevice));
    // Outer loop loops from top level of tree down to bottom
    for (int lv = 0; lv < n; ++lv) {
      // Swap read and write buffers
      std::swap(key_read, key_write);
      const int end = 1 << (lv + 1);
      const int ph = parts(end / 2), pc = parts(end);
      dpf_breadth_first_level_hash_kernel<<<n_blocks(ph), n_threads_breadth_parallel>>>(dsum, key_read, DPF_BREADTH_PARALLEL_HASHES, end / 2, D, ph); CKC(cudaGetLastError());
      CKC(cudaMemcpy(hsum.data(), dsum, (size_t)B * ph * 16, cudaMemcpyDeviceToHost));
      // the level's codeword exchange: each party sends its share (128 b per DPF); peer share = 0 in this bench
      ++exch; exch_bytes += (long long)B * 16;
      for (int b = 0; b < B; ++b) { uint128_t_gpu v = dlt[(size_t)b * n + lv]; for (int q = 0; q < ph; ++q) v = xor_uint128(v, hsum[(size_t)b * ph + q]); hcw[b] = v; }
      CKC(cudaMemcpy(dcw, hcw.data(), (size_t)B * 16, cudaMemcpyHostToDevice));
      dpf_breadth_first_level_kernel<<<n_blocks(pc), n_threads_breadth_parallel>>>(dcw, key_read, DPF_BREADTH_PARALLEL_HASHES, key_write, end, D, pc); CKC(cudaGetLastError());
    }
    return key_write;
  };
  double best = 1e30, be = 0, bs = 0, bc = 0, mean = 0;
  for (int it = 0; it < iters; ++it) {
    exch = 0; exch_bytes = 0; double e_ms = 0, s_ms = 0, c_ms = 0;
    for (int blk = 0; blk < nblk; ++blk) {
      auto b0 = now(); uint128_t_gpu* lv = expand(); CKC(cudaDeviceSynchronize());
      auto b1 = now();
      const int po = parts(D);
      pcg_output_sum_kernel<<<n_blocks(po), n_threads_breadth_parallel>>>(os, lv, B, (int)D, D, po); CKC(cudaGetLastError());
      CKC(cudaMemcpy(psum.data(), os, (size_t)2 * B * po * 8, cudaMemcpyDeviceToHost)); CKC(cudaDeviceSynchronize());
      for (int b = 0; b < B; ++b) { uint64_t sc = 0, st = 0; for (int q = 0; q < po; ++q) { sc = pcg_add_mod(sc, psum[(size_t)b * po + q]); st += psum[(size_t)B * po + (size_t)b * po + q]; } sums[b] = sc; sums[B + b] = st; }
      auto b2 = now();                                   // the block's two Beaver opens happen here (no delay injected)
      CKC(cudaMemcpy(ocw, CW.data(), (size_t)B * 8, cudaMemcpyHostToDevice)); CKC(cudaMemset(dg, 0, (size_t)gN * 8));
      pcg_output_scatter_kernel<<<n_blocks(po), n_threads_breadth_parallel>>>(dg, ocw, lv, t, gN, (int)D, D, po); CKC(cudaGetLastError());
      CKC(cudaMemcpy(g.data(), dg, (size_t)gN * 8, cudaMemcpyDeviceToHost)); CKC(cudaDeviceSynchronize());
      auto b3 = now(); e_ms += ms(b0, b1); s_ms += ms(b1, b2); c_ms += ms(b2, b3);
    }
    const double tot = e_ms + s_ms + c_ms; mean += tot / iters;
    if (tot < best) { best = tot; be = e_ms; bs = s_ms; bc = c_ms; }
  }
  uint64_t fp = 0; for (int i = 0; i < gN; ++i) fp = fp * 0x9E3779B97F4A7C15ULL + g[i];
  uint64_t fs = 0; for (int b = 0; b < 2 * B; ++b) fs = fs * 0x9E3779B97F4A7C15ULL + sums[b];
  const long long leaves = (long long)B * (long long)D * nblk;
  std::printf("RESULT c=%d t=%d logN=%d B=%d n=%d blocks=%d leaves=%lld expand=%.4f convert=%.4f total=%.4f mean_total=%.4f ns_per_leaf=%.5f exch=%lld exch_bytes=%lld fp=%016llx sums_fp=%016llx STATUS=OK\n",
              c, t, logN, B, n, nblk, leaves, be, bs + bc, best, mean, best * 1e6 / (double)leaves, exch, exch_bytes, (unsigned long long)fp, (unsigned long long)fs);
  return 0;
}
