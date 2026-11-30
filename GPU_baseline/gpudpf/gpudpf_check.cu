// Correctness of the baseline's kernels (gpudpf_kernels.cuh) against GPU-DPF's own key generation and CPU evaluation
// (dpf_base/dpf.h): real DPF keys for both servers, expanded level by level on the GPU with the keys' codewords.
//   1. every leaf of both servers == GPU-DPF's EvaluateFlat (breadth-first leaf e <-> index bitreverse(e))
//   2. server 0 - server 1 == beta at alpha, 0 elsewhere (mod 2^128)
//   3. per-level child sums (gd_prf_level partials + gd_fold) == CPU sums
//   4. output layer (gd_out_sum / gd_out_fold / gd_out_scatter) on those leaves == scalar CPU
// Prints one line per test and GATE=PASS / GATE=FAIL.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "gpudpf_kernels.cuh"
#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
static uint32_t brev(uint32_t x, int bits) { uint32_t r = 0; for (int i = 0; i < bits; ++i) r |= ((x >> i) & 1u) << (bits - 1 - i); return r; }

static long run(int depth, int B, int t) {
  const size_t D = (size_t)1 << depth; const int N = (int)D; long bad[4] = {0, 0, 0, 0};
  std::mt19937 gen(1234 + depth * 131 + B);
  std::vector<SeedsCodewordsFlat> K[2]; K[0].resize(B); K[1].resize(B); std::vector<int> alpha(B); std::vector<uint128_t> beta(B);
  for (int b = 0; b < B; ++b) {
    alpha[b] = (int)(gen() % N); beta[b] = ((uint128_t)gen() << 64) | gen() | 1;
    SeedsCodewords* s = GenerateSeedsAndCodewordsLog(alpha[b], beta[b], N, gen, CHACHA);
    FlattenCodewords(s, 0, &K[0][b]); FlattenCodewords(s, 1, &K[1][b]);
    if (K[0][b].depth != depth) { std::printf("unexpected key depth %d\n", K[0][b].depth); std::exit(2); }
  }
  uint128_t_gpu *cur, *nxt, *partials, *dsums, *dcw; uint64_t *op, *os, *ocw, *dg;
  const size_t max_bpi = std::max<size_t>(1, (D / 2) / GD_TPB); const int TPBS = 256; const int nparts = (int)std::min<size_t>((D + TPBS - 1) / TPBS, 1024); const int gN = (int)(t * (D / 2));
  CKC(cudaMalloc(&cur, (size_t)B * D * 16)); CKC(cudaMalloc(&nxt, (size_t)B * D * 16)); CKC(cudaMalloc(&partials, (size_t)B * max_bpi * 32)); CKC(cudaMalloc(&dsums, (size_t)B * 32)); CKC(cudaMalloc(&dcw, (size_t)B * 64));
  CKC(cudaMalloc(&op, (size_t)2 * B * nparts * 8)); CKC(cudaMalloc(&os, (size_t)2 * B * 8)); CKC(cudaMalloc(&ocw, (size_t)B * 8)); CKC(cudaMalloc(&dg, (size_t)gN * 8));
  std::vector<std::vector<uint128_t>> leaves(2, std::vector<uint128_t>((size_t)B * D));
  for (int srv = 0; srv < 2; ++srv) {
    std::vector<uint128_t_gpu> roots(B), hcw((size_t)B * 4), hs((size_t)B * 2), out((size_t)B * D);
    std::vector<std::vector<uint128_t>> front(B);
    for (int b = 0; b < B; ++b) { roots[b] = uint128_gpu_from(K[srv][b].last_keys[0]); front[b].assign(1, K[srv][b].last_keys[0]); }
    uint128_t_gpu *a = cur, *z = nxt; size_t sz = 1;
    CKC(cudaMemcpy2D(a, D * 16, roots.data(), 16, 16, (size_t)B, cudaMemcpyHostToDevice));
    for (int lv = 0; lv < depth; ++lv) {
      const int i = depth - 1 - lv, bpi = (int)std::max<size_t>(1, sz / GD_TPB);
      for (int b = 0; b < B; ++b) for (int idx = 0; idx < 2; ++idx) { hcw[(size_t)b * 4 + idx] = uint128_gpu_from(K[srv][b].cw_1[i * 2 + idx]); hcw[(size_t)b * 4 + 2 + idx] = uint128_gpu_from(K[srv][b].cw_2[i * 2 + idx]); }
      gd_prf_level<<<(unsigned)((size_t)B * bpi), GD_TPB>>>(a, z, partials, (int)sz, bpi, D); CKC(cudaGetLastError());
      gd_fold<<<B, GD_TPB>>>(partials, dsums, bpi); CKC(cudaGetLastError());
      CKC(cudaMemcpy(hs.data(), dsums, (size_t)B * 32, cudaMemcpyDeviceToHost));
      CKC(cudaMemcpy(dcw, hcw.data(), (size_t)B * 64, cudaMemcpyHostToDevice));
      gd_correct<<<(unsigned)(((size_t)B * sz + GD_TPB - 1) / GD_TPB), GD_TPB>>>(a, z, dcw, B, (int)sz, D); CKC(cudaGetLastError());
      for (int b = 0; b < B; ++b) {        // CPU: the same level with GPU-DPF's CPU PRF
        std::vector<uint128_t> nx(2 * sz); uint128_t s2[2] = {0, 0};
        for (size_t j = 0; j < sz; ++j) for (int idx = 0; idx < 2; ++idx) {
          const uint128_t key = front[b][j], v = chacha20_12(key, idx); s2[idx] += v;
          nx[2 * j + idx] = v + ((key & 1) == 0 ? K[srv][b].cw_1 : K[srv][b].cw_2)[i * 2 + idx];
        }
        bad[2] += (uint128_from_gpu(hs[(size_t)b * 2]) != s2[0]) + (uint128_from_gpu(hs[(size_t)b * 2 + 1]) != s2[1]);
        front[b].swap(nx);
      }
      std::swap(a, z); sz <<= 1;
    }
    CKC(cudaMemcpy2D(out.data(), D * 16, a, D * 16, D * 16, (size_t)B, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) for (size_t e = 0; e < D; ++e) {
      const uint128_t got = uint128_from_gpu(out[(size_t)b * D + e]); leaves[srv][(size_t)b * D + e] = got;
      bad[0] += got != EvaluateFlat(&K[srv][b], (int)brev((uint32_t)e, depth), CHACHA);
    }
    // output layer on this server's leaves
    std::vector<uint64_t> CW(B), sums((size_t)2 * B), g((size_t)gN), gr((size_t)gN, 0);
    for (int b = 0; b < B; ++b) CW[b] = (0xABCDEFULL * (b + 1)) % GD_P;
    const dim3 grid(nparts, B);
    gd_out_sum<<<grid, TPBS, 2 * TPBS * 8>>>(a, op, D, nparts); CKC(cudaGetLastError());
    gd_out_fold<<<B, TPBS, 2 * TPBS * 8>>>(op, os, nparts, B); CKC(cudaGetLastError());
    CKC(cudaMemcpy(sums.data(), os, (size_t)2 * B * 8, cudaMemcpyDeviceToHost));
    CKC(cudaMemcpy(ocw, CW.data(), (size_t)B * 8, cudaMemcpyHostToDevice)); CKC(cudaMemset(dg, 0, (size_t)gN * 8));
    gd_out_scatter<<<grid, TPBS>>>(a, ocw, dg, D, t, gN); CKC(cudaGetLastError());
    CKC(cudaMemcpy(g.data(), dg, (size_t)gN * 8, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
      uint64_t sC = 0, sT = 0; const size_t pos_base = (size_t)(b / t + b % t) * (D >> 1);
      for (size_t d = 0; d < D; ++d) {
        const uint128_t l = leaves[srv][(size_t)b * D + d]; const uint64_t C = gd_out_c((uint32_t)l, (uint32_t)(l >> 32), (uint32_t)(l >> 64), (uint32_t)(l >> 96));
        sC = gd_madd(sC, C); sT += (uint64_t)(l & 1); uint64_t y = (l & 1) ? gd_madd(C, CW[b]) : C; if (y == 0) continue;
        size_t pos = pos_base + d; if (pos >= (size_t)gN) { pos -= gN; y = GD_P - y; }
        gr[pos] = gd_madd(gr[pos], y);
      }
      bad[3] += (sC != sums[b]) + (sT != sums[B + b]);
    }
    for (int i = 0; i < gN; ++i) bad[3] += g[i] != gr[i];
  }
  for (int b = 0; b < B; ++b) for (size_t e = 0; e < D; ++e) {
    const uint128_t diff = leaves[0][(size_t)b * D + e] - leaves[1][(size_t)b * D + e];
    bad[1] += diff != ((int)brev((uint32_t)e, depth) == alpha[b] ? beta[b] : (uint128_t)0);
  }
  std::printf("depth=%2d instances=%4d: leaves vs EvaluateFlat %ld bad | point function %ld bad | level sums %ld bad | output layer %ld bad\n", depth, B, bad[0], bad[1], bad[2], bad[3]);
  cudaFree(cur); cudaFree(nxt); cudaFree(partials); cudaFree(dsums); cudaFree(dcw); cudaFree(op); cudaFree(os); cudaFree(ocw); cudaFree(dg);
  return bad[0] + bad[1] + bad[2] + bad[3];
}

int main() {
  long bad = 0;
  bad += run(4, 16, 4); bad += run(9, 16, 4); bad += run(12, 16, 4); bad += run(10, 64, 8); bad += run(14, 16, 4);
  std::printf(bad == 0 ? "GATE=PASS\n" : "GATE=FAIL\n");
  return bad != 0;
}
