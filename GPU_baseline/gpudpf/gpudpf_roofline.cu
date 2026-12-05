// Roofline of the GPU baseline's DPF stage (dpf_breadth_first_halftree.cu, the kernels of gpudpf_baseline.cu, unmodified).
//   --roofs                    the GPU's two roofs, measured:
//       memory  : bytes moved per second by a copy kernel (16-B elements, one per thread, read + write counted), by
//                 cudaMemcpy device -> device, by cudaMemset (write only) and by a read-only kernel (a thread block
//                 XORs K x 256 consecutive elements, K = 64, 1024, 4096; one 16-B write per thread; read bytes
//                 counted); two arrays of 2^k elements, as large as 40% of the free memory allows (at most 2^31
//                 elements each); the roof is the largest of these
//       compute : ChaCha8 blocks per second of the baseline's own PRF with no memory traffic (inputs made in registers,
//                 one 16-B write per thread and 256 blocks): H = chacha8_gpu, and H' + mod p = pcg_convert
//   --compute                  the device's SM count and resident threads, and the PRF kernels' block rate against the
//       number of thread blocks launched (saturation of the compute units)
//   --t T --logN L [--iters I]  one point: one block of t^2 DPFs of 2N/t leaves (gpudpf_baseline.cu's flow, same inputs,
//       same fingerprint as `gpudpf_baseline --c 1 --t T --logN L`), with the GPU synchronised around every kernel:
//       kernel-only time per kernel family (level hash, level children, output sums, output scatter); the host side of
//       the exchanges (copies of the partial sums and codewords) is not in these times, `wall` has everything.
// ChaCha8 blocks and bytes per kernel family, as the kernels' code moves them (16-B keys):
//   level hash     : per node   1 block, reads the key 16 B, writes the hash 16 B
//   level children : per parent 0 blocks, reads the key 16 B and the hash 16 B, writes two children 32 B
//   output sums    : per leaf   1 block, reads the leaf 16 B
//   output scatter : per leaf   1 block, reads the leaf 16 B; accumulates into g, 2 t leaves per 8-B element of g
//                    (g read and written once: 16 B per element of g, N elements)
// => tree expansion 1 block / 96 B per node (a tree of D leaves has D - 1 nodes with children), output layer 2 blocks
//    per leaf and 32 B per leaf + 16 B per element of g, whole DPF the sum.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "dpf_breadth_first_halftree.cu"

#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

__global__ void roof_copy_kernel(uint128_t_gpu* dst, const uint128_t_gpu* src) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  dst[i] = src[i];
}

// read only: thread block b XORs the K * 256 consecutive elements from b * K * 256 (256 at a time, as the baseline's
// kernels scan a level), one result per thread
__global__ void roof_read_kernel(uint128_t_gpu* out, const uint128_t_gpu* src, int K) {
  const size_t base = (size_t)blockIdx.x * K * blockDim.x;
  uint128_t_gpu acc = {0};
  for (int k = 0; k < K; ++k) acc = xor_uint128(acc, src[base + (size_t)k * blockDim.x + threadIdx.x]);
  out[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// K ChaCha8 blocks per thread on inputs made from the thread index (no loads), XOR of the results stored once
__global__ void roof_chacha_kernel(uint128_t_gpu* out, int K) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint128_t_gpu acc = {0}, key;
  key.x = (uint32_t)i; key.y = (uint32_t)(i >> 32) ^ 0x9e3779b9u; key.w = 0x85ebca6bu;
  for (int k = 0; k < K; ++k) { key.z = (uint32_t)k; acc = xor_uint128(acc, chacha8_gpu(key, 0, 0)); }
  out[i] = acc;
}

// the same with the output-layer conversion (H' and the reduction mod P)
__global__ void roof_convert_kernel(uint64_t* out, int K) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t acc = 0; uint128_t_gpu key;
  key.x = (uint32_t)i; key.y = (uint32_t)(i >> 32) ^ 0x9e3779b9u; key.w = 0x85ebca6bu;
  for (int k = 0; k < K; ++k) { key.z = (uint32_t)k; acc = pcg_add_mod(acc, pcg_convert(key)); }
  out[i] = acc;
}

static auto now() { return std::chrono::steady_clock::now(); }
template <class A, class B> static double ms(A x, B y) { return std::chrono::duration<double, std::milli>(y - x).count(); }

static int roofs(int iters) {
  size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
  size_t M = (size_t)1 << 31;                           // elements of 16 B per array
  while (M > ((size_t)1 << 24) && (double)M * 32 > 0.4 * (double)freeb) M >>= 1;
  std::printf("ROOF kind=setup elements=%zu bytes_per_array=%.3f GiB free=%.2f GiB\n", M, (double)M * 16 / (1ull << 30), (double)freeb / (1ull << 30));
  const int TPB = DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK;
  uint128_t_gpu *a = nullptr, *b = nullptr;
  CKC(cudaMalloc(&a, M * 16)); CKC(cudaMalloc(&b, M * 16));
  CKC(cudaMemset(a, 1, M * 16)); CKC(cudaMemset(b, 2, M * 16)); CKC(cudaDeviceSynchronize());
  double copy = 1e30, cpy = 1e30, set = 1e30, rdo[3] = {1e30, 1e30, 1e30};
  const int RK[3] = {64, 1024, 4096}; uint128_t_gpu* ro = nullptr; CKC(cudaMalloc(&ro, M / RK[0] * 16));
  for (int it = 0; it < iters + 1; ++it) {              // first iteration = warm-up
    auto t0 = now(); roof_copy_kernel<<<(unsigned)(M / TPB), TPB>>>(b, a); CKC(cudaGetLastError()); CKC(cudaDeviceSynchronize());
    auto t1 = now(); CKC(cudaMemcpy(a, b, M * 16, cudaMemcpyDeviceToDevice)); CKC(cudaDeviceSynchronize());
    auto t2 = now(); CKC(cudaMemset(b, it, M * 16)); CKC(cudaDeviceSynchronize());
    auto t3 = now();
    if (it) { copy = std::min(copy, ms(t0, t1)); cpy = std::min(cpy, ms(t1, t2)); set = std::min(set, ms(t2, t3)); }
    for (int v = 0; v < 3; ++v) {
      auto r0 = now(); roof_read_kernel<<<(unsigned)(M / RK[v] / TPB), TPB>>>(ro, a, RK[v]); CKC(cudaGetLastError()); CKC(cudaDeviceSynchronize());
      if (it) rdo[v] = std::min(rdo[v], ms(r0, now()));
    }
  }
  const double gb = (double)M * 16 / 1e9;
  std::printf("ROOF kind=memory name=copy_kernel bytes_per_elem=32 gbytes=%.3f ms=%.4f GB_per_s=%.2f\n", 2 * gb, copy, 2 * gb / copy * 1e3);
  std::printf("ROOF kind=memory name=memcpy_d2d bytes_per_elem=32 gbytes=%.3f ms=%.4f GB_per_s=%.2f\n", 2 * gb, cpy, 2 * gb / cpy * 1e3);
  std::printf("ROOF kind=memory name=memset bytes_per_elem=16 gbytes=%.3f ms=%.4f GB_per_s=%.2f\n", gb, set, gb / set * 1e3);
  for (int v = 0; v < 3; ++v) std::printf("ROOF kind=memory name=read_kernel_k%d bytes_per_elem=16 gbytes=%.3f ms=%.4f GB_per_s=%.2f\n", RK[v], gb, rdo[v], gb / rdo[v] * 1e3);
  const size_t T = (size_t)1 << 22; const int K = 256;   // 2^30 blocks per launch
  uint64_t* o64 = reinterpret_cast<uint64_t*>(b);
  double h = 1e30, hp = 1e30;
  for (int it = 0; it < iters + 1; ++it) {
    auto t0 = now(); roof_chacha_kernel<<<(unsigned)(T / TPB), TPB>>>(a, K); CKC(cudaGetLastError()); CKC(cudaDeviceSynchronize());
    auto t1 = now(); roof_convert_kernel<<<(unsigned)(T / TPB), TPB>>>(o64, K); CKC(cudaGetLastError()); CKC(cudaDeviceSynchronize());
    auto t2 = now();
    if (it) { h = std::min(h, ms(t0, t1)); hp = std::min(hp, ms(t1, t2)); }
  }
  const double blocks = (double)T * K;
  std::printf("ROOF kind=compute name=chacha8 blocks=%.0f ms=%.4f Gblocks_per_s=%.3f\n", blocks, h, blocks / h / 1e6);
  std::printf("ROOF kind=compute name=chacha8_convert blocks=%.0f ms=%.4f Gblocks_per_s=%.3f\n", blocks, hp, blocks / hp / 1e6);
  // the outputs are read back so that neither kernel is dead code
  std::vector<uint128_t_gpu> ha(4); std::vector<uint64_t> hb(4);
  CKC(cudaMemcpy(ha.data(), a, 64, cudaMemcpyDeviceToHost)); CKC(cudaMemcpy(hb.data(), o64, 32, cudaMemcpyDeviceToHost));
  std::printf("ROOF kind=check chacha8=%08x%08x%08x%08x convert=%016llx\n", ha[1].w, ha[1].z, ha[1].y, ha[1].x, (unsigned long long)hb[1]);
  return 0;
}

// --compute: are all of the GPU's compute units busy?  The device's SM count and resident-thread capacity, then the PRF
// kernels of --roofs launched with 1, 2, 4, .. thread blocks of 256 threads (no memory traffic): the block rate must
// stop growing once every SM is occupied.
static int compute_use(int iters) {
  // device attributes, not cudaDeviceProp's fields: CUDA 13.0 removed several of those (the B200 job's build of this file
  // failed with clockRate / regsPerMultiprocessor printed here); cudaDeviceProp is read for the name only
  cudaDeviceProp pr; CKC(cudaGetDeviceProperties(&pr, 0)); int sms = 0, tps = 0;
  CKC(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0)); CKC(cudaDeviceGetAttribute(&tps, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
  const int TPB = DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK; const long cap = (long)sms * tps;
  std::printf("DEVICE name=%s sm_count=%d max_threads_per_sm=%d resident_threads=%ld resident_blocks_of_%d=%ld\n", pr.name, sms, tps, cap, TPB, cap / TPB);
  const size_t TMAX = (size_t)1 << 24; uint128_t_gpu* a = nullptr; uint64_t* o = nullptr;
  CKC(cudaMalloc(&a, TMAX * 16)); CKC(cudaMalloc(&o, TMAX * 8));
  for (size_t nb = 1; nb * TPB <= TMAX; nb *= 2) {
    const size_t T = nb * TPB; const int K = (int)std::min<size_t>(16384, std::max<size_t>(256, ((size_t)1 << 30) / T));
    double h = 1e30, hp = 1e30;
    for (int it = 0; it < iters + 1; ++it) {
      auto t0 = now(); roof_chacha_kernel<<<(unsigned)nb, TPB>>>(a, K); CKC(cudaGetLastError()); CKC(cudaDeviceSynchronize());
      auto t1 = now(); roof_convert_kernel<<<(unsigned)nb, TPB>>>(o, K); CKC(cudaGetLastError()); CKC(cudaDeviceSynchronize());
      auto t2 = now(); if (it) { h = std::min(h, ms(t0, t1)); hp = std::min(hp, ms(t1, t2)); }
    }
    const double blocks = (double)T * K;
    std::printf("SAT thread_blocks=%zu threads=%zu K=%d chacha8_Gblocks_per_s=%.3f convert_Gblocks_per_s=%.3f\n", nb, T, K, blocks / h / 1e6, blocks / hp / 1e6);
  }
  return 0;
}

int main(int argc, char** argv) {
  int t = 16, logN = 23, iters = 5, target_blocks = 4096; bool do_roofs = false, do_compute = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--roofs")) { do_roofs = true; continue; }
    if (!strcmp(argv[i], "--compute")) { do_compute = true; continue; }
    if (i + 1 >= argc) { std::printf("missing value for %s\n", argv[i]); return 2; }
    if (!strcmp(argv[i], "--t")) t = atoi(argv[++i]); else if (!strcmp(argv[i], "--logN")) logN = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--target-blocks")) target_blocks = atoi(argv[++i]);
    else { std::printf("unknown argument %s\n", argv[i]); return 2; }
  }
  cudaFree(0);
  if (do_roofs) return roofs(iters);
  if (do_compute) return compute_use(iters);
  int tlog = 0; while ((1 << tlog) < t) ++tlog;
  const int n = logN + 1 - tlog, B = t * t; const size_t D = (size_t)1 << n; const int gN = (int)(t * (D / 2));
  size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
  const double need_gb = ((double)B * D * 16 * 2.5 + (double)gN * 8) / (1ull << 30);
  // thread blocks per DPF, as gpudpf_baseline.cu (4096 thread blocks in a launch; --target-blocks: another count, for the
  // check that more thread blocks do not make the kernels faster)
  const int DPF_TARGET_BLOCKS = target_blocks, PT = std::max(1, DPF_TARGET_BLOCKS / B);
  auto parts = [&](size_t nodes) { return (int)std::min<size_t>((size_t)PT, std::max<size_t>(1, (nodes + DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK - 1) / DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK)); };
  uint128_t_gpu *dsum = nullptr, *dcw = nullptr; uint64_t *os = nullptr, *ocw = nullptr, *dg = nullptr;
  auto mk = [](auto& p, size_t bytes) { return cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess; };
  if (need_gb * 1.02 + 0.3 > (double)freeb / (1ull << 30) || !(dpf_breadth_first_initialize(B, D) && mk(dsum, (size_t)B * PT * 16) && mk(dcw, (size_t)B * 16) &&
        mk(os, (size_t)2 * B * PT * 8) && mk(ocw, (size_t)B * 8) && mk(dg, (size_t)gN * 8))) {
    std::printf("POINT t=%d logN=%d STATUS=OOM_SKIP\n", t, logN); return 0;
  }
  // inputs of gpudpf_baseline.cu
  std::vector<uint128_t_gpu> roots(B), dlt((size_t)B * n), hsum((size_t)B * PT), hcw(B);
  for (int b = 0; b < B; ++b) roots[b] = uint128_gpu_from(((uint128_t)(uint64_t)(b + 1) << 64) | (uint128_t)(0x9e3779b97f4a7c15ULL * (uint64_t)(b + 1)));
  for (size_t i = 0; i < dlt.size(); ++i) dlt[i] = uint128_gpu_from(((uint128_t)(uint64_t)i << 64) | (uint128_t)(0x1234567ULL * (uint64_t)(i + 1)));
  std::vector<uint64_t> CW(B), sums((size_t)2 * B), psum((size_t)2 * B * PT), g((size_t)gN);
  for (int b = 0; b < B; ++b) CW[b] = (0xABCDEFULL * (uint64_t)(b + 1)) % PCG_P;
  const dim3 n_threads_breadth_parallel(DPF_BREADTH_PARALLEL_THREADS_PER_BLOCK);
  auto n_blocks = [&](int p) { return dim3((unsigned)(B / DPF_BREADTH_PARALLEL_DPFS_PER_BLOCK * p)); };
  double best = 1e30, bh = 0, bl = 0, bs = 0, bc = 0, bw = 0;
  for (int it = 0; it < iters; ++it) {
    double h_ms = 0, l_ms = 0, s_ms = 0, c_ms = 0; auto w0 = now();
    uint128_t_gpu *key_write = DPF_BREADTH_PARALLEL_KEYS_1, *key_read = DPF_BREADTH_PARALLEL_KEYS_2;
    CKC(cudaMemcpy2D(key_write, D * sizeof(uint128_t_gpu), roots.data(), sizeof(uint128_t_gpu), sizeof(uint128_t_gpu), (size_t)B, cudaMemcpyHostToDevice));
    for (int lv = 0; lv < n; ++lv) {
      std::swap(key_read, key_write);
      const int end = 1 << (lv + 1);
      const int ph = parts(end / 2), pc = parts(end);
      CKC(cudaDeviceSynchronize()); auto t0 = now();
      dpf_breadth_first_level_hash_kernel<<<n_blocks(ph), n_threads_breadth_parallel>>>(dsum, key_read, DPF_BREADTH_PARALLEL_HASHES, end / 2, D, ph); CKC(cudaGetLastError());
      CKC(cudaDeviceSynchronize()); auto t1 = now(); h_ms += ms(t0, t1);
      CKC(cudaMemcpy(hsum.data(), dsum, (size_t)B * ph * 16, cudaMemcpyDeviceToHost));
      for (int b = 0; b < B; ++b) { uint128_t_gpu v = dlt[(size_t)b * n + lv]; for (int q = 0; q < ph; ++q) v = xor_uint128(v, hsum[(size_t)b * ph + q]); hcw[b] = v; }
      CKC(cudaMemcpy(dcw, hcw.data(), (size_t)B * 16, cudaMemcpyHostToDevice));
      CKC(cudaDeviceSynchronize()); auto t2 = now();
      dpf_breadth_first_level_kernel<<<n_blocks(pc), n_threads_breadth_parallel>>>(dcw, key_read, DPF_BREADTH_PARALLEL_HASHES, key_write, end, D, pc); CKC(cudaGetLastError());
      CKC(cudaDeviceSynchronize()); l_ms += ms(t2, now());
    }
    uint128_t_gpu* lv = key_write; const int po = parts(D);
    auto t0 = now();
    pcg_output_sum_kernel<<<n_blocks(po), n_threads_breadth_parallel>>>(os, lv, B, (int)D, D, po); CKC(cudaGetLastError());
    CKC(cudaDeviceSynchronize()); s_ms = ms(t0, now());
    CKC(cudaMemcpy(psum.data(), os, (size_t)2 * B * po * 8, cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) { uint64_t sc = 0, st = 0; for (int q = 0; q < po; ++q) { sc = pcg_add_mod(sc, psum[(size_t)b * po + q]); st += psum[(size_t)B * po + (size_t)b * po + q]; } sums[b] = sc; sums[B + b] = st; }
    CKC(cudaMemcpy(ocw, CW.data(), (size_t)B * 8, cudaMemcpyHostToDevice)); CKC(cudaMemset(dg, 0, (size_t)gN * 8));
    CKC(cudaDeviceSynchronize()); auto t2 = now();
    pcg_output_scatter_kernel<<<n_blocks(po), n_threads_breadth_parallel>>>(dg, ocw, lv, t, gN, (int)D, D, po); CKC(cudaGetLastError());
    CKC(cudaDeviceSynchronize()); c_ms = ms(t2, now());
    CKC(cudaMemcpy(g.data(), dg, (size_t)gN * 8, cudaMemcpyDeviceToHost));
    const double wall = ms(w0, now()), tot = h_ms + l_ms + s_ms + c_ms;
    if (tot < best) { best = tot; bh = h_ms; bl = l_ms; bs = s_ms; bc = c_ms; bw = wall; }
  }
  uint64_t fp = 0; for (int i = 0; i < gN; ++i) fp = fp * 0x9E3779B97F4A7C15ULL + g[i];
  const double leaves = (double)B * (double)D, nodes = (double)B * (double)(D - 1);
  std::printf("POINT t=%d logN=%d B=%d n=%d leaves=%.0f nodes=%.0f g_elems=%d hash_ms=%.4f level_ms=%.4f sum_ms=%.4f scatter_ms=%.4f kernel_ms=%.4f wall_ms=%.4f fp=%016llx tblocks=%d STATUS=OK\n",
              t, logN, B, n, leaves, nodes, gN, bh, bl, bs, bc, best, bw, (unsigned long long)fp, DPF_TARGET_BLOCKS);
  return 0;
}
