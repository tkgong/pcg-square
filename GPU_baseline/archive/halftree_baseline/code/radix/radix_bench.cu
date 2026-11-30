// GPU baseline DPF with a per-level arity (mixed radix) and a wide leaf, same half-tree protocol and kernels as
// common/dpf_gpu.cu + common/leaf_convert_cuda.cu (which stay untouched):
//   level i, width w_i (arity m = 2^w_i): m-1 hashed children (chunks of the ChaCha8 keystream, key = parent, counter =
//     chunk/4) + the XOR-fold child; one correction-word exchange of B*(m-1) blocks per level.
//   leaf width A: every leaf seed yields A field elements, element j = 64-bit word j of the H' keystream (key = seed,
//     nonce = OUT_DOMAIN, counter = j/8) mod P; the control bit is the seed's lsb; the output correction word is a vector
//     of A elements per instance.  A = 1 is the production output layer.
// Shape of one expansion as in e2e_full_bench.cu: c^2 blocks of t^2 instances, 2N/t output elements per instance, one
// block resident at a time; the NTT is not part of this bench.
//   --widths w0,w1,...   top -> bottom, sum(w) + log2(A) = log2(2N/t), 1 <= w <= 6
//   --conv 1|2           two-pass (H' in the sum pass and again in the scatter pass) | single-hash (tau byte per seed)
//   --prf 0|1|2|3        tree PRF: 0 = the baseline's (ChaCha8, one keystream block per 4 hashed children, the last child is
//                        the XOR fold); the others cost the tree the way GPU-DPF's kernels do (github.com/facebookresearch/
//                        GPU-DPF, dpf_gpu/prf/prf.cu: one PRF call = one block per child, 128 of its 512 bits used):
//                        1 = one block per hashed child, the fold child kept; 2 = one block for every child, no fold child
//                        (GPU-DPF computes both children by the PRF); 3 = 2 with 12 rounds (GPU-DPF's chacha20_12_gpu).
//                        Modes 1-3 are timing variants of the tree PRF only; the leaf conversion is unchanged.
//   --check              small sizes: g against a scalar CPU implementation of the same construction
//   --ref                uniform widths (w <= 4, w | n) and A = 1: g against the production kernels, bit-exact
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/dpf_gpu.h"
#include "common/leaf_convert_cuda.h"

using pcg_cuda::DpfBlk;
static const uint64_t P = 4611686018326724609ULL;
static const uint64_t DOM = pcg_cuda::kOutHashDomain;

#define CKC(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

#define QR(a, b, c, d) a += b; d ^= a; d = (d << 16) | (d >> 16); c += d; b ^= c; b = (b << 12) | (b >> 20); \
                       a += b; d ^= a; d = (d << 8) | (d >> 24);  c += d; b ^= c; b = (b << 7) | (b >> 25);
// one ChaCha8 block, key = (k0..k3) || 0^128, 32-bit counter, 64-bit nonce (n0, n1)
template <int DR = 4> __host__ __device__ __forceinline__ void cc8(uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, uint32_t ctr, uint32_t n0, uint32_t n1, uint32_t o[16]) {
    const uint32_t s0 = 0x61707865u, s1 = 0x3320646eu, s2 = 0x79622d32u, s3 = 0x6b206574u;
    uint32_t x0 = s0, x1 = s1, x2 = s2, x3 = s3, x4 = k0, x5 = k1, x6 = k2, x7 = k3, x8 = 0, x9 = 0, x10 = 0, x11 = 0, x12 = ctr, x13 = 0, x14 = n0, x15 = n1;
    for (int i = 0; i < DR; ++i) {
        QR(x0, x4, x8, x12) QR(x1, x5, x9, x13) QR(x2, x6, x10, x14) QR(x3, x7, x11, x15)
        QR(x0, x5, x10, x15) QR(x1, x6, x11, x12) QR(x2, x7, x8, x13) QR(x3, x4, x9, x14)
    }
    o[0] = x0 + s0; o[1] = x1 + s1; o[2] = x2 + s2; o[3] = x3 + s3; o[4] = x4 + k0; o[5] = x5 + k1; o[6] = x6 + k2; o[7] = x7 + k3;
    o[8] = x8; o[9] = x9; o[10] = x10; o[11] = x11; o[12] = x12 + ctr; o[13] = x13; o[14] = x14 + n0; o[15] = x15 + n1;
}
__host__ __device__ __forceinline__ DpfBlk bx(const DpfBlk& a, const DpfBlk& b) { DpfBlk r; r.lo = a.lo ^ b.lo; r.hi = a.hi ^ b.hi; return r; }
__host__ __device__ __forceinline__ uint64_t madd(uint64_t a, uint64_t b) { uint64_t s = a + b; return s >= P ? s - P : s; }
__device__ __forceinline__ void amadd(uint64_t* addr, uint64_t v) {
    auto* a = reinterpret_cast<unsigned long long*>(addr); unsigned long long old = *a, as;
    do { as = old; old = atomicCAS(a, as, madd(static_cast<uint64_t>(as), v)); } while (old != as);
}
// hashed children of one parent.  PM 0: chunk k of the keystream (4 per block); PM >= 1: block k, its first 128 bits
// (PM 1: the nk hashed children; PM 2, 3: all nk + 1 children; PM 3: 6 double rounds)
template <int MAXNK, int PM> __host__ __device__ __forceinline__ void tree_hash(const DpfBlk& p, int nk, DpfBlk h[MAXNK + 1]) {
    const uint32_t k0 = (uint32_t)p.lo, k1 = (uint32_t)(p.lo >> 32), k2 = (uint32_t)p.hi, k3 = (uint32_t)(p.hi >> 32);
    if (PM == 0) {
        for (int blk = 0; blk < (nk + 3) / 4; ++blk) {
            uint32_t o[16]; cc8<4>(k0, k1, k2, k3, (uint32_t)blk, 0, 0, o);
            for (int c = 0; c < 4; ++c) { const int k = blk * 4 + c; if (k < nk) { h[k].lo = (uint64_t)o[4 * c] | ((uint64_t)o[4 * c + 1] << 32); h[k].hi = (uint64_t)o[4 * c + 2] | ((uint64_t)o[4 * c + 3] << 32); } }
        }
    } else {
        for (int k = 0; k < nk + (PM >= 2); ++k) {
            uint32_t o[16]; if (PM == 3) cc8<6>(k0, k1, k2, k3, (uint32_t)k, 0, 0, o); else cc8<4>(k0, k1, k2, k3, (uint32_t)k, 0, 0, o);
            h[k].lo = (uint64_t)o[0] | ((uint64_t)o[1] << 32); h[k].hi = (uint64_t)o[2] | ((uint64_t)o[3] << 32);
        }
    }
}
// A field elements of one leaf seed
template <int A> __host__ __device__ __forceinline__ void leaf_elems(const DpfBlk& s, uint64_t C[A]) {
    const uint32_t k0 = (uint32_t)s.lo, k1 = (uint32_t)(s.lo >> 32), k2 = (uint32_t)s.hi, k3 = (uint32_t)(s.hi >> 32);
    for (int blk = 0; blk < (A + 7) / 8; ++blk) {
        uint32_t o[16]; cc8(k0, k1, k2, k3, (uint32_t)blk, (uint32_t)DOM, (uint32_t)(DOM >> 32), o);
        for (int i = 0; i < 8; ++i) { const int j = blk * 8 + i; if (j < A) C[j] = ((uint64_t)o[2 * i] | ((uint64_t)o[2 * i + 1] << 32)) % P; }
    }
}

// ---- tree kernels: common/dpf_gpu.cu hash_kernel_chacha8 / expand_kernel with the array bound as a parameter ----------
template <int MAXNK, int PM>
__global__ void hash_k(const DpfBlk* __restrict__ cur, DpfBlk* __restrict__ hashed, DpfBlk* __restrict__ my_cws, int B, int sz, int nk, size_t row_cur, size_t row_hashed) {
    extern __shared__ uint8_t smem[]; DpfBlk* s_red = reinterpret_cast<DpfBlk*>(smem);
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)B * sz; const bool active = idx < total;
    int b = 0, j = 0; DpfBlk h_all[MAXNK + 1]; const int hs = nk + (PM >= 2);      // hashes stored per parent
    if (active) {
        b = (int)(idx / sz); j = (int)(idx % sz);
        tree_hash<MAXNK, PM>(cur[b * row_cur + j], nk, h_all);
        for (int k = 0; k < hs; ++k) hashed[b * row_hashed + (size_t)j * hs + k] = h_all[k];
    }
    const bool segmented = sz >= (int)blockDim.x;
    for (int k = 0; k < nk; ++k) {
        DpfBlk h; h.lo = 0; h.hi = 0; if (active) h = h_all[k];
        if (segmented) {
            s_red[threadIdx.x] = h; __syncthreads();
            for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s_red[threadIdx.x] = bx(s_red[threadIdx.x], s_red[threadIdx.x + off]); __syncthreads(); }
            if (threadIdx.x == 0) {
                DpfBlk* dst = &my_cws[(size_t)b * nk + k];
                atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo), (unsigned long long)s_red[0].lo);
                atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi), (unsigned long long)s_red[0].hi);
            }
            __syncthreads();
        } else if (active) {
            DpfBlk* dst = &my_cws[(size_t)b * nk + k];
            atomicXor(reinterpret_cast<unsigned long long*>(&dst->lo), (unsigned long long)h.lo);
            atomicXor(reinterpret_cast<unsigned long long*>(&dst->hi), (unsigned long long)h.hi);
        }
    }
}
template <int MAXNK, int PM>
__global__ void expand_k(const DpfBlk* __restrict__ cur, const DpfBlk* __restrict__ hashed, const DpfBlk* __restrict__ my_cws, const DpfBlk* __restrict__ peer_cws,
                         DpfBlk* __restrict__ nxt, int B, int sz, int m, int nk, size_t row_cur, size_t row_hashed) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (idx >= (size_t)B * sz) return;
    const int b = (int)(idx / sz), j = (int)(idx % sz);
    DpfBlk CW[MAXNK + 1], cwfold; cwfold.lo = 0; cwfold.hi = 0;
    for (int k = 0; k < nk; ++k) { CW[k] = bx(my_cws[(size_t)b * nk + k], peer_cws[(size_t)b * nk + k]); cwfold = bx(cwfold, CW[k]); }
    CW[nk] = cwfold;
    const DpfBlk parent = cur[b * row_cur + j]; const bool t = (parent.lo & 1ULL) != 0;
    DpfBlk* dst = &nxt[b * row_cur + (size_t)j * m]; DpfBlk hfold; hfold.lo = 0; hfold.hi = 0;
    const int hs = nk + (PM >= 2);
    for (int k = 0; k < nk; ++k) { const DpfBlk h = hashed[b * row_hashed + (size_t)j * hs + k]; hfold = bx(hfold, h); dst[k] = t ? bx(h, CW[k]) : h; }
    DpfBlk last = PM >= 2 ? hashed[b * row_hashed + (size_t)j * hs + nk] : bx(hfold, parent); if (t) last = bx(last, CW[nk]);
    dst[m - 1] = last;
}

// ---- output layer, A elements per leaf seed -------------------------------------------------------------------------
// lanes 0..A-1: sum of C_j (mod P), lane A: sum of tau.  partials[(lane * B + b) * nparts + block]
template <int A> __device__ __forceinline__ void reduce_lanes(const uint64_t acc[A + 1], uint64_t* s, uint64_t* partials, int b, int nparts, int B) {
    for (int l = 0; l <= A; ++l) {
        s[threadIdx.x] = acc[l]; __syncthreads();
        for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s[threadIdx.x] = l < A ? madd(s[threadIdx.x], s[threadIdx.x + off]) : s[threadIdx.x] + s[threadIdx.x + off]; __syncthreads(); }
        if (threadIdx.x == 0) partials[((size_t)l * B + b) * nparts + blockIdx.x] = s[0];
        __syncthreads();
    }
}
template <int A>
__global__ void sum_k(const DpfBlk* __restrict__ leaves, uint64_t* __restrict__ partials, size_t Ds, int nparts) {
    extern __shared__ uint64_t s[]; const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x;
    uint64_t acc[A + 1]; for (int l = 0; l <= A; ++l) acc[l] = 0;
    for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
        const DpfBlk leaf = leaves[base + d]; uint64_t C[A]; leaf_elems<A>(leaf, C);
        for (int j = 0; j < A; ++j) acc[j] = madd(acc[j], C[j]);
        acc[A] += leaf.lo & 1;
    }
    reduce_lanes<A>(acc, s, partials, b, nparts, gridDim.y);
}
template <int A>
__global__ void fold_k(const uint64_t* __restrict__ partials, uint64_t* __restrict__ sums, int nparts, int B) {
    extern __shared__ uint64_t s[]; const int b = blockIdx.x;
    for (int l = 0; l <= A; ++l) {
        uint64_t a = 0;
        for (int i = threadIdx.x; i < nparts; i += blockDim.x) { const uint64_t v = partials[((size_t)l * B + b) * nparts + i]; a = l < A ? madd(a, v) : a + v; }
        s[threadIdx.x] = a; __syncthreads();
        for (unsigned off = blockDim.x >> 1; off > 0; off >>= 1) { if (threadIdx.x < off) s[threadIdx.x] = l < A ? madd(s[threadIdx.x], s[threadIdx.x + off]) : s[threadIdx.x] + s[threadIdx.x + off]; __syncthreads(); }
        if (threadIdx.x == 0) sums[(size_t)l * B + b] = s[0];
        __syncthreads();
    }
}
__device__ __forceinline__ void put(uint64_t* g, size_t pos, uint64_t y, int N) { if (y == 0) return; if (pos >= (size_t)N) { pos -= N; y = P - y; } amadd(&g[pos], y); }
// two-pass, pass 2: y = C_j + (tau ? CW[b][j] : 0), party sign, negacyclic fold
template <int A>
__global__ void scatter_k(const DpfBlk* __restrict__ leaves, const uint64_t* __restrict__ cws, uint64_t* __restrict__ g, size_t Ds, int t, int party, int N) {
    const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x;
    const size_t pos_base = (size_t)(b / t + b % t) * ((Ds * A) >> 1);
    uint64_t cw[A]; for (int j = 0; j < A; ++j) cw[j] = cws[(size_t)b * A + j];
    for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
        const DpfBlk leaf = leaves[base + d]; uint64_t C[A]; leaf_elems<A>(leaf, C);
        for (int j = 0; j < A; ++j) { uint64_t y = C[j]; if (leaf.lo & 1) y = madd(y, cw[j]); if (party != 0 && y != 0) y = P - y; put(g, pos_base + d * A + j, y, N); }
    }
}
// single-hash, pass 1: sums + scatter of +-C + tau byte per seed; pass 2: +-tau * CW[b][j]
template <int A>
__global__ void sum_scatter_k(const DpfBlk* __restrict__ leaves, uint64_t* __restrict__ partials, uint8_t* __restrict__ tau, uint64_t* __restrict__ g, size_t Ds, int t, int party, int N, int nparts) {
    extern __shared__ uint64_t s[]; const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x;
    const size_t pos_base = (size_t)(b / t + b % t) * ((Ds * A) >> 1);
    uint64_t acc[A + 1]; for (int l = 0; l <= A; ++l) acc[l] = 0;
    for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
        const DpfBlk leaf = leaves[base + d]; uint64_t C[A]; leaf_elems<A>(leaf, C); const uint8_t tb = leaf.lo & 1;
        acc[A] += tb; tau[base + d] = tb;
        for (int j = 0; j < A; ++j) { acc[j] = madd(acc[j], C[j]); uint64_t y = C[j]; if (party != 0 && y != 0) y = P - y; put(g, pos_base + d * A + j, y, N); }
    }
    reduce_lanes<A>(acc, s, partials, b, nparts, gridDim.y);
}
template <int A>
__global__ void tau_scatter_k(const uint8_t* __restrict__ tau, const uint64_t* __restrict__ cws, uint64_t* __restrict__ g, size_t Ds, int t, int party, int N) {
    const int b = blockIdx.y; const size_t base = (size_t)b * Ds, stride = (size_t)gridDim.x * blockDim.x;
    const size_t pos_base = (size_t)(b / t + b % t) * ((Ds * A) >> 1);
    uint64_t cw[A]; for (int j = 0; j < A; ++j) { cw[j] = cws[(size_t)b * A + j]; if (party != 0 && cw[j] != 0) cw[j] = P - cw[j]; }
    for (size_t d = (size_t)blockIdx.x * blockDim.x + threadIdx.x; d < Ds; d += stride) {
        if (!tau[base + d]) continue;
        for (int j = 0; j < A; ++j) put(g, pos_base + d * A + j, cw[j], N);
    }
}

#define FOR_A(A, CALL) switch (A) { case 1: { CALL(1) } break; case 2: { CALL(2) } break; case 4: { CALL(4) } break; case 8: { CALL(8) } break; case 16: { CALL(16) } break; default: std::printf("bad A\n"); std::exit(2); }

struct Pool {
    DpfBlk *cur = nullptr, *nxt = nullptr, *hashed = nullptr, *dl = nullptr, *my = nullptr, *peer = nullptr;
    uint64_t *partials = nullptr, *sums = nullptr, *cws = nullptr, *g = nullptr; uint8_t* tau = nullptr;
    template <typename T> static bool mk(T*& p, size_t n) { return cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) == cudaSuccess; }
};

static std::vector<int> parse_widths(const char* s) { std::vector<int> w; for (const char* p = s; *p;) { w.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return w; }

int main(int argc, char** argv) {
    int c = 4, t = 16, logN = 20, iters = 3, A = 1, conv = 1, check = 0, ref = 0, prf = 0; std::string ws;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--c") && i + 1 < argc) c = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--t") && i + 1 < argc) t = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--logN") && i + 1 < argc) logN = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--A") && i + 1 < argc) A = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--conv") && i + 1 < argc) conv = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--widths") && i + 1 < argc) ws = argv[++i];
        else if (!strcmp(argv[i], "--prf") && i + 1 < argc) prf = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check")) check = 1;
        else if (!strcmp(argv[i], "--ref")) ref = 1;
    }
    int tlog = 0; while ((1 << tlog) < t) ++tlog;
    int alog = 0; while ((1 << alog) < A) ++alog;
    const int n = logN + 1 - tlog;                       // log2 of the output elements per instance
    std::vector<int> W = ws.empty() ? std::vector<int>(n - alog, 1) : parse_widths(ws.c_str());
    int sw = 0, maxw = 0; for (int w : W) { sw += w; maxw = std::max(maxw, w); if (w < 1 || w > 6) { std::printf("width out of range\n"); return 2; } }
    if (sw + alog != n || (1 << alog) != A) { std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d STATUS=BAD_SHAPE (sum %d + log2 A %d != n %d)\n", c, t, logN, ws.c_str(), A, sw, alog, n); return 0; }
    const int L = (int)W.size(), B = t * t, nblk = c * c; const size_t Ds = (size_t)1 << sw, D = Ds * A; const int gN = (int)(t * (D / 2));
    std::vector<int> off(L + 1, 0); for (int i = 0; i < L; ++i) off[i + 1] = off[i] + (1 << W[i]) - 1;
    const int rowd = off[L], maxnk = (1 << maxw) - 1;
    size_t row_hashed = 1; { size_t sz = 1; for (int i = 0; i < L; ++i) { row_hashed = std::max(row_hashed, sz * ((1u << W[i]) - 1 + (prf >= 2))); sz <<= W[i]; } }
    const int TPBS = 256; size_t nparts = (Ds + TPBS - 1) / TPBS; if (nparts > 1024) nparts = 1024;

    cudaFree(0); size_t freeb = 0, totb = 0; cudaMemGetInfo(&freeb, &totb);
    const double need_gb = ((double)B * Ds * 16 * 2 + (double)B * row_hashed * 16 + (double)B * Ds + (double)gN * 8) / (1ull << 30);
    std::printf("radix c=%d t=%d logN=%d widths=%s A=%d conv=%d | blocks=%d B/blk=%d n=%d levels=%d leaf seeds/inst=%zu | need %.2f GB free %.2f GB\n",
                c, t, logN, ws.c_str(), A, conv, nblk, B, n, L, Ds, need_gb, (double)freeb / (1ull << 30));
    Pool p;
    if (need_gb * 1.02 + 0.3 > (double)freeb / (1ull << 30) ||
        !(Pool::mk(p.cur, (size_t)B * Ds) && Pool::mk(p.nxt, (size_t)B * Ds) && Pool::mk(p.hashed, (size_t)B * row_hashed) && Pool::mk(p.dl, (size_t)B * rowd) && Pool::mk(p.my, (size_t)B * maxnk) &&
          Pool::mk(p.peer, (size_t)B * maxnk) && Pool::mk(p.partials, (size_t)(A + 1) * B * nparts) && Pool::mk(p.sums, (size_t)(A + 1) * B) && Pool::mk(p.cws, (size_t)B * A) && Pool::mk(p.g, (size_t)gN) &&
          Pool::mk(p.tau, conv == 2 ? (size_t)B * Ds : 1))) {
        std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d conv=%d STATUS=OOM_SKIP\n", c, t, logN, ws.c_str(), A, conv); return 0;
    }

    std::vector<DpfBlk> roots(B), dltsft((size_t)B * rowd), hmy((size_t)B * maxnk), hpeer((size_t)B * maxnk);
    for (int b = 0; b < B; ++b) { roots[b].lo = 0x9e3779b97f4a7c15ULL * (b + 1); roots[b].hi = b + 1; }
    for (size_t i = 0; i < dltsft.size(); ++i) { dltsft[i].lo = 0x1234567ULL * (i + 1); dltsft[i].hi = i; }
    std::vector<uint64_t> CW((size_t)B * A), sums((size_t)(A + 1) * B), g((size_t)gN);
    for (size_t i = 0; i < CW.size(); ++i) CW[i] = (0xABCDEFULL * (i + 1)) % P;
    const double rtt_us = std::getenv("PCG_RTT_US") ? atof(std::getenv("PCG_RTT_US")) : 0.0;
    long long exch_n = 0, exch_bytes = 0;
    auto spin = [&](double us) { if (us <= 0.0) return; const auto dl = std::chrono::steady_clock::now() + std::chrono::nanoseconds((long long)(us * 1000.0)); while (std::chrono::steady_clock::now() < dl) {} };
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };

    auto expand = [&]() -> DpfBlk* {
        DpfBlk *cur = p.cur, *nxt = p.nxt;
        CKC(cudaMemcpy2D(cur, Ds * sizeof(DpfBlk), roots.data(), sizeof(DpfBlk), sizeof(DpfBlk), (size_t)B, cudaMemcpyHostToDevice));
        CKC(cudaMemcpy(p.dl, dltsft.data(), dltsft.size() * sizeof(DpfBlk), cudaMemcpyHostToDevice));
        const int TPB = 128; size_t sz = 1;
        for (int i = 0; i < L; ++i) {
            const int m = 1 << W[i], nk = m - 1; const size_t th = (size_t)B * sz, cnt = (size_t)B * nk; const unsigned nb = (unsigned)((th + TPB - 1) / TPB);
            CKC(cudaMemcpy2D(p.my, (size_t)nk * sizeof(DpfBlk), p.dl + off[i], (size_t)rowd * sizeof(DpfBlk), (size_t)nk * sizeof(DpfBlk), (size_t)B, cudaMemcpyDeviceToDevice));
#define HK(MX, PM_) hash_k<MX, PM_><<<nb, TPB, TPB * sizeof(DpfBlk)>>>(cur, p.hashed, p.my, B, (int)sz, nk, Ds, row_hashed)
#define EK(MX, PM_) expand_k<MX, PM_><<<nb, TPB>>>(cur, p.hashed, p.my, p.peer, nxt, B, (int)sz, m, nk, Ds, row_hashed)
#define BY_PRF(K) switch (prf) { case 0: if (nk <= 15) K(15, 0); else K(63, 0); break; case 1: if (nk <= 15) K(15, 1); else K(63, 1); break; \
                                 case 2: if (nk <= 15) K(15, 2); else K(63, 2); break; default: if (nk <= 15) K(15, 3); else K(63, 3); }
            BY_PRF(HK)
            CKC(cudaGetLastError());
            CKC(cudaMemcpy(hmy.data(), p.my, cnt * sizeof(DpfBlk), cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < cnt; ++k) { hpeer[k].lo = 0; hpeer[k].hi = 0; }
            ++exch_n; exch_bytes += (long long)(cnt * sizeof(DpfBlk)); spin(rtt_us);
            CKC(cudaMemcpy(p.peer, hpeer.data(), cnt * sizeof(DpfBlk), cudaMemcpyHostToDevice));
            BY_PRF(EK)
            CKC(cudaGetLastError());
            std::swap(cur, nxt); sz <<= W[i];
        }
        return cur;
    };
    const dim3 grid((unsigned)nparts, B); const size_t sm = (size_t)TPBS * sizeof(uint64_t);
    auto pass1 = [&](const DpfBlk* lv) {
        if (conv == 2) {
            CKC(cudaMemset(p.g, 0, (size_t)gN * 8));
#define C1(A_) sum_scatter_k<A_><<<grid, TPBS, sm>>>(lv, p.partials, p.tau, p.g, Ds, t, 0, gN, (int)nparts); CKC(cudaGetLastError()); fold_k<A_><<<B, TPBS, sm>>>(p.partials, p.sums, (int)nparts, B);
            FOR_A(A, C1)
        } else {
#define C2(A_) sum_k<A_><<<grid, TPBS, sm>>>(lv, p.partials, Ds, (int)nparts); CKC(cudaGetLastError()); fold_k<A_><<<B, TPBS, sm>>>(p.partials, p.sums, (int)nparts, B);
            FOR_A(A, C2)
        }
        CKC(cudaGetLastError());
        CKC(cudaMemcpy(sums.data(), p.sums, sums.size() * 8, cudaMemcpyDeviceToHost));
    };
    auto pass2 = [&](const DpfBlk* lv) {
        CKC(cudaMemcpy(p.cws, CW.data(), CW.size() * 8, cudaMemcpyHostToDevice));
        if (conv == 2) {
#define C3(A_) tau_scatter_k<A_><<<grid, TPBS>>>(p.tau, p.cws, p.g, Ds, t, 0, gN);
            FOR_A(A, C3)
        } else {
            CKC(cudaMemset(p.g, 0, (size_t)gN * 8));
#define C4(A_) scatter_k<A_><<<grid, TPBS>>>(lv, p.cws, p.g, Ds, t, 0, gN);
            FOR_A(A, C4)
        }
        CKC(cudaGetLastError());
        CKC(cudaMemcpy(g.data(), p.g, (size_t)gN * 8, cudaMemcpyDeviceToHost));
    };

    double best = 1e30, be = 0, bs = 0, bc = 0, mean = 0;
    for (int it = 0; it < iters; ++it) {
        exch_n = 0; exch_bytes = 0; double e_ms = 0, s_ms = 0, c_ms = 0;
        for (int blk = 0; blk < nblk; ++blk) {
            auto b0 = now(); const DpfBlk* lv = expand(); CKC(cudaDeviceSynchronize());
            auto b1 = now(); pass1(lv); CKC(cudaDeviceSynchronize());
            auto b2 = now(); spin(rtt_us); spin(rtt_us);
            auto b3 = now(); pass2(lv); CKC(cudaDeviceSynchronize());
            auto b4 = now(); e_ms += ms(b0, b1); s_ms += ms(b1, b2); c_ms += ms(b3, b4);
        }
        const double tot = e_ms + s_ms + c_ms; mean += tot / iters;
        if (tot < best) { best = tot; be = e_ms; bs = s_ms; bc = c_ms; }
    }
    uint64_t fp = 0; for (int i = 0; i < gN; ++i) fp = fp * 0x9E3779B97F4A7C15ULL + g[i];

    std::string st = "OK";
    if (check) {   // scalar CPU implementation of the same construction, one block
        std::vector<uint64_t> gr((size_t)gN, 0);
        for (int b = 0; b < B; ++b) {
            std::vector<DpfBlk> cur(1, roots[b]), nx;
            for (int i = 0; i < L; ++i) {
                const int m = 1 << W[i], nk = m - 1, hs = nk + (prf >= 2); std::vector<DpfBlk> cw(nk), H(cur.size() * hs);
                for (int k = 0; k < nk; ++k) cw[k] = dltsft[(size_t)b * rowd + off[i] + k];
                for (size_t j = 0; j < cur.size(); ++j) {
                    DpfBlk h[64]; if (prf == 0) tree_hash<63, 0>(cur[j], nk, h); else if (prf == 1) tree_hash<63, 1>(cur[j], nk, h); else if (prf == 2) tree_hash<63, 2>(cur[j], nk, h); else tree_hash<63, 3>(cur[j], nk, h);
                    for (int k = 0; k < hs; ++k) H[j * hs + k] = h[k];
                    for (int k = 0; k < nk; ++k) cw[k] = bx(cw[k], h[k]);
                }
                DpfBlk cf; cf.lo = 0; cf.hi = 0; for (int k = 0; k < nk; ++k) cf = bx(cf, cw[k]);          // peer share = 0
                nx.assign(cur.size() * m, DpfBlk());
                for (size_t j = 0; j < cur.size(); ++j) {
                    const bool tb = cur[j].lo & 1; DpfBlk hf; hf.lo = 0; hf.hi = 0;
                    for (int k = 0; k < nk; ++k) { hf = bx(hf, H[j * hs + k]); nx[j * m + k] = tb ? bx(H[j * hs + k], cw[k]) : H[j * hs + k]; }
                    DpfBlk last = prf >= 2 ? H[j * hs + nk] : bx(hf, cur[j]); if (tb) last = bx(last, cf); nx[j * m + m - 1] = last;
                }
                cur.swap(nx);
            }
            const size_t pos_base = (size_t)(b / t + b % t) * (D >> 1);
            for (size_t d = 0; d < Ds; ++d) {
                uint64_t C[16]; const uint32_t k0 = (uint32_t)cur[d].lo, k1 = (uint32_t)(cur[d].lo >> 32), k2 = (uint32_t)cur[d].hi, k3 = (uint32_t)(cur[d].hi >> 32);
                for (int blk = 0; blk < (A + 7) / 8; ++blk) { uint32_t o[16]; cc8(k0, k1, k2, k3, blk, (uint32_t)DOM, (uint32_t)(DOM >> 32), o); for (int i = 0; i < 8; ++i) if (blk * 8 + i < A) C[blk * 8 + i] = ((uint64_t)o[2 * i] | ((uint64_t)o[2 * i + 1] << 32)) % P; }
                for (int j = 0; j < A; ++j) {
                    uint64_t y = C[j]; if (cur[d].lo & 1) y = madd(y, CW[(size_t)b * A + j]); if (y == 0) continue;
                    size_t pos = pos_base + d * A + j; if (pos >= (size_t)gN) { pos -= gN; y = P - y; }
                    gr[pos] = madd(gr[pos], y);
                }
            }
        }
        size_t bad = 0; for (int i = 0; i < gN; ++i) bad += gr[i] != g[i];
        std::printf("CHECK cpu: %zu of %d coefficients differ\n", bad, gN); if (bad) st = "CHECK_FAIL";
    }
    if (ref) {     // production kernels, uniform width
        const int w = W[0]; bool uni = A == 1 && w <= 4 && prf == 0; for (int x : W) uni = uni && x == w;
        if (!uni) std::printf("REF skipped (needs uniform widths <= 4 and A = 1)\n");
        else {
            std::vector<uint64_t> sC(B), sT(B), gr((size_t)gN);
            auto ex = [&](const DpfBlk*, DpfBlk* peer, size_t cnt) { for (size_t i = 0; i < cnt; i++) { peer[i].lo = 0; peer[i].hi = 0; } };
            auto r0 = now();
            const DpfBlk* dl = pcg_cuda::dpf_gpu_batch_full_eval_device(B, n, w, roots.data(), dltsft.data(), nullptr, 0, ex, pcg_cuda::DpfGpuPrg::CHACHA8);
            pcg_cuda::dpf_out_sums(dl, B, D, P, sC.data(), sT.data()); pcg_cuda::dpf_out_scatter_g(dl, B, D, t, 0, P, CW.data(), gr.data(), gN);
            CKC(cudaDeviceSynchronize()); auto r1 = now();
            size_t bad = 0; for (int i = 0; i < gN; ++i) bad += gr[i] != g[i];
            for (int b = 0; b < B; ++b) bad += (sC[b] != sums[b]) + (sT[b] != sums[(size_t)A * B + b]);
            std::printf("REF production kernels: %zu differences (one block, first call incl. allocation: %.3f ms)\n", bad, ms(r0, r1)); if (bad) st = "REF_FAIL";
        }
    }
    const long long leaves = (long long)B * (long long)D * nblk;
    std::printf("RESULT c=%d t=%d logN=%d widths=%s A=%d conv=%d prf=%d B=%d n=%d levels=%d leaves=%lld expand=%.4f sums=%.4f scatter=%.4f total=%.4f mean_total=%.4f "
                "ns_per_leaf=%.5f exch=%lld cw_bytes=%lld fp=%016llx STATUS=%s\n",
                c, t, logN, ws.c_str(), A, conv, prf, B, n, L, leaves, be, bs, bc, best, mean, best * 1e6 / (double)leaves, exch_n, exch_bytes, (unsigned long long)fp, st.c_str());
    return 0;
}
