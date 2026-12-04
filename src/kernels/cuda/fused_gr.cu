// src/kernels/cuda/fused_gr.cu - see include/maya/kernels/fused_gr.hpp.
#include "maya/kernels/fused_gr.hpp"
#include "maya/kernels/bf16_bits.hpp"
#include "maya/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace maya::kernels {
namespace {

constexpr int HC = 4;           // streams
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UPM_COLS = 16;                     // columns per `up_multi` block (x 4 streams = 64 rows, 8 per warp)

// The geometry, a template parameter of every kernel: n_embd N and hc_lr LR.  Instantiated for Qwen3.8-Flash-Next
// (2560, 320) and Qwen4-35B-A3B (2048, 256); the arithmetic and its order are the same for both.
template <int N_, int LR_>
struct Geo {
    static constexpr int N = N_;                          // n_embd
    static constexpr int LR = LR_;                        // hc_lr
    static constexpr int D = N * HC;                      // 10240 / 8192
    static constexpr int DOWN_BLOCKS = LR / WARPS;        // 40 / 32 blocks of 8 rows; one more for the inject rows
    static constexpr int UP_BLOCKS = N / UP_COLS;         // 80 / 64
    static constexpr int UPM_BLOCKS = N / UPM_COLS;       // 160 / 128
#if defined(__HIPCC__)
    static constexpr int TILE = N / 2;                    // eight-token tile fits gfx1100's 64 KiB LDS limit
#else
    static constexpr int TILE = N;                        // xn floats per token staged at a time
#endif
    static constexpr int TQ = TILE / 8 / 32;              // uint4 weight chunks per lane per tile
    static_assert(LR % WARPS == 0 && LR / 8 >= 32 && LR / 8 <= 64, "hc_lr: one warp's two chunk passes");
    static_assert(N % UP_COLS == 0 && N % UPM_COLS == 0 && D % TILE == 0 && TILE % 256 == 0, "n_embd tiling");
};
using GeoQwen38 = Geo<2560, 320>;
using GeoQwen4 = Geo<2048, 256>;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4 against 8 floats.
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(__uint_as_float(v[j] << 16), x[2 * j], acc);
        acc = fmaf(__uint_as_float(v[j] & 0xffff0000u), x[2 * j + 1], acc);
    }
    return acc;
}

template <class G>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    constexpr int N = G::N, D = G::D, DOWN_BLOCKS = G::DOWN_BLOCKS;
    __shared__ __align__(16) float xn[D];
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wrow = (inject_block ? a.w_inject : a.w_down) + (size_t) row * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += dot8(__ldg(w4 + j), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <class G>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    constexpr int N = G::N, LR = G::LR;
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_up + (size_t) i * LR);
        float acc = dot8(__ldg(w4 + lane), lo + lane * 8);
        if (lane < LR / 8 - 32) acc += dot8(__ldg(w4 + 32 + lane), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};

// 8 bf16 against two float4 of activations: dot8's arithmetic, in its order.
__device__ __forceinline__ float dot8v(const uint4 w, const float4 a, const float4 b) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), a.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), a.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), a.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), a.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), b.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), b.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), b.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), b.w, acc);
    return acc;
}

// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
// `gr_norm_multi_kernel` with one block per (token, stream) instead of one per token - THREADS-wide blocks over n_embd
// values each, HC times the parallelism (a 3-token window: 12 blocks, not 3).  Thread t visits i = t*4 + k*THREADS*4 in
// the token-wide kernel; when n_embd is a multiple of THREADS*4 (Qwen4-35B-A3B's 2048) stream c's elements among those
// are exactly c*N + t*4 + k'*THREADS*4, in the same order, so every partial, warp sum and the ordered cross-warp sum is
// the same - rs and xn are bitwise the token-wide kernel's.  Qwen3.8's 2560 keeps the token-wide kernel.
template <class G>
__global__ void __launch_bounds__(THREADS) gr_norm_stream_kernel(GrMulti m) {
    constexpr int N = G::N, D = G::D;
    static_assert(N % (THREADS * 4) == 0, "a stream must be whole strides of the token-wide kernel");
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const int c = blockIdx.y;
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = c * N + t * 4; i < (c + 1) * N; i += THREADS * 4) {
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s2 = 0.0f;
        for (int w = 0; w < WARPS; ++w) s2 += part[w];
        s_rs = rsqrtf(s2 / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    for (int i = c * N + t; i < (c + 1) * N; i += THREADS) xn[i] *= s_rs;
}

template <class G>
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    constexpr int N = G::N, D = G::D;
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's 10 weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
// RW rows (one a warp) a block.  The rows are the LR down rows, then the HC inject rows: with RW = 8 on Qwen3.8 that is
// the earlier layout (LR / 8 down blocks, then one block whose first HC warps are the inject rows); a smaller RW only
// spreads the same rows over more blocks - each lane accumulates the same chunks in the same order, so every output is
// bitwise the same - which a narrow hc_lr (Qwen4-35B-A3B: 256 rows, 33 blocks at RW 8) needs to keep the GPU busy.
template <class G, int RW>
__global__ void __launch_bounds__(RW * 32) gr_down_multi_kernel(GrMulti m) {
    constexpr int D = G::D, LR = G::LR, TILE = G::TILE, TQ = G::TQ, NT = RW * 32;
    extern __shared__ __align__(16) float tile[];   // [T][TILE]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int r = blockIdx.x * RW + warp;            // LR down rows, then the HC inject rows
    const bool inject_block = r >= LR;
    const int row = inject_block ? r - LR : r;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || row >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILE) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = __ldg(w4 + base / 8 + lane + 32 * q);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILE / 4); i += NT) {
            const int k = i / (TILE / 4), off = i - k * (TILE / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k)
                if (k < T) {   // two 16-byte shared loads, not eight 4-byte ones 8-way bank-conflicted (lane stride 32 B)
                    const float4* x4 = reinterpret_cast<const float4*>(tile + k * TILE + j * 8);
                    acc[k] += dot8v(wv[q], x4[0], x4[1]);
                }
        }
    }
    if (!active) return;
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// ---- the split-K read (Qwen4-35B-A3B): norm and down projection in one kernel
// The tiled kernels give each of the LR + HC down rows one warp over all n_embd*HC inputs: 260 warps for the whole card,
// each pulling every token's full fp32 activation through shared memory for one row, after a separate norm kernel.
// On an RTX 3090 that ran at a fifth of the bandwidth (norm 3.5 + down 23.6 us a 2-token window for 4 MiB of weights; a
// plain 4 MiB read is 7.6 us).  Here a block owns a 512-column slice of the inputs (inside one stream) for 16 rows,
// 8 warps x 2: each lane loads its two 16-byte weight chunks a row and its chunks' activations once a token,
// in registers and reused for both rows - no shared memory, no barrier.  The block
// also sums its slice's squares, so the RMS needs no kernel of its own: per slice s it writes P_s = sum w * (r' * w_norm)
// and SS_s = sum r'^2 (r' = R plus the pending gated write), and the group's LAST block to finish (a monotonic counter:
// nothing resets it between launches or graph replays) forms rs_c = rsqrt(sum of its stream's SS / n_embd + eps) and
// lo = silu(sum_s rs_c(s) * P_s / HC), every sum in slice order.  The orders are fixed and do not depend on the token
// count, so a token's outputs are bitwise the same in a window of any size and in the single-token read
// (fused_gr_read routes Qwen4-35B-A3B here with T = 1).  The rs it writes is what the up kernel reads.
constexpr int SK_SL = 512;                       // inputs a slice (whole slices a stream: n_embd % 512 == 0)
constexpr int SK_RPW = 2, SK_W = 8, SK_RG = SK_RPW * SK_W;   // rows a warp, warps a block, rows a group
constexpr int SK_MAX_S = 16, SK_MAX_G = 17, SK_MAX_ROWS = SK_MAX_G * SK_RG;   // Qwen4-35B-A3B: 16 slices, 260 rows
__device__ float g_sk_part[SK_MAX_S * kFusedGrMaxT * SK_MAX_ROWS];
__device__ float g_sk_ss[SK_MAX_G * kFusedGrMaxT * SK_MAX_S];                 // each group's own copy
__device__ unsigned g_sk_count[SK_MAX_G];

// another block's write, read past this SM's L1 (it was published with __threadfence before the counter)
__device__ __forceinline__ float ld_l2(const float* p) {
#if defined(__HIPCC__)
    return *reinterpret_cast<const volatile float*>(p);
#else
    return __ldcg(p);
#endif
}

template <class G>
__global__ void __launch_bounds__(SK_W * 32) gr_down_splitk_kernel(GrMulti m) {
    constexpr int N = G::N, D = G::D, LR = G::LR, S = D / SK_SL, CPL = SK_SL / 256, SPC = N / SK_SL;
    static_assert(N % SK_SL == 0 && S <= SK_MAX_S && (LR + HC + SK_RG - 1) / SK_RG <= SK_MAX_G, "split-K geometry");
    const int s = blockIdx.x, grp = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int T = m.T;
    const int nrows = LR + (m.a[0].w_inject ? HC : 0);
    const int c = s / SPC, d0 = (s - c * SPC) * SK_SL;   // the slice's stream and its first column in it
    uint4 wv[SK_RPW][CPL];
#pragma unroll
    for (int u = 0; u < SK_RPW; ++u) {
        const int r = grp * SK_RG + warp * SK_RPW + u;
        const uint16_t* wr = r < LR ? m.a[0].w_down + (size_t) r * D
                                    : (r < nrows ? m.a[0].w_inject + (size_t) (r - LR) * D : m.a[0].w_down);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr + (size_t) s * SK_SL);
#pragma unroll
        for (int q = 0; q < CPL; ++q) wv[u][q] = __ldg(w4 + lane + 32 * q);
    }
    float4 gn[CPL][2];   // w_norm of the lane's chunks (the same for every token)
#pragma unroll
    for (int q = 0; q < CPL; ++q) {
        const float4* g4 = reinterpret_cast<const float4*>(m.a[0].w_norm + (size_t) s * SK_SL + (lane + 32 * q) * 8);
        gn[q][0] = __ldg(g4); gn[q][1] = __ldg(g4 + 1);
    }
    // token k's raw inputs: R and the pending write's block output (zeros when it has none), its gate.  (Fetching the
    // next token's during this one's dots measured slower: the second set of registers halved the blocks an SM holds.)
    float4 rc[CPL][2], bc[CPL][2];
    float gwc = 0.0f;
    auto fetch = [&](int k, float4 (&rr)[CPL][2], float4 (&bb)[CPL][2], float& gw) {
        const FusedGrArgs& a = m.a[k];
        gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
#pragma unroll
        for (int q = 0; q < CPL; ++q) {
            const int off = (lane + 32 * q) * 8;
            const float4* r4 = reinterpret_cast<const float4*>(a.R + (size_t) s * SK_SL + off);
            rr[q][0] = r4[0]; rr[q][1] = r4[1];
            if (a.apply) {
                const float4* b4 = reinterpret_cast<const float4*>(a.bo_prev + d0 + off);
                bb[q][0] = b4[0]; bb[q][1] = b4[1];
            } else {
                bb[q][0] = bb[q][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };
    fetch(0, rc, bc, gwc);
    for (int k = 0; k < T; ++k) {
        const bool apply = m.a[k].apply;
        float4 xa[CPL], xb[CPL];
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < CPL; ++q) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float4 r = rc[q][h];
                if (apply) {
                    const float4 b = bc[q][h];
                    r.x = fmaf(b.x, gwc, r.x); r.y = fmaf(b.y, gwc, r.y); r.z = fmaf(b.z, gwc, r.z); r.w = fmaf(b.w, gwc, r.w);
                }
                ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                const float4 g = gn[q][h];
                const float4 x = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                if (h == 0) xa[q] = x; else xb[q] = x;
            }
        }
#pragma unroll
        for (int u = 0; u < SK_RPW; ++u) {
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < CPL; ++q) v += dot8v(wv[u][q], xa[q], xb[q]);
            v = warp_sum(v);
            const int r = grp * SK_RG + warp * SK_RPW + u;
            if (lane == 0 && r < nrows) g_sk_part[((size_t) s * kFusedGrMaxT + k) * SK_MAX_ROWS + r] = v;
        }
        if (warp == 0) {
            ss = warp_sum(ss);
            if (lane == 0) g_sk_ss[((size_t) grp * kFusedGrMaxT + k) * SK_MAX_S + s] = ss;
        }
        if (k + 1 < T) fetch(k + 1, rc, bc, gwc);
    }
    // the group's last block: rs per stream, then the slices' sum and the epilogue
    __shared__ bool last;
    __shared__ float s_rs[kFusedGrMaxT][HC];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&g_sk_count[grp], 1u) % (unsigned) S == (unsigned) S - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < T * HC) {
        const int k = threadIdx.x / HC, cc = threadIdx.x - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < SPC; ++i) sum += ld_l2(&g_sk_ss[((size_t) grp * kFusedGrMaxT + k) * SK_MAX_S + cc * SPC + i]);
        const float rs = rsqrtf(sum / (float) N + m.a[k].eps);
        s_rs[k][cc] = rs;
        if (grp == 0) m.a[k].rs[cc] = rs;   // the up kernel's rs (every group computes the same bits)
    }
    __syncthreads();
    for (int p = threadIdx.x; p < SK_RG * T; p += SK_W * 32) {
        const int k = p / SK_RG, r = grp * SK_RG + (p - k * SK_RG);
        if (r >= nrows) continue;
        float sum = 0.0f;
#pragma unroll
        for (int s2 = 0; s2 < S; ++s2)
            sum += s_rs[k][s2 / SPC] * ld_l2(&g_sk_part[((size_t) s2 * kFusedGrMaxT + k) * SK_MAX_ROWS + r]);
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <class G, int UPM_COLS = maya::kernels::UPM_COLS>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    constexpr int N = G::N, LR = G::LR;
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    // the warp's rows r = warp + u * WARPS: every row's weight chunks and its epilogue inputs are loaded first, so the
    // RPW rows' DRAM reads are in flight together; the dots, reductions and epilogues are then the one-row-at-a-time
    // loop's, in its order (bitwise the same outputs)
    constexpr int RPW = HC * UPM_COLS / WARPS;
    static_assert(HC * UPM_COLS % WARPS == 0, "whole rows a warp");
    uint4 wa[RPW], wb[RPW];
    float rv[RPW], wn[RPW], rsc[RPW], bo[RPW], ip[RPW];
    bool apply = false;
#pragma unroll
    for (int u = 0; u < RPW; ++u) {
        const int r = warp + u * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        wa[u] = __ldg(w4 + lane);
        wb[u] = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        rv[u] = 0.0f; wn[u] = 0.0f; rsc[u] = 0.0f; bo[u] = 0.0f; ip[u] = 0.0f;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv[u] = a.R[i];
            wn[u] = a.w_norm[i];
            rsc[u] = a.rs[c];
            apply = a.apply;
            if (apply) { bo[u] = a.bo_prev[d0 + dd]; ip[u] = a.inj_prev[c]; }
        }
    }
#pragma unroll
    for (int u = 0; u < RPW; ++u) {
        const int r = warp + u * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float4* l4 = reinterpret_cast<const float4*>(lo[k] + lane * 8);   // 16-byte loads: no 8-way conflict
            float acc = dot8v(wa[u], l4[0], l4[1]);
            if (lane < LR / 8 - 32) {
                const float4* m4 = reinterpret_cast<const float4*>(lo[k] + (32 + lane) * 8);
                acc += dot8v(wb[u], m4[0], m4[1]);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            float x0 = rv[u];
            if (apply) {
                x0 = fmaf(bo[u], 2.0f * sigmoidf_(ip[u] / (float) HC), x0);
                m.a[lane].R_out[i] = x0;
            }
            const float x = x0 * wn[u] * rsc[u];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// gr_down_multi_kernel<G, RW>'s launch: the shared-memory opt-in and the token chunking are per device and per instance
template <class G, int RW>
void launch_down(const FusedGrArgs* a, GrMulti& m, int n_tok, float* xn_scratch, cudaStream_t st) {
    constexpr int D = G::D, TILE = G::TILE, ROWS = G::LR + HC;
    const unsigned blocks = (unsigned) ((ROWS + RW - 1) / RW);
    // the shared-memory opt-in is a per-DEVICE setting: once per device, not once per process (a layer split
    // runs this kernel on two cards)
    static bool attr[64] = {};
    static int chunk[64] = {};   // Turing port: tokens the down kernel may carry in one launch on this card
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !attr[dev]) {
        // at most what the card allows (Turing: 64 KB - enough for windows of up to 6 tokens)
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        int want = (int) (kFusedGrMaxT * TILE * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        cudaFuncSetAttribute(gr_down_multi_kernel<G, RW>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        cudaGetLastError();      // drop any error the attempt left behind
        // Turing port: the down kernel stages n_tok*TILE floats of dynamic shared memory.  A card whose opt-in is below
        // that processes the tokens in slices that fit (the outputs, lo and inject_out, are strictly per token, so the
        // chunk boundaries are safe); one that reports no opt-in gets what fits the 48 KB default.
        const int capacity = (optin > 0 ? optin : 48 * 1024) / (int) (TILE * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        attr[dev] = true;
    }
    const int chunk_tok = (dev >= 0 && dev < 64 && chunk[dev]) ? chunk[dev] : kFusedGrMaxT;
    if (chunk_tok >= n_tok) {
        gr_down_multi_kernel<G, RW><<<blocks, RW * 32, (size_t) n_tok * TILE * sizeof(float), st>>>(m);
    } else {
        for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
            const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
            GrMulti c{};
            c.xn = xn_scratch + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = a[c0 + k];
            gr_down_multi_kernel<G, RW><<<blocks, RW * 32, (size_t) ct * TILE * sizeof(float), st>>>(c);
        }
    }
}

// rows a block for the down kernel: Qwen3.8's 8 (its layout as it was); a narrower hc_lr spreads its rows over more
// blocks - 4 for Qwen4-35B-A3B (260 rows in 65 blocks), measured best of 1/2/4/8 on an RTX PRO 5000: 8.37 against 8.62 ms
// a 3-token window at 8, 8.78 at 2, 8.90 at 1.  MAYA_GR_DOWN_ROWS = 1, 2, 4 or 8 overrides it.
int down_rows(int lr) {
    static const int env = [] { const char* v = std::getenv("MAYA_GR_DOWN_ROWS"); return v ? std::atoi(v) : 0; }();
    if (env == 1 || env == 2 || env == 4 || env == 8) return env;
    return lr >= 320 ? 8 : 4;
}

template <class G>
void read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, cudaStream_t st, unsigned long long* stamp_buf,
                int stamp_i0) {
    constexpr int UPM_BLOCKS = G::UPM_BLOCKS;
    void* stream = (void*) st;
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    m.xn = xn_scratch;
    m.T = n_tok;
    if constexpr (G::N % (THREADS * 4) == 0) gr_norm_stream_kernel<G><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    else gr_norm_multi_kernel<G><<<n_tok, THREADS, 0, st>>>(m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    switch (down_rows(G::LR)) {
        case 1: launch_down<G, 1>(a, m, n_tok, xn_scratch, st); break;
        case 2: launch_down<G, 2>(a, m, n_tok, xn_scratch, st); break;
        case 4: launch_down<G, 4>(a, m, n_tok, xn_scratch, st); break;
        default: launch_down<G, 8>(a, m, n_tok, xn_scratch, st); break;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    gr_up_multi_kernel<G><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
}

// the split-K read (norm + split-K down in one kernel, the 4-column up): the Qwen4-35B-A3B default; MAYA_GR_DOWN=tile
// selects the earlier tiled kernels
bool splitk_enabled() {
    static const bool v = [] { const char* e = std::getenv("MAYA_GR_DOWN"); return !(e && std::string(e) == "tile"); }();
    return v;
}

template <class G>
void read_splitk(GrMulti m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int UPC = 4;   // 4 columns x 4 streams = 16 rows a block, 2 a warp: 512 blocks (16 columns: 128, 12.2 against 8.0 us at T = 1)
    m.xn = nullptr;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);   // (no norm kernel: the down kernel forms rs)
    const int rows = G::LR + (m.a[0].w_inject ? HC : 0);
    gr_down_splitk_kernel<G><<<dim3(G::D / SK_SL, (unsigned) ((rows + SK_RG - 1) / SK_RG)), SK_W * 32, 0, st>>>(m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_multi_kernel<G, UPC><<<G::N / UPC, THREADS, 0, st>>>(m);
}

template <class G>
void read_one(const FusedGrArgs& a, cudaStream_t st) {
    gr_down_kernel<G><<<G::DOWN_BLOCKS + 1, THREADS, 0, st>>>(a);
    gr_up_kernel<G><<<G::UP_BLOCKS, THREADS, 0, st>>>(a);
}

bool is_qwen38(int n_embd, int hc_lr) { return n_embd == GeoQwen38::N && hc_lr == GeoQwen38::LR; }
bool is_qwen4(int n_embd, int hc_lr) { return n_embd == GeoQwen4::N && hc_lr == GeoQwen4::LR; }

}  // namespace

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.w_down || !x.w_up || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.n_embd != a[0].n_embd ||
            x.hc_lr != a[0].hc_lr) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (is_qwen38(a[0].n_embd, a[0].hc_lr)) read_multi<GeoQwen38>(a, n_tok, xn_scratch, st, stamp_buf, stamp_i0);
    else if (is_qwen4(a[0].n_embd, a[0].hc_lr) && splitk_enabled()) {
        GrMulti m;
        for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
        m.T = n_tok;
        read_splitk<GeoQwen4>(m, st, stamp_buf, stamp_i0);
    }
    else if (is_qwen4(a[0].n_embd, a[0].hc_lr)) read_multi<GeoQwen4>(a, n_tok, xn_scratch, st, stamp_buf, stamp_i0);
    else {
        std::fprintf(stderr, "fused_gr_read_multi: unsupported geometry n_embd %d, hc_lr %d\n", a[0].n_embd, a[0].hc_lr);
        std::exit(1);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return hc == HC && (is_qwen38((int) n_embd, (int) hc_lr) || is_qwen4((int) n_embd, (int) hc_lr));
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (is_qwen38(a.n_embd, a.hc_lr)) read_one<GeoQwen38>(a, st);
    else if (is_qwen4(a.n_embd, a.hc_lr) && splitk_enabled()) {   // the verify window's kernels with T = 1: bitwise its tokens
        GrMulti m;
        m.a[0] = a;
        m.T = 1;
        read_splitk<GeoQwen4>(m, st, nullptr, 0);
    }
    else if (is_qwen4(a.n_embd, a.hc_lr)) read_one<GeoQwen4>(a, st);
    else {
        std::fprintf(stderr, "fused_gr_read: unsupported geometry n_embd %d, hc_lr %d\n", a.n_embd, a.hc_lr);
        std::exit(1);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace maya::kernels
