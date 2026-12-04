// src/kernels/cuda/fused_gr.cu - see include/maya/kernels/fused_gr.hpp.
#include "maya/kernels/fused_gr.hpp"
#include "maya/kernels/bf16_bits.hpp"
#include "maya/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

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
                if (k < T) acc[k] += dot8(wv[q], tile + k * TILE + j * 8);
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

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <class G>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    constexpr int N = G::N, LR = G::LR;
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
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
