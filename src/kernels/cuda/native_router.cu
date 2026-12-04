// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32.  Instantiated for 512 experts / top 10 (Qwen3.8-Flash-Next) and
// 256 / top 8 (Qwen4-35B-A3B): REG logits a lane (n_expert / 32), K selected.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "maya/kernels/native_router.hpp"
#include "maya/kernels/bf16_bits.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace maya::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
template <int REG, int K>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    static_assert(K >= 1 && K <= 32, "one lane holds each selected weight");
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * (REG * 32); ids += (size_t) blockIdx.x * K; weights += (size_t) blockIdx.x * K;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
// The router GEMV and the top-k in one launch.  The GEMV is bf16_f32_mmvf_multi_kernel<BLOCK, NT>'s body (one block a
// logit row, the same pair loop, FMAs and warp / block reductions) and the top-k is route<REG, K>'s (a warp a token, the
// same softmax, selection and normalisation), so the logits, ids and weights are bitwise the two launches'.  The block
// that finishes last (a monotonic counter: nothing to reset between launches or graph replays) runs the top-k.
__device__ unsigned g_router_done;
template <int REG, int K, int BLOCK, int NT>
__global__ void __launch_bounds__(BLOCK) router_fused(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                                      float* __restrict__ logits, int n_in, int n_tok,
                                                      int32_t* __restrict__ ids, float* __restrict__ weights) {
    constexpr int E = REG * 32;
    const int t = threadIdx.x;
    {
        const uint16_t* row = w + (size_t) blockIdx.x * n_in;
        const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
        __shared__ float partials[NT][32];
        if constexpr (BLOCK > 32) {
            if (t < 32)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
            __syncthreads();
        }
        float acc[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
        for (int pair = t; pair < n_in / 2; pair += BLOCK) {
            const uint32_t weight = weights2[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    const float2 input = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[k] = warp_sum(acc[k]);
        if constexpr (BLOCK > 32) {
            if ((t & 31) == 0)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
            __syncthreads();
            if (t < 32)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[k] = warp_sum(partials[k][t]);
        }
        if (t == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (k < n_tok) logits[(size_t) k * E + blockIdx.x] = acc[k];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(&g_router_done, 1u) % gridDim.x == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int tok = t >> 5, lane = t & 31;
    if (tok >= n_tok) return;
    const float* lg = logits + (size_t) tok * E;
    ids += (size_t) tok * K;
    weights += (size_t) tok * K;
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = __ldcg(lg + lane + i * 32);
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<16, 10><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route<16, 10><<<(unsigned) n_tok, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }

void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router: needs a stream, a supported shape and aligned [n,E]/[n,k] buffers");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (n_expert == 512) route<16, 10><<<(unsigned) n_tok, dim3(32, 8), 0, s>>>(logits, ids, weights);
    else route<8, 8><<<(unsigned) n_tok, dim3(32, 8), 0, s>>>(logits, ids, weights);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("native router launch failed");
}
bool native_router_fused_multi(const float* x, int64_t ldx, const uint16_t* w, float* logits, int n_in, int n_expert,
                               int k, int n_tok, int32_t* ids, float* weights, void* stream) {
    // bf16_gemv_fp32_mmvf_multi's block for n_in (mmvf_block_size) must be 256 and its token tile 4, the shape a
    // supported top-k; anything else: false, and the caller launches the two kernels
    auto block_of = [](int64_t n) {
        int best = 32;
        int64_t best_it = (n + 63) / 64;
        for (int c = 64; c <= 256; c += 32) {
            const int64_t it = (n + 2 * c - 1) / (2 * c);
            if (it < best_it) { best_it = it; best = c; }
        }
        return best;
    };
    if (!stream || n_tok < 2 || n_tok > 4 || (n_in & 1) || (ldx & 1) || block_of(n_in) != 256 ||
        !native_router_topk_supported(n_expert, k) || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (n_expert == 512) router_fused<16, 10, 256, 4><<<512, 256, 0, s>>>(x, ldx, w, logits, n_in, n_tok, ids, weights);
    else router_fused<8, 8, 256, 4><<<256, 256, 0, s>>>(x, ldx, w, logits, n_in, n_tok, ids, weights);
    return cudaGetLastError() == cudaSuccess;
}
}
