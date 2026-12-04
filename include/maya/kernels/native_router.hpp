#pragma once
#include <cstdint>

namespace maya::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// The same contract for the shapes it is instantiated for (native_router_topk_supported): 512 experts / top 10 (the calls
/// above) and 256 / top 8 (Qwen4-35B-A3B).  n_tok rows, logits [n,E], ids/weights [n,k].
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
/// The verify window's router in one launch: bf16_gemv_fp32_mmvf_multi(x, ldx, w, logits, n_expert, n_in, n_expert,
/// n_tok) and native_router_topk(logits, ids, weights, n_expert, k, n_tok), bitwise the two.  2..4 tokens, a supported
/// top-k and an n_in whose GEMV block is 256 (2048, 2560); false when not launched (the caller runs the two).
bool native_router_fused_multi(const float* x, int64_t ldx, const uint16_t* w, float* logits, int n_in, int n_expert,
                               int k, int n_tok, int32_t* ids, float* weights, void* stream);
}
