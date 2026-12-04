// src/program/qwen4_dflash.hpp - the DFlash2 block drafter (maya::core::GlmDflash) on the qwen4exp verify path.
//
// RadixArk's Qwen4-35B-A3B DFlash2 (a GGUF of it: general.architecture "dflash", 5 causal layers, block 8) reads the
// target's hidden state entering layers dflash.target_layers (20, 24, 28, 32, 36).  A Qwen4 layer keeps hc residual
// streams; the one row a layer's attention reads is the hyper-connection read's mixed row (`mixed`), and that is
// the tap here - the reading that drafts best with this checkpoint (attn_in_next: 3.26 tokens a step against 2.36
// for the streams' mean, per the vLLM aux-hidden-state study shipped with quant-mind's W4A16 conversion).
// MAYA_DFLASH_TAP_SHIFT=<d> reads layer l + d instead (A/B).
//
// The rows go to the drafter's staging in VRAM (MAYA_GLM_DFLASH_GPU_STAGE, set here): the prompt's from the batched
// prefill (Prefill::tap, its last ring positions only), a window's kept rows from the verifier's tap buffer
// (Verifier::set_taps).  inject() then builds the drafter's K/V ring from them and draft() proposes the block after
// the anchor: [anchor, mask x n] at positions n_past.., read through the target's own head and embedding.
#pragma once

#include "maya/core/glm_dflash.hpp"
#include "maya/core/glm_model.hpp"   // WSlot
#include "maya/core/native_head.hpp"
#include "maya/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace maya::program {

class Qwen4Dflash {
public:
    bool load(const std::string& path, int dev, std::string& err) {
        // the staging on the device: the taps are device rows (the window's graph, the prefill's chunk), copied
        // device to device on the stream that wrote them
        setenv("MAYA_GLM_DFLASH_GPU_STAGE", "1", 1);
        d_.reset(new maya::core::GlmDflash);
        if (!d_->load(path, dev, err)) return false;
        const int shift = std::getenv("MAYA_DFLASH_TAP_SHIFT") ? std::atoi(std::getenv("MAYA_DFLASH_TAP_SHIFT")) : 0;
        for (int l : d_->target_layers()) layers_.push_back(l + shift);
        return true;
    }
    bool loaded() const { return d_ != nullptr; }
    maya::core::GlmDflash& d() { return *d_; }
    int block() const { return d_->block(); }
    const std::vector<int>& tap_layers() const { return layers_; }
    int64_t e() const { return E_; }

    /// The target's head (its GGUF blocks on the device) and token embedding (GGUF blocks in host memory).
    bool bind(int n_embd, int n_vocab, int n_layers, const maya::core::NativeHead& head,
              const maya::core::NativeEmbed& emb, std::string& err) {
        if (!d_->bind(n_embd, n_vocab, n_layers, err)) return false;
        if (!head.loaded() || emb.host_data() == nullptr) {
            err = "dflash: needs the native head and token embedding (--native)";
            return false;
        }
        for (int l : layers_)
            if (l < 0 || l >= n_layers) {
                err = "dflash: tap layer " + std::to_string(l) + " out of range";
                return false;
            }
        head_.f32 = nullptr;
        head_.type = head.type();
        head_.q = head.weights();
        head_.n_in = n_embd;
        head_.n_out = n_vocab;
        emb_ = (const uint8_t*) emb.host_data();
        emb_type_ = emb.type();
        E_ = n_embd;
        return true;
    }
    /// The draft head over a token subset (the MTP pack's draft_vocab.bin: int32 ids): its rows of the target's head,
    /// gathered once; candidates outside it are never drafted (the target checks every token anyway).
    /// MAYA_DFLASH_FULL_HEAD=1: the whole vocabulary.
    bool use_draft_vocab(const std::string& file, const maya::core::NativeHead& head, std::string& err) {
        if (std::getenv("MAYA_DFLASH_FULL_HEAD") != nullptr && std::atoi(std::getenv("MAYA_DFLASH_FULL_HEAD")) != 0)
            return true;
        FILE* f = std::fopen(file.c_str(), "rb");
        if (f == nullptr) return true;   // (none: the whole head)
        std::vector<int32_t> ids;
        int32_t v;
        while (std::fread(&v, 4, 1, f) == 1) ids.push_back(v);
        std::fclose(f);
        if (ids.empty()) return true;
        const size_t rb = head.row_bytes();
        if (cudaMalloc((void**) &vids_, ids.size() * 4) != cudaSuccess ||
            cudaMalloc(&vhead_, ids.size() * rb) != cudaSuccess) {
            err = "dflash: the draft head does not fit";
            return false;
        }
        cudaMemcpy(vids_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        maya::kernels::gather_rows((const uint8_t*) head.weights(), (int64_t) rb, vids_, (int64_t) ids.size(),
                                   (uint8_t*) vhead_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "dflash: gathering the draft head";
            return false;
        }
        head_.q = vhead_;
        head_.n_out = (int64_t) ids.size();
        d_->set_head_vocab(vids_, (int) ids.size());
        n_vocab_head_ = (int) ids.size();
        return true;
    }
    int head_rows() const { return n_vocab_head_; }

    /// Tap k's rows of positions [p0, p0 + n) (device, `ld` floats apart) into the staging, on `s`; positions below
    /// `from` are skipped (the prompt's beyond the ring), and only the last ring positions are kept.
    bool stage(int k, const float* rows, int64_t ld, int64_t n, int64_t p0, cudaStream_t s, int64_t from,
               std::string& err) {
        maya::core::GlmDflash& D = *d_;
        const int64_t ring = D.ring_size();
        int64_t i0 = std::max<int64_t>(0, from - p0);
        i0 = std::max<int64_t>(i0, n - ring);
        for (int64_t i = i0; i < n;) {
            const int64_t p = p0 + i, sl = p % ring;
            const int64_t len = std::min<int64_t>(n - i, ring - sl);
            if (cudaMemcpy2DAsync(D.stage_row(p, k), D.stage_pitch(), rows + (size_t) i * ld, (size_t) ld * sizeof(float),
                                  (size_t) E_ * sizeof(float), (size_t) len, cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                err = "dflash: staging a tap";
                return false;
            }
            for (int64_t j = 0; j < len; ++j) D.staged(p + j, k);
            i += len;
        }
        return true;
    }
    /// A window's first n_keep rows (the verifier's tap buffer: [k][stride][n_embd]) at positions p0..
    bool stage_window(const float* taps, int stride, int n_keep, int64_t p0, cudaStream_t s, std::string& err) {
        for (size_t k = 0; k < layers_.size(); ++k)
            if (!stage((int) k, taps + (size_t) k * stride * E_, E_, n_keep, p0, s, 0, err)) return false;
        return true;
    }
    bool inject(int64_t lo, int64_t hi, std::string& err) {
        return d_->inject(lo, hi, stream(), err);
    }
    /// Up to n_max drafts after `anchor` at position n_past (the context: positions below it, injected).
    bool draft(int32_t anchor, int64_t n_past, int n_max, float p_min, std::vector<int32_t>& out,
               std::vector<float>* conf, std::string& err) {
        out.clear();
        return d_->draft(anchor, n_past, n_max, p_min, head_, emb_, emb_type_, stream(), out, err, conf);
    }
    /// The drafts a window checks: while the product of their selector confidences stays at `cum` (at least
    /// `n_min`).  The product tracks acceptance closely (3090 stats over 1017 rounds: 0.91 accepted at >= 0.9,
    /// 0.47 at 0.6-0.7, 0.04 at 0.1-0.2), and each draft costs its share of the window.
    static void cut(std::vector<int32_t>& d, const std::vector<float>& conf, float cum, int n_min) {
        float p = 1.0f;
        size_t k = 0;
        while (k < d.size() && k < conf.size()) {
            p *= conf[k];
            if ((int) k >= n_min && p < cum) break;
            ++k;
        }
        d.resize(std::min(d.size(), k));
    }
    void reset(int64_t from = 0) { d_->reset(from); }
    cudaStream_t stream() { return d_->stream(); }

private:
    std::unique_ptr<maya::core::GlmDflash> d_;
    std::vector<int> layers_;
    maya::core::WSlot head_{};
    const uint8_t* emb_ = nullptr;
    int emb_type_ = -1;
    int E_ = 0;
    int32_t* vids_ = nullptr;
    void* vhead_ = nullptr;
    int n_vocab_head_ = 0;
};

}  // namespace maya::program
