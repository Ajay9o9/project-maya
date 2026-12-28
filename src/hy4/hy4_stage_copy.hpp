// Host staging for prompt experts. The next reader is the GPU's copy engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace hy4 {

inline bool stream_nt_enabled() {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool enabled = [] {
        const char* value = std::getenv("HY4_STREAM_NT");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
#else
    return false;
#endif
}

// As for memcpy, the ranges must not overlap. Each worker fences its own stores
// before publishing completion, so the caller can immediately enqueue the H2D copy.
inline void stage_expert_matrix(uint8_t* dst, const uint8_t* src, size_t bytes, bool stream) {
#if defined(__x86_64__) || defined(_M_X64)
    // Only stream whole cache lines. The GGUF source need not be aligned.
    if (stream && bytes >= 64 * 1024 && bytes % 64 == 0 && reinterpret_cast<uintptr_t>(dst) % 64 == 0) {
        for (size_t i = 0; i < bytes; i += 64) {
            const auto* in = reinterpret_cast<const __m128i*>(src + i);
            auto* out = reinterpret_cast<__m128i*>(dst + i);
            const __m128i a = _mm_loadu_si128(in);
            const __m128i b = _mm_loadu_si128(in + 1);
            const __m128i c = _mm_loadu_si128(in + 2);
            const __m128i d = _mm_loadu_si128(in + 3);
            _mm_stream_si128(out, a);
            _mm_stream_si128(out + 1, b);
            _mm_stream_si128(out + 2, c);
            _mm_stream_si128(out + 3, d);
        }
        _mm_sfence();
        return;
    }
#else
    (void) stream;
#endif
    std::memcpy(dst, src, bytes);
}

}  // namespace hy4
