// Host-only. Verify full-line staging and the memcpy fallbacks, including guard bytes.
#include "../src/hy4/hy4_stage_copy.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    // 1536 x 1536 IQ3_XXS and IQ4_XS expert matrices, plus threshold and tail cases.
    for (size_t bytes : {0, 1, 64, 65535, 65536, 65537, 903168, 1253376}) {
        std::vector<uint8_t> src(bytes + 64), buf(bytes + 256), expected(buf.size());
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) ((i * 37 + (i >> 7)) & 255);
        const size_t aligned = 128 - reinterpret_cast<uintptr_t>(buf.data()) % 64;
        for (bool stream : {false, true}) {
            for (int shift : {0, 1, 32, 63}) {
                const size_t offset = aligned + (shift == 63 ? 1 : 0);
                std::fill(buf.begin(), buf.end(), 0xa5);
                std::fill(expected.begin(), expected.end(), 0xa5);
                std::memcpy(expected.data() + offset, src.data() + shift, bytes);
                hy4::stage_expert_matrix(buf.data() + offset, src.data() + shift, bytes, stream);
                if (buf != expected) {
                    std::fprintf(stderr, "stage copy mismatch: %zu bytes, shift %d, stream %d\n", bytes, shift, stream);
                    return 1;
                }
            }
        }
    }
    return 0;
}
