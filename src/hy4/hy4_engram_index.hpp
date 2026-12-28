// An optional, immutable index for an Engram table's raw BF16 row scales.
// Keep one byte per row. An escape leaves the existing direct/mmap path in charge.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <numeric>

namespace hy4 {

class EngramScaleIndex {
public:
    static constexpr size_t kMaxRows = size_t{640} << 20;
    static constexpr size_t kChunk = size_t{1} << 20;

    size_t bytes() const { return rows_; }
    size_t escapes() const { return escapes_; }

    void clear() {
        codes_.reset();
        rows_ = escapes_ = 0;
    }

    bool lookup(uint64_t row, uint16_t& value) const {
        if (row >= rows_) return false;
        const uint8_t code = codes_[(size_t) row];
        if (code == kEscape) return false;
        value = dict_[code];
        return true;
    }

    // Called before readers start. Learn a dictionary from the first chunk
    // and encode that chunk too, so there is only one pass over the file.
    // Decline the index if more than 10% of lookups would still need the file
    // under uniform sampling. Failed reads leave the ordinary reader usable.
    template <class Read>
    bool build(uint64_t rows, Read read) {
        clear();
        if (rows == 0 || rows > kMaxRows) return false;
        const size_t total = (size_t) rows;
        const size_t sample = (std::min)(total, kChunk);
        constexpr size_t symbols = size_t{1} << 16;
        std::unique_ptr<uint16_t[]> chunk(new (std::nothrow) uint16_t[sample]);
        std::unique_ptr<uint32_t[]> freq(new (std::nothrow) uint32_t[symbols]());
        std::unique_ptr<uint16_t[]> order(new (std::nothrow) uint16_t[symbols]);
        std::unique_ptr<uint8_t[]> keys(new (std::nothrow) uint8_t[symbols]);
        if (!chunk || !freq || !order || !keys || !read(0, sample, chunk.get())) return false;

        for (size_t i = 0; i < sample; ++i) ++freq[chunk[i]];
        std::iota(order.get(), order.get() + symbols, 0u);
        std::partial_sort(order.get(), order.get() + kEscape, order.get() + symbols,
                          [&](uint16_t a, uint16_t b) { return freq[a] == freq[b] ? a < b : freq[a] > freq[b]; });
        std::fill_n(keys.get(), symbols, kEscape);
        size_t covered = 0;
        for (size_t i = 0; i < kEscape; ++i) {
            dict_[i] = order[i];
            keys[order[i]] = (uint8_t) i;
            covered += freq[order[i]];
        }
        if (sample - covered > sample / 10) return false;

        std::unique_ptr<uint8_t[]> codes(new (std::nothrow) uint8_t[total]);
        if (!codes) return false;
        size_t escaped = 0;
        for (size_t start = 0; start < total;) {
            const size_t n = (std::min)(total - start, kChunk);
            if (start && !read(start, n, chunk.get())) return false;
            for (size_t j = 0; j < n; ++j) {
                const uint8_t code = keys[chunk[j]];
                codes[start + j] = code;
                escaped += code == kEscape;
            }
            if (escaped > total / 10) return false;
            start += n;
        }
        codes_.swap(codes);
        rows_ = total;
        escapes_ = escaped;
        return true;
    }

private:
    static constexpr uint8_t kEscape = 255;
    std::array<uint16_t, kEscape> dict_{};
    std::unique_ptr<uint8_t[]> codes_;
    size_t rows_ = 0, escapes_ = 0;
};

}  // namespace hy4
