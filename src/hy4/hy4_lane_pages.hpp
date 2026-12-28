// Host-side range planning for HY4_LANE_WARM_SYNC. Only whole pages strictly
// inside a permanent GPU copy are disposable. Keep boundary pages for the CPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hy4 {

// Restrict the optional smaller host buffer to even pass sizes. GPU scratch
// still has its original size so it can be lent to experts during decode.
inline int lane_stage_slots(const char* raw, int original, bool single) {
    if (!single || !raw) return original;
    if (original >= 64 && std::strcmp(raw, "64") == 0) return 64;
    if (original >= 32 && std::strcmp(raw, "32") == 0) return 32;
    return original;
}

struct LanePageSpan {
    size_t file, begin, end;
    size_t size() const { return end - begin; }
};

struct LanePagePlan {
    static constexpr size_t page = 4096;
    std::vector<LanePageSpan> read, discard;

    // A page-aligned mapping may end with a partial page. Never read beyond
    // the file end. The OS rounds up the final mapping for mincore/madvise.
    bool add(size_t file, size_t file_size, size_t start, size_t bytes, bool permanent) {
        if (!bytes || start > file_size || bytes > file_size - start) return false;
        const size_t end = start + bytes;
        const size_t first = start - start % page;
        const size_t last = end - end % page;
        if (permanent) {
            const size_t prefix = start == first ? 0 : page - start % page;
            if (prefix < bytes && start + prefix < last) discard.push_back({file, start + prefix, last});
        } else {
            const size_t extra = end == last ? 0 : std::min(page - end % page, file_size - end);
            read.push_back({file, first, end + extra});
        }
        return true;
    }

    static void merge(std::vector<LanePageSpan>& spans) {
        std::sort(spans.begin(), spans.end(), [](const LanePageSpan& a, const LanePageSpan& b) {
            return a.file == b.file ? a.begin < b.begin : a.file < b.file;
        });
        size_t n = 0;
        for (const auto r : spans) {
            if (n && r.file == spans[n - 1].file && r.begin <= spans[n - 1].end)
                spans[n - 1].end = std::max(spans[n - 1].end, r.end);
            else
                spans[n++] = r;
        }
        spans.resize(n);
    }

    // Decline to advise a mapping if two tensors alias the same pages.
    bool finish() {
        merge(read);
        merge(discard);
        size_t i = 0;
        for (const auto a : read) {
            while (i < discard.size() && (discard[i].file < a.file ||
                   (discard[i].file == a.file && discard[i].end <= a.begin))) ++i;
            if (i < discard.size() && discard[i].file == a.file && discard[i].begin < a.end) return false;
        }
        return !read.empty();
    }
    size_t bytes() const {
        size_t n = 0;
        for (const auto r : read) n += r.size();
        return n;
    }
};

}  // namespace hy4
