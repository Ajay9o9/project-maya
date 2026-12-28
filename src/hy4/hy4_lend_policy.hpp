// Single-GPU expert placement in borrowed VRAM. Pure host code for hy4_lend_test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hy4 {

// A record has one owner for its lifetime. A refill can change the expert but
// must keep the layer, since the gate/up/down sizes can differ across layers.
struct LendOwner {
    int layer, capacity;
    size_t bytes;
};
struct LendRecord {
    int layer;
    size_t offset;
};

// Allocate from the high end, one record per layer per pass. A short prompt
// reclaims a suffix of these records without moving the surviving weights.
inline std::vector<LendRecord> lend_layout(size_t floor, size_t top, const std::vector<LendOwner>& owners) {
    std::vector<LendRecord> out;
    top &= ~size_t(255);
    if (floor >= top) return out;
    for (int round = 0;; ++round) {
        const size_t before = out.size();
        for (const auto& owner : owners) {
            if (owner.capacity <= round || owner.bytes == 0 || owner.bytes > top - floor) continue;
            const size_t offset = (top - owner.bytes) & ~size_t(255);
            if (offset < floor) continue;
            out.push_back({owner.layer, offset});
            top = offset;
        }
        if (before == out.size()) return out;
    }
}

struct LendMove {
    int layer, old_expert, new_expert, slot;
    float gain;
};

// Read only the current answer's accepted routes. The initial score contributes
// the equivalent of 32 tokens, even if the score file came from a longer run.
inline void lend_prior(float* scores, size_t count, int picks) {
    double sum = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i]) || scores[i] < 0) scores[i] = 0;
        sum += scores[i];
    }
    const double scale = sum > 0 ? 32.0 * picks / sum : 0;
    for (size_t i = 0; i < count; ++i) scores[i] = (float) (scores[i] * scale);
}

// Slots [grow, resident) are permanent. Their host pages may be cold.
// Only the KV prefix and the prompt records beyond resident may change.
struct LendPlan {
    std::vector<LendMove> moves;
    std::vector<float> score;
    std::vector<int> incoming, outgoing;

    void append(int layer, const std::vector<int>& slot, int grow, int resident, const uint32_t* counts,
                const float* prior) {
        score.resize(slot.size());
        incoming.clear();
        outgoing.clear();
        for (size_t i = 0; i < slot.size(); ++i) {
            score[i] = prior[i] + (float) counts[i];
            if (slot[i] < 0) incoming.push_back((int) i);
            else if (slot[i] < grow || slot[i] >= resident) outgoing.push_back((int) i);
        }
        const size_t n = std::min(incoming.size(), outgoing.size());
        if (n == 0) return;
        const auto hotter = [this](int a, int b) {
            return score[a] == score[b] ? a < b : score[a] > score[b];
        };
        std::partial_sort(incoming.begin(), incoming.begin() + n, incoming.end(), hotter);
        std::partial_sort(outgoing.begin(), outgoing.begin() + n, outgoing.end(),
                          [&](int a, int b) { return hotter(b, a); });
        for (size_t i = 0; i < n; ++i) {
            const int old = outgoing[i], next = incoming[i];
            const float gain = score[next] - score[old];
            if (gain <= 2.0f) break;   // avoid paying for small changes
            moves.push_back({layer, old, next, slot[old], gain});
        }
    }

    void limit(size_t cap) {
        if (moves.size() <= cap) return;
        std::stable_sort(moves.begin(), moves.end(), [](const LendMove& a, const LendMove& b) {
            return a.gain > b.gain;
        });
        moves.resize(cap);
    }
};

}  // namespace hy4
