// tests/hy4_lane_concurrent_test.cpp - verify hy4::Lane::parallel_for is thread-safe across concurrent callers
// (regression test for multi-GPU stage_worker threads concurrently staging unpinned experts).
#include "hy4_lane.hpp"
#include "ggml.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// Check the single-node decode schedule against the serial, three-phase
// path. Use several blocks per projection and repeated experts within a batch.
static int test_pipeline() {
    hy4::Lane serial(0), parallel(3);
    if (parallel.nodes() != 1) return 77;
    constexpr int E = 768, F = 768, experts = 7;
    std::mt19937 rng(12345);
    for (const auto type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
        hy4::CpuExperts ex;
        std::string err;
        if (!ex.init(type, type, E, F, err)) {
            std::fprintf(stderr, "CPU format unavailable: %s\n", err.c_str());
            return 77;
        }
        std::vector<uint8_t> gate(ex.g_stride * experts), up(gate.size()), down(ex.d_stride * experts);
        for (auto* w : {&gate, &up, &down}) {
            for (auto& byte : *w) byte = (uint8_t) rng();
            const uint16_t scale = 0x1800;  // normal F16 scale, at the start of each block
            for (size_t i = 0; i < w->size(); i += ggml_type_size(type))
                std::memcpy(w->data() + i, &scale, sizeof(scale));
        }
        ex.gate = gate.data();
        ex.up = up.data();
        ex.down = down.data();
        ex.limit = 7.0f;
        for (int tokens : {1, 3, 6, 16, 17}) {
            std::vector<float> x(tokens * E), want(x.size()), got(x.size());
            std::vector<hy4::CpuEntry> entries;
            for (float& value : x) value = ((int) (rng() % 8192) - 4096) / 4096.0f;
            for (int t = 0; t < tokens; ++t) {
                entries.push_back({t, 0, 0.2f});
                for (int k = 0; k < 3; ++k)
                    entries.push_back({t, 1 + (t + k) % (experts - 1), 0.1f * (k + 1)});
            }
            hy4::cpu_experts(serial, ex, entries, x.data(), tokens, want.data());
            for (int run = 0; run < 8; ++run) {
                hy4::cpu_experts(parallel, ex, entries, x.data(), tokens, got.data());
                if (std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "pipeline mismatch type=%d tokens=%d run=%d\n", (int) type, tokens, run);
                    return 1;
                }
            }
        }
    }
    std::puts("hy4_lane_pipeline_test: PASS");
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--pipeline") == 0) return test_pipeline();
    hy4::Lane lane(4);
    constexpr int kCallers = 4;
    constexpr int kRounds = 400;
    constexpr int kItems = 32;

    std::atomic<int> failures{0};
    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (int c = 0; c < kCallers; ++c) {
        callers.emplace_back([&, c]() {
            std::vector<int> seen(kItems, 0);
            for (int r = 0; r < kRounds; ++r) {
                std::fill(seen.begin(), seen.end(), 0);
                const int tag = (c + 1) * 100000 + r;
                lane.parallel_for(kItems, [&](int i) {
                    seen[(size_t) i] = tag + i;
                });
                for (int i = 0; i < kItems; ++i) {
                    if (seen[(size_t) i] != tag + i) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
    }
    for (auto& t : callers) t.join();

    if (failures.load() != 0) {
        std::fprintf(stderr, "hy4_lane_concurrent_test: FAIL (%d mismatches)\n", failures.load());
        return 1;
    }
    std::printf("hy4_lane_concurrent_test: PASS (%d callers x %d rounds x %d items)\n", kCallers, kRounds, kItems);
    return 0;
}
