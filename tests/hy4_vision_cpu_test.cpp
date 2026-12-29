// A small, deterministic tower. Uniform attention makes the output analytically
// predictable. The five-wide FFN and 2x2 patch merge exercise the row tails.
#include "../src/hy4/hy4_vision_cpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace hy4 {
// Only the full engine links the CPU lane and adjusts worker affinity.
void unpin_this_thread() {}
}  // namespace hy4

namespace {
float bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}
}  // namespace

int main() {
    using namespace hy4;
    VisionGeo g;
    g.heads = g.hd = 2;
    g.dim = 4;
    g.layers = g.patch = 1;
    g.ff = 5;
    g.out_dim = 16;
    g.eps = 0;
    constexpr int N = 16, M = 16, D = 4;
    constexpr uint16_t one = 0x3f80;
    float norm[D] = {1, 1, 1, 1}, patch[D * 3] = {1}, zero[M] = {}, nl[M] = {}, bias[M] = {};
    float up_bias[5] = {0, 0, 0, 0, 1};
    uint16_t qkv[3 * D * D] = {}, eye[M * M] = {}, att[D * D] = {}, up[5 * D] = {}, down[D * 5] = {};
    for (int i = 0; i < D; ++i) qkv[2 * D * D + i * D + i] = att[i * D + i] = one;
    for (int i = 0; i < M; ++i) {
        eye[i * M + i] = one;
        nl[i] = (float) i;
        bias[i] = (float) i / M;
    }
    down[2 * 5 + 4] = one;
    int called = 0;
    auto get_layer = [&](int i) {
        called += i + 1;
        return vision_cpu::Layer{norm, zero, norm, zero, qkv, zero, att, zero, up, up_bias, down, zero};
    };
    vision_cpu::Weights weights{patch, zero, norm, zero, bias, nl, eye, eye, get_layer};

    std::vector<float> patches(N * 3), h(N * D), rows;
    for (int i = 0; i < N; ++i) {
        const float a = i % 5 == 0 ? -1 : 1, b = i % 2 ? -1 : 1;
        patches[3 * i] = a;
        h[D * i + 1] = -a;
        h[D * i + 2] = b;
        h[D * i + 3] = -b;
    }
    std::string err;
    if (vision_cpu::encode(g, weights, 4, 3, patches, h, rows, err) ||
        vision_cpu::encode(g, weights, 4, 4, {}, h, rows, err) || called != 0)
        return 1;
    if (!vision_cpu::encode(g, weights, 4, 4, patches, h, rows, err) || called != 1 || rows.size() != 6 * M)
        return 2;
    // q=k=0. The mean value vector is (0.5, -0.5, 0, 0). The last hidden
    // unit has constant input 1 and feeds only channel 2.
    const float gelu1 = bf(0.5f * (1.0f + std::tanh(0.7978845608f * 1.044715f)));
    for (int r = 0; r < 6; ++r) {
        for (int k = 0; k < M; ++k) {
            const float got = rows[r * M + k];
            if (r % 3 == 2) {
                if (got != nl[k]) return 3;
                continue;
            }
            const int y = (r / 3) * 2 + (k % 4) / 2, x = (r % 3) * 2 + k % 2;
            const float a = (4 * y + x) % 5 == 0 ? -0.5f : 1.5f, b = x % 2 ? -1.0f : 1.0f;
            const float z[D] = {a, -a, b + gelu1, -b};
            float ss = 0;
            for (float v : z) ss += v * v;
            const float v = bf(z[k / 4] / std::sqrt(ss / D));
            const float want = bf(0.5f * v * (1.0f + std::erf(v / std::sqrt(2.0f)))) + bias[k];
            if (!(std::abs(got - want) < 1e-5f)) {
                std::fprintf(stderr, "row %d column %d: expected %g, got %g\n", r, k, want, got);
                return 4;
            }
        }
    }
    return 0;
}
