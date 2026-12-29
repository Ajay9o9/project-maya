#include "hy4_vision_cpu.hpp"

#include "hy4_tp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

// Keep the portable implementation available in every build. The optimized
// dot products run only on a host with AVX-512 BF16 support.
#if defined(__x86_64__) && !defined(_MSC_VER) && \
    ((defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 12))
#include <immintrin.h>
#define HY4_CPU_BF16 1
#endif

namespace hy4::vision_cpu {
namespace {

uint16_t pack(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (uint16_t) ((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

float unpack(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float dot(const float* a, const float* b, int n) {
    float sum[8] = {};
    int i = 0;
    for (; i + 7 < n; i += 8)
        for (int j = 0; j < 8; ++j) sum[j] += a[i + j] * b[i + j];
    float result = 0;
    for (float f : sum) result += f;
    for (; i < n; ++i) result += a[i] * b[i];
    return result;
}

void portable(const uint16_t* x, const uint16_t* w, float* y, int nr, int nc, int width, int stride) {
    for (int i = 0; i < nr; ++i) {
        for (int j = 0; j < nc; ++j) {
            float sum = 0;
            for (int k = 0; k < width; ++k) sum += unpack(x[i * width + k]) * unpack(w[j * width + k]);
            y[i * stride + j] = sum;
        }
    }
}

#ifdef HY4_CPU_BF16
__attribute__((target("avx512bf16,avx512f,avx512bw")))
void block_bf16(const uint16_t* x, const uint16_t* w, float* y, int width, int stride) {
    __m512 acc[4][4];
    for (auto& row : acc)
        for (auto& a : row) a = _mm512_setzero_ps();
    for (int k = 0; k < width; k += 32) {
        const __mmask32 mask = width - k >= 32 ? ~0u : (1u << (width - k)) - 1u;
        __m512bh wt[4];
        for (int j = 0; j < 4; ++j)
            wt[j] = (__m512bh) _mm512_maskz_loadu_epi16(mask, w + j * width + k);
        for (int i = 0; i < 4; ++i) {
            const __m512bh a = (__m512bh) _mm512_maskz_loadu_epi16(mask, x + i * width + k);
            for (int j = 0; j < 4; ++j) acc[i][j] = _mm512_dpbf16_ps(acc[i][j], a, wt[j]);
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) y[i * stride + j] = _mm512_reduce_add_ps(acc[i][j]);
}
#endif

class Compute {
public:
    explicit Compute(int n) : pool(n, 0.0001) {
#ifdef HY4_CPU_BF16
        fast = __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512bw");
#endif
    }

    // Calls are blocking. Workers never allocate or use a device API.
    template <typename F>
    void run(int count, F fn) {
        const int nth = pool.size();
        pool.start([&](int i) {
            const int start = (int) ((int64_t) count * i / nth);
            const int end = (int) ((int64_t) count * (i + 1) / nth);
            for (int j = start; j < end; ++j) fn(j, i);
        });
        pool.wait();
    }

    void matmul(const uint16_t* x, const uint16_t* w, float* out, int nr, int nc, int width) {
        // Partition by output column panel. Keep a panel of weights hot for
        // several patches, even for the wider MLP and projector matrices.
        constexpr int panel = 32;
        run((nc + panel - 1) / panel, [&](int p, int) {
            for (int i = 0; i < nr; i += 4) {
                for (int j = p * panel; j < std::min(nc, (p + 1) * panel); j += 4) {
                    const uint16_t* a = x + (size_t) i * width;
                    const uint16_t* b = w + (size_t) j * width;
                    float* c = out + (size_t) i * nc + j;
#ifdef HY4_CPU_BF16
                    if (fast && i + 4 <= nr && j + 4 <= nc) {
                        block_bf16(a, b, c, width, nc);
                        continue;
                    }
#endif
                    portable(a, b, c, std::min(4, nr - i), std::min(4, nc - j), width, nc);
                }
            }
        });
    }

    void norm(const float* h, const float* w, const float* bias, uint16_t* y, int n, int dim, float eps) {
        run(n, [&](int r, int) {
            const float* src = h + (size_t) r * dim;
            float mean = 0;
            for (int j = 0; j < dim; ++j) mean += src[j];
            mean /= dim;
            float ss = 0;
            for (int j = 0; j < dim; ++j) {
                const float v = src[j] - mean;
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / dim + eps);
            for (int j = 0; j < dim; ++j) y[(size_t) r * dim + j] = pack((src[j] - mean) * inv * w[j] + bias[j]);
        });
    }

    // A single score row per worker bounds scratch even for large images.
    void attention(const float* qkv, int n, int heads, int hd, uint16_t* out, float* work) {
        const int dim = heads * hd, step = 3 * dim;
        const float scale = 1.0f / std::sqrt((float) hd);
        run(heads * n, [&](int job, int thread) {
            float* scores = work + (size_t) thread * (n + hd);
            float* dst = scores + n;
            const int h = job / n, r = job % n;
            const float* q = qkv + (size_t) r * step + h * hd;
            const float* kv = qkv + dim + h * hd;
            float high = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < n; ++i) {
                scores[i] = dot(q, kv + (size_t) i * step, hd) * scale;
                high = std::max(high, scores[i]);
            }
            float sum = 0;
            for (int i = 0; i < n; ++i) sum += (scores[i] = std::exp(scores[i] - high));
            std::fill_n(dst, hd, 0.0f);
            const float inv = 1.0f / sum;
            for (int i = 0; i < n; ++i) {
                const float s = scores[i] * inv;
                const float* v = kv + (size_t) i * step + dim;
                for (int j = 0; j < hd; ++j) dst[j] += s * v[j];
            }
            uint16_t* z = out + (size_t) r * dim + h * hd;
            for (int j = 0; j < hd; ++j) z[j] = pack(dst[j]);
        });
    }

private:
    Crew pool;
#ifdef HY4_CPU_BF16
    bool fast = false;
#endif
};
}  // namespace

bool encode(const VisionGeo& g, const Weights& w, int gh, int gw, const std::vector<float>& patches,
            std::vector<float>& h, std::vector<float>& rows, std::string& err) {
    const int D = g.dim, F = g.ff, O = g.out_dim;
    if (gh < 2 || gw < 2 || gh % 2 || gw % 2 || g.merge != 2 || g.patch <= 0 || g.patch > 1024 ||
        D <= 0 || D > 65536 || O <= 0 || O > 65536 || F <= 0 || F > 262144 || g.layers < 0 ||
        g.heads <= 0 || (int64_t) g.heads * g.hd != D ||
        (int64_t) gh * gw > g.max_pixels / (g.patch * g.patch) ||
        (int64_t) gh * gw * g.heads > std::numeric_limits<int>::max()) {
        err = "vision: invalid host encoder geometry";
        return false;
    }
    const int n = gh * gw, oh = gh / 2, ow = gw / 2, nb = oh * ow;
    const int P = 3 * g.patch * g.patch, M = 4 * D;
    const size_t nd = (size_t) n * D;
    if (patches.size() != (size_t) n * P || h.size() != nd) {
        err = "vision: incompatible host patch or position table";
        return false;
    }
    const int threads = (int) std::clamp(std::thread::hardware_concurrency() / 2, 1u, 12u);
    Compute ops(threads);
    ops.run(n, [&](int r, int) {
        const float* px = patches.data() + (size_t) r * P;
        for (int i = 0; i < D; ++i)
            h[(size_t) r * D + i] += dot(px, w.patch + (size_t) i * P, P) + w.patch_bias[i];
    });

    const int tile = std::min(n, 1024);
    std::vector<float> qkv(std::max(3 * nd, (size_t) nb * O)), tmp(std::max(nd, (size_t) tile * F));
    std::vector<float> work((size_t) threads * (n + g.hd));
    std::vector<uint16_t> x(tmp.size());
    auto residual = [&](float* dst, const float* bias, int count) {
        ops.run(count, [&](int r, int) {
            const size_t start = (size_t) r * D;
            for (int i = 0; i < D; ++i) dst[start + i] += tmp[start + i] + bias[i];
        });
    };
    for (int layer = 0; layer < g.layers; ++layer) {
        const Layer v = w.layer(layer);
        ops.norm(h.data(), v.ln1w, v.ln1b, x.data(), n, D, g.eps);
        ops.matmul(x.data(), v.qkv, qkv.data(), n, 3 * D, D);
        ops.run(n, [&](int r, int) {
            for (int i = 0; i < 3 * D; ++i) qkv[(size_t) r * 3 * D + i] += v.bqkv[i];
        });
        ops.attention(qkv.data(), n, g.heads, g.hd, x.data(), work.data());
        ops.matmul(x.data(), v.output, tmp.data(), n, D, D);
        residual(h.data(), v.bias, n);
        for (int first = 0; first < n; first += tile) {
            const int count = std::min(tile, n - first);
            float* part = h.data() + (size_t) first * D;
            ops.norm(part, v.ln2w, v.ln2b, x.data(), count, D, g.eps);
            ops.matmul(x.data(), v.up, tmp.data(), count, F, D);
            ops.run(count, [&](int r, int) {
                const size_t start = (size_t) r * F;
                for (int i = 0; i < F; ++i) {
                    const float z = tmp[start + i] + v.b1[i];
                    x[start + i] = pack(0.5f * z * (1.0f + std::tanh(0.7978845608f * (z + 0.044715f * z * z * z))));
                }
            });
            ops.matmul(x.data(), v.down, tmp.data(), count, D, F);
            residual(part, v.b2, count);
        }
    }
    ops.run(n, [&](int r, int) {
        float* row = h.data() + (size_t) r * D;
        const float inv = 1.0f / std::sqrt(dot(row, row, D) / D + g.eps);
        for (int j = 0; j < D; ++j) row[j] = row[j] * inv * w.norm[j];
    });
    // Flatten a 2x2 neighbourhood in [channel, y, x] order.
    ops.run(nb, [&](int b, int) {
        const int by = b / ow, bx = b % ow;
        uint16_t* dst = x.data() + (size_t) b * M;
        for (int i = 0; i < M; ++i) {
            const int y = by * 2 + (i / 2) % 2, xx = bx * 2 + i % 2;
            dst[i] = pack(h[((size_t) y * gw + xx) * D + i / 4]);
        }
    });
    ops.matmul(x.data(), w.merge, tmp.data(), nb, M, M);
    ops.run(nb, [&](int b, int) {
        const size_t start = (size_t) b * M;
        for (int i = 0; i < M; ++i) {
            const float z = tmp[start + i] + w.bias0[i];
            x[start + i] = pack(0.5f * z * (1.0f + std::erf(z * 0.7071067812f)));
        }
    });
    ops.matmul(x.data(), w.project, qkv.data(), nb, O, M);
    rows.resize((size_t) oh * (ow + 1) * O);
    ops.run(oh, [&](int y, int) {
        float* dst = rows.data() + (size_t) y * (ow + 1) * O;
        for (int b = 0; b < ow; ++b) {
            const float* src = qkv.data() + ((size_t) y * ow + b) * O;
            for (int j = 0; j < O; ++j) dst[j] = src[j] + w.bias2[j];
            dst += O;
        }
        std::copy_n(w.newline, O, dst);
    });
    return true;
}

}  // namespace hy4::vision_cpu
