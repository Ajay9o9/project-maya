#include "../src/hy4/hy4_direct_load.hpp"

#include <atomic>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#if defined(__linux__) && defined(O_DIRECT)
int main() {
    std::mt19937 rng(3090);
    std::vector<uint8_t> reference((5u << 20) + 701);
    for (uint8_t& v : reference) v = (uint8_t) rng();

    char name[] = "hy4-load-XXXXXX";
    const int fd = ::mkstemp(name);
    if (fd < 0) return 1;
    hy4::WeightFile file;
    size_t bytes = 0;
    const bool wrote = ::write(fd, reference.data(), reference.size()) == (ssize_t) reference.size();
    ::close(fd);
    const uint8_t* mapped = wrote ? file.map(name, bytes) : nullptr;
    if (::unlink(name) != 0 || !wrote) return 2;
    if (!mapped) return 77;   // no direct I/O on the test filesystem
    if (bytes != reference.size() || !file.active() || std::memcmp(mapped, reference.data(), bytes)) return 3;

    hy4::WeightBuffer good(65536), bad(1023);
    uint8_t single = 0;
    if (bad.copy_to(file, 0, 1, &single) || good.copy_to(file, bytes, 1, &single) ||
        good.copy_to(file, bytes - 1, 2, &single) || good.copy_to(file, SIZE_MAX, 1, &single) ||
        good.copy_to(file, 0, SIZE_MAX, &single) || good.copy_to(file, 0, 1, nullptr) ||
        good.copy_to(file, 0, 0, &single)) return 4;
    if (good.read(file, 41, 100, [](size_t, const uint8_t*, size_t) { return false; })) return 5;

    // Concurrent gathers include unaligned starts, multi-piece slices, and
    // the last non-page-aligned bytes of an already unlinked file.
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    for (int w = 0; w < 4; ++w) {
        workers.emplace_back([&, w]() {
            std::mt19937 ranges(940 + w);
            hy4::WeightBuffer tmp(65536u << w);
            std::vector<uint8_t> dst((1u << 20) + 2);
            for (int i = 0; i < 64; ++i) {
                const size_t n = 1 + ranges() % (dst.size() - 2);
                size_t off = ranges() % (bytes - n);
                if (i % 5 == 0) off = bytes - n;
                if (i % 5 == 1) off = 4095;
                if (i % 5 == 2) off = 0;
                dst[0] = dst[n + 1] = 71;
                if (!tmp.copy_to(file, off, n, dst.data() + 1) || dst[0] != 71 || dst[n + 1] != 71 ||
                    std::memcmp(dst.data() + 1, reference.data() + off, n)) {
                    ok.store(false);
                    break;
                }
            }
        });
    }
    for (auto& t : workers) t.join();
    file.close();
    // Model use continues through the mapping after the loader is gone.
    if (!ok.load() || file.active() || good.copy_to(file, 0, 1, &single) ||
        std::memcmp(mapped, reference.data(), bytes) || ::munmap((void*) mapped, bytes)) return 6;
    std::puts("hy4_direct_load_test: ok");
    return 0;
}
#else
int main() { return 77; }
#endif
