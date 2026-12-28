// Optional direct reads for GPU weights. Keep the same read-only mapping for
// CPU experts. Both readers use the same file, even if the path is replaced.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hy4 {

class WeightFile {
    int fd_ = -1;
    size_t size_ = 0;

public:
    WeightFile() = default;
    ~WeightFile() { close(); }
    WeightFile(const WeightFile&) = delete;
    WeightFile& operator=(const WeightFile&) = delete;

    bool active() const { return fd_ >= 0; }
    void close() {
#if defined(__linux__)
        if (active()) ::close(fd_);
#endif
        fd_ = -1;
        size_ = 0;
    }

    // The caller owns the mapping. Closing the descriptor after upload leaves
    // the mapping valid. A null result selects Pack's normal mapping path.
    const uint8_t* map(const char* path, size_t& bytes) {
#if defined(__linux__) && defined(O_DIRECT)
        if (!path || active()) return nullptr;
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd < 0) return nullptr;
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
            (uint64_t) st.st_size <= std::numeric_limits<size_t>::max()) {
            const size_t n = (size_t) st.st_size;
            void* p = ::mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) {
                fd_ = fd;
                bytes = size_ = n;
                return (const uint8_t*) p;
            }
        }
        ::close(fd);
#else
        (void) path;
        (void) bytes;
#endif
        return nullptr;
    }

    // Report only complete slices. A short final read can still contain all
    // the requested bytes if the file ends inside the last aligned page.
    template<class Copy>
    bool read(size_t start, size_t len, void* buffer, size_t capacity, Copy copy) const {
#if defined(__linux__) && defined(O_DIRECT)
        constexpr size_t mask = 4095;
        if (!active() || !buffer || !len || ((uintptr_t) buffer & mask) || capacity <= mask ||
            (capacity & mask) || capacity > (64u << 20) || start >= size_ || len > size_ - start) return false;
        for (size_t done = 0; done < len;) {
            const size_t off = start + done;
            const size_t head = off & mask;
            const size_t want = std::min(capacity - head, len - done);
            const size_t aligned = (head + want + mask) & ~mask;
            ssize_t got;
            do {
                got = ::pread(fd_, buffer, aligned, (off_t) (off - head));
            } while (got < 0 && errno == EINTR);
            if (got < 0 || (size_t) got < head + want || !copy(done, (const uint8_t*) buffer + head, want)) return false;
            done += want;
        }
        return true;
#else
        (void) start;
        (void) len;
        (void) buffer;
        (void) capacity;
        (void) copy;
        return false;
#endif
    }
};

class WeightBuffer {
    void* data_ = nullptr;
    size_t capacity_;

public:
    explicit WeightBuffer(size_t bytes) : capacity_(bytes) {
#if defined(__linux__) && defined(O_DIRECT)
        if (bytes && bytes <= (64u << 20) && !(bytes & 4095) && ::posix_memalign(&data_, 4096, bytes) != 0)
            data_ = nullptr;
#endif
    }
    WeightBuffer(const WeightBuffer&) = delete;
    WeightBuffer& operator=(const WeightBuffer&) = delete;
    ~WeightBuffer() { std::free(data_); }

    template<class Copy>
    bool read(const WeightFile& file, size_t off, size_t len, Copy copy) const {
        return file.read(off, len, data_, capacity_, copy);
    }
    bool copy_to(const WeightFile& file, size_t off, size_t len, uint8_t* dst) const {
        return dst && read(file, off, len, [dst](size_t at, const uint8_t* data, size_t n) {
            std::memcpy(dst + at, data, n);
            return true;
        });
    }
};

}  // namespace hy4
