#pragma once

namespace hy4 {

// Each module owns a disjoint range of host rows. Publish it once all its
// threads have finished. The GPU can use those rows while we read the next.
template<class Pool, class Read, class Publish>
inline void read_engram_modules(Pool& pool, int modules, int rows, Read read, Publish publish) {
    const int n = pool.size();
    for (int e = 0; e < modules; ++e) {
        pool.start([&, e](int worker) {
            for (int t = worker; t < rows; t += n) read(e, t);
        });
        pool.wait();
        publish(e);
    }
}

// One owner for the lookup started by this window. A temporary guard would join
// at the end of the assignment, serializing the lookup with every GPU layer.
template<class Worker>
class EngramJoin {
    Worker* worker_;
    double& total_ms_;
    const double& elapsed_s_;
public:
    EngramJoin(Worker* worker, double& total_ms, const double& elapsed_s)
        : worker_(worker), total_ms_(total_ms), elapsed_s_(elapsed_s) {}
    EngramJoin(const EngramJoin&) = delete;
    EngramJoin& operator=(const EngramJoin&) = delete;
    ~EngramJoin() { finish(); }

    // Graph capture needs all modules ready. Otherwise engram() waits for
    // individual modules, and the window joins on exit, including error paths.
    void finish() {
        if (worker_ == nullptr) return;
        worker_->wait();
        total_ms_ += elapsed_s_ * 1e3;
        worker_ = nullptr;
    }
};

}  // namespace hy4
