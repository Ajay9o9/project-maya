#include "../src/hy4/hy4_eg_join.hpp"
#include <functional>
#include <type_traits>
#include <vector>

struct Lookup {
    int calls = 0;
    double seconds = 0;
    void wait() {
        ++calls;
        seconds = 0.125;
    }
};

using Guard = hy4::EngramJoin<Lookup>;
static_assert(!std::is_copy_constructible<Guard>::value, "one window owns the wait");
static_assert(!std::is_move_assignable<Guard>::value, "no temporary guard assignment");

// Delay work until wait() and complete the workers in reverse order.
struct Deferred {
    int workers;
    std::function<void(int)> work;
    int size() const { return workers; }
    void start(std::function<void(int)> f) { work = f; }
    void wait() {
        for (int i = workers - 1; i >= 0; --i) work(i);
        work = nullptr;
    }
};

static bool modules() {
    for (int threads : {1, 3, 8, 16}) {
        Deferred pool{threads, {}};
        for (int rows : {1, 17, 128, 1023, 1024}) {
            int published = 0;
            bool ordered = true;
            std::vector<int> seen(4 * rows);
            hy4::read_engram_modules(pool, 4, rows, [&](int e, int t) {
                if (e != published || t < 0 || t >= rows) ordered = false;
                else ++seen[e * rows + t];
            }, [&](int e) {
                if (e != published || pool.work) ordered = false;
                for (int t = 0; t < rows; ++t)
                    if (seen[e * rows + t] != 1) ordered = false;
                ++published;
            });
            if (!ordered || published != 4) return false;
        }
    }
    return true;
}

int main() {
    if (!modules()) return 6;
    double total = 5;
    Lookup job;
    {
        Guard idle(nullptr, total, job.seconds);
        idle.finish();
    }
    if (job.calls || total != 5) return 1;
    {
        Guard normal(&job, total, job.seconds);
        if (job.calls || total != 5) return 2;
    }
    if (job.calls != 1 || total != 130) return 3;
    {
        Guard graph(&job, total, job.seconds);
        graph.finish();
        graph.finish();
        if (job.calls != 2 || total != 255) return 4;
    }
    return job.calls == 2 && total == 255 ? 0 : 5;
}
