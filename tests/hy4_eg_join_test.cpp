#include "../src/hy4/hy4_eg_join.hpp"
#include <type_traits>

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

int main() {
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
