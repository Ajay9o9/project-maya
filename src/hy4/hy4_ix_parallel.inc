// CUDA, Hy4.1-Flash decode only. Included inside hy4::k's anonymous namespace
// after ord_key. The indexer picks 511 complete groups of four, then the tail.
// The optional work rows are disjoint from the scores and owned by this call.
namespace ix_parallel {

constexpr int threads = 1024;
constexpr int top = 511;
constexpr int capacity = 3584;
constexpr int sample_size = 2048;
constexpr int min_groups = 4096;

// Every warp participates. Only 32 totals need to cross warp boundaries.
struct Scan {
    int sums[32];

    __device__ __forceinline__ int exclusive(int n, int& total) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        int x = n;
#pragma unroll
        for (int i = 1; i < 32; i <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, x, i);
            if (lane >= i) x += v;
        }
        if (lane == 31) sums[warp] = x;
        __syncthreads();
        int y = sums[lane];
#pragma unroll
        for (int i = 1; i < 32; i <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, y, i);
            if (lane >= i) y += v;
        }
        total = __shfl_sync(0xffffffffu, y, 31);
        const int prior = __shfl_sync(0xffffffffu, y, warp) - sums[warp];
        __syncthreads();
        return prior + x - n;
    }
};

// The histogram is in ascending key order. Find the bin containing the
// requested rank in descending order and its one-based rank within that bin.
template <int bits, int copies>
__device__ __forceinline__ void choose(Scan& scan, const unsigned* hist, int rank,
                                      unsigned& digit, int& remaining) {
    constexpr int bins = 1 << bits, per = bins / threads;
    const int first = bins - 1 - per * threadIdx.x;
    int count[per] = {}, sum = 0;
#pragma unroll
    for (int i = 0; i < per; ++i) {
#pragma unroll
        for (int j = 0; j < copies; ++j) count[i] += hist[j * bins + first - i];
        sum += count[i];
    }
    int total;
    int before = scan.exclusive(sum, total);
    if (before < rank && rank <= before + sum) {
#pragma unroll
        for (int i = 0; i < per; ++i) {
            if (rank <= before + count[i]) {
                digit = first - i;
                remaining = rank - before;
                break;
            }
            before += count[i];
        }
    }
    __syncthreads();
}

// Estimate a lower cutoff for the finalists from evenly spaced sample pairs.
// This is just a hint. The mask and its population below determine whether
// it's safe to use, even for a skewed distribution or a row full of ties.
__global__ void __launch_bounds__(threads) suggest(const float* __restrict__ scores, size_t ld,
                                                   const int* __restrict__ pos, unsigned* __restrict__ work) {
    const int t = blockIdx.x, n = pos[t] / 4;
    if (n <= min_groups) return;
    __shared__ unsigned hist[4096], digit;
    __shared__ int remaining;
    __shared__ Scan scan;
    const float* sc = scores + (size_t) t * ld;
    for (int i = threadIdx.x; i < 4096; i += threads) hist[i] = 0;
    __syncthreads();
#pragma unroll
    for (int i = threadIdx.x; i < sample_size; i += threads) {
        const int g = (int) (((int64_t) n * (1 + (i & ~1))) / sample_size) + (i & 1);
        atomicAdd(&hist[ord_key(sc[g]) >> 20], 1u);
    }
    __syncthreads();
    // Aim for about 1,200 groups before ties, leaving room for the last bin.
    const int rank = max(1, (1200 * sample_size + n / 2) / n);
    choose<12, 1>(scan, hist, rank, digit, remaining);
    if (threadIdx.x == 0) work[(size_t) t * ld] = digit << 20;
}

// One word per 32 consecutive scores. The whole row is checked, including
// all scores sharing the high digit of the proposed cutoff.
__global__ void __launch_bounds__(256) mark(const float* __restrict__ scores, size_t ld,
                                           const int* __restrict__ pos, unsigned* __restrict__ work) {
    const int t = blockIdx.y, n = pos[t] / 4;
    if (n <= min_groups) return;
    unsigned* row = work + (size_t) t * ld;
    const unsigned bound = row[0];
    const int lane = threadIdx.x & 31;
    const float* sc = scores + (size_t) t * ld;
    for (int i = blockIdx.x * 256 + threadIdx.x; i - lane < n; i += gridDim.x * 256) {
        const unsigned bits = __ballot_sync(0xffffffffu, i < n && ord_key(sc[i]) >= bound);
        if (lane == 0) row[1 + (i >> 5)] = bits;
    }
}

// Exact radix selection, first the high 12 bits, then two 10-bit digits.
// Keep only scores whose higher digits match the selected prefix.
template <int shift, int bits, int copies>
__device__ __forceinline__ void refine(const float* sc, const unsigned* compact, int count, Scan& scan,
                                      unsigned* hist, unsigned& digit, int& remaining, unsigned& prefix, int& rank) {
    constexpr int bins = 1 << bits;
    constexpr unsigned mask = (unsigned) (~uint64_t(0) << (shift + bits));
    for (int i = threadIdx.x; i < bins * copies; i += threads) hist[i] = 0;
    __syncthreads();
    const int start = ((threadIdx.x >> 5) % copies) * bins;
    for (int i = threadIdx.x; i < count; i += threads) {
        const unsigned key = compact ? compact[i] : ord_key(sc[i]);
        if ((key & mask) == prefix) atomicAdd(hist + start + ((key >> shift) & (bins - 1)), 1u);
    }
    __syncthreads();
    choose<bits, copies>(scan, hist, rank, digit, remaining);
    prefix |= digit << shift;
    rank = remaining;
}

// Each warp owns a strip of columns. Count strictly greater and equal keys
// separately, so that taking the earliest ties preserves the original order.
__device__ __forceinline__ void emit(const float* sc, const unsigned* compact, const int* indices, int count,
                                    unsigned threshold, int take, int* keys, Scan& scan) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int span = 32 * ((count + threads - 1) / threads);
    const int begin = warp * span + lane, end = min(count, (warp + 1) * span);
    int greater = 0, ties = 0;
    for (int i = begin; i < end; i += 32) {
        const unsigned k = compact ? compact[i] : ord_key(sc[i]);
        greater += k > threshold;
        ties += k == threshold;
    }
    // The prefix at lane zero counts only preceding warps.
    int total;
    int g = scan.exclusive(greater, total), e = scan.exclusive(ties, total);
    g = __shfl_sync(0xffffffffu, g, 0);
    e = __shfl_sync(0xffffffffu, e, 0);
    const unsigned before = (1u << lane) - 1;
    for (int i = begin; i - lane < end; i += 32) {
        const unsigned k = i < end ? (compact ? compact[i] : ord_key(sc[i])) : 0;
        const unsigned high = __ballot_sync(0xffffffffu, i < end && k > threshold);
        const unsigned same = __ballot_sync(0xffffffffu, i < end && k == threshold);
        if (!(high | same)) continue;
        const int prior_ties = e + __popc(same & before);
        if (i < end && (k > threshold || (k == threshold && prior_ties < take))) {
            const int slot = g + __popc(high & before) + min(prior_ties, take);
            const int group = compact ? indices[i] : i;
#pragma unroll
            for (int j = 0; j < 4; ++j) keys[4 * slot + j] = 4 * group + j;
        }
        g += __popc(high);
        e += __popc(same);
    }
}

__global__ void __launch_bounds__(threads) select_rows(const float* __restrict__ scores, size_t ld,
                                                       const int* __restrict__ pos, int* __restrict__ keys,
                                                       int ldk, int* __restrict__ nk,
                                                       const unsigned* __restrict__ work) {
    const int tid = threadIdx.x, t = blockIdx.x, p = pos[t], n = p / 4;
    int* dest = keys + (size_t) t * ldk;
    if (n <= top) {
        for (int i = tid; i <= p; i += threads) dest[i] = i;
        if (tid == 0) nk[t] = p + 1;
        return;
    }
    __shared__ Scan scan;
    __shared__ unsigned hist[4096], candidate[capacity], digit;
    __shared__ int group[capacity], remaining;
    const float* sc = scores + (size_t) t * ld;
    const unsigned* compact = nullptr;
    int count = n;
    if (n > min_groups && work) {
        const unsigned* words = work + (size_t) t * ld + 1;
        const int nw = (n + 31) / 32, per = (nw + threads - 1) / threads;
        const int begin = tid * per, end = min(nw, begin + per);
        int hits = 0, total;
        for (int i = begin; i < end; ++i) hits += __popc(words[i]);
        int offset = scan.exclusive(hits, total);
        // Every excluded key is smaller than every included key. If this
        // bracket misses the rank or exceeds the buffer, use the full row.
        if (total >= top && total <= capacity) {
            for (int i = begin; i < end; ++i) {
                for (unsigned m = words[i]; m; m &= m - 1) {
                    const int g = 32 * i + __ffs(m) - 1;
                    group[offset] = g;
                    candidate[offset++] = ord_key(sc[g]);
                }
            }
            compact = candidate;
            count = total;
        }
    }
    unsigned threshold = 0;
    int take = top;
    refine<20, 12, 1>(sc, compact, count, scan, hist, digit, remaining, threshold, take);
    refine<10, 10, 2>(sc, compact, count, scan, hist, digit, remaining, threshold, take);
    refine<0, 10, 2>(sc, compact, count, scan, hist, digit, remaining, threshold, take);
    emit(sc, compact, group, count, threshold, take, dest, scan);
    if (tid <= p % 4) dest[4 * top + tid] = 4 * n + tid;
    if (tid == 0) nk[t] = 4 * top + p % 4 + 1;
}

}  // namespace ix_parallel
