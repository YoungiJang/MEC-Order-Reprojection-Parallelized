// CUDA batch scorer for orderings: grow-shrink projection + BIC. Two kernels, chosen per chunk (see choose_thread):
// gs_thread_kernel (one thread per task (ordering, position)) and gs_warp_kernel (one warp per task). See gs_batch.h
// for the interface.
// The warp kernel is the warp-cooperative kernel of the CuPy prototype
// (prototype/gs_gpu_warp.py), made a template on the parent-set bound KMAX and on whether the covariance is staged
// in shared memory, and driven by an explicit task list so that a caller can score only the positions of an
// ordering that differ from a base ordering.

#include "gs_batch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsgpu {
namespace {

#define GS_CUDA_CHECK(call)                                                                              \
    do {                                                                                                 \
        const cudaError_t gs_err__ = (call);                                                             \
        if (gs_err__ != cudaSuccess) {                                                                   \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(gs_err__) + " (" + \
                                     #call + ")");                                                       \
        }                                                                                                \
    } while (0)

constexpr int kLanes = 32;
constexpr int kMaxWarpsPerBlock = 32;   // 1024 threads
constexpr int kNoCandidate = 0x7fffffff;
constexpr int kBounds[] = {8, 16, 24, 32, 48, 64};
constexpr int kNumBounds = 6;
// Kernel choice (KernelChoice::Auto): the thread kernel runs a chunk when its tasks can fill the device with one
// thread each (tasks >= SMs * resident threads per SM); a smaller chunk goes to the warp kernel, whose 32 lanes share
// the work of one task. Measured at p = 50: on full chunks the thread kernel is about 3x faster for every parent-set
// bound seen (16 to 48), while chunks of a few thousand tasks ran up to 50x faster on the warp kernel.

template <int KMAX>
struct Layout {
    static constexpr int LSZ = KMAX * (KMAX + 1) / 2;    // packed lower-triangular Cholesky factor
    static constexpr int DW = LSZ + 2 * KMAX + 2;        // doubles per warp: L, y, beta, sc[2]
    static constexpr int IW = KMAX + 4;                  // ints per warp: pa[KMAX], k, padding
};

inline int padded_p(int p) { return (p + 7) / 8 * 8; }

template <int KMAX>
std::size_t per_warp_bytes(int p) {
    return static_cast<std::size_t>(Layout<KMAX>::DW) * sizeof(double) +
           static_cast<std::size_t>(Layout<KMAX>::IW) * sizeof(int) + static_cast<std::size_t>(padded_p(p));
}

template <int KMAX>
std::size_t smem_bytes(int wpb, int p, bool smem_cov) {
    std::size_t bytes = smem_cov ? static_cast<std::size_t>(p) * p * sizeof(double) : 0;
    return bytes + static_cast<std::size_t>(wpb) * per_warp_bytes<KMAX>(p);
}

// Cholesky factor L (packed, row i at L + i(i+1)/2) of C[pa, pa], computed cooperatively by the warp.
__device__ __forceinline__ void chol(const double* __restrict__ C, int p, const int* pa, int k, double* L, int lane) {
    for (int c = 0; c < k; ++c) {
        const int pc = pa[c];
        const double* Lc = L + c * (c + 1) / 2;
        double s = C[pc * p + pc];
        for (int t = 0; t < c; ++t) s -= Lc[t] * Lc[t];
        const double dcc = sqrt(s);
        for (int i = c + lane; i < k; i += kLanes) {
            double* Li = L + i * (i + 1) / 2;
            if (i == c) {
                Li[c] = dcc;
                continue;
            }
            double s2 = C[pa[i] * p + pc];
            for (int t = 0; t < c; ++t) s2 -= Li[t] * Lc[t];
            Li[c] = s2 / dcc;
        }
        __syncwarp();
    }
}

// l = L^-1 C[pa, x]; returns |l|^2
__device__ __forceinline__ double fsolve(const double* __restrict__ C, int p, const int* pa, int k, const double* L,
                                         int x, double* l) {
    double ss = 0.0;
    for (int t = 0; t < k; ++t) {
        const double* Lt = L + t * (t + 1) / 2;
        double s = C[pa[t] * p + x];
        for (int u = 0; u < t; ++u) s -= Lt[u] * l[u];
        l[t] = s / Lt[t];
        ss += l[t] * l[t];
    }
    return ss;
}

template <int KMAX, bool SMEM_C>
__global__ void __launch_bounds__(kMaxWarpsPerBlock * kLanes)
gs_warp_kernel(const double* __restrict__ Cg, const int* __restrict__ orders, const int2* __restrict__ tasks,
               long long T, int p, double n_samples, double alpha, double* __restrict__ task_scores,
               int* __restrict__ flags) {
    extern __shared__ double smem[];
    const int wpb = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const double* C = Cg;
    double* base = smem;
    if constexpr (SMEM_C) {
        const int pp = p * p;
        for (int i = threadIdx.x; i < pp; i += blockDim.x) smem[i] = Cg[i];
        __syncthreads();
        C = smem;
        base = smem + pp;
    }
    constexpr int LSZ = Layout<KMAX>::LSZ;
    constexpr int DW = Layout<KMAX>::DW;
    constexpr int IW = Layout<KMAX>::IW;
    double* L = base + warp * DW;
    double* y = L + LSZ;
    double* beta = y + KMAX;
    double* sc = beta + KMAX;
    int* ibase = reinterpret_cast<int*>(base + wpb * DW);
    int* pa = ibase + warp * IW;
    int* kk = pa + KMAX;
    const int pstride = (p + 7) / 8 * 8;
    unsigned char* inpa = reinterpret_cast<unsigned char*>(ibase + wpb * IW) + warp * pstride;

    const long long task = static_cast<long long>(blockIdx.x) * wpb + warp;
    if (task >= T) return;
    const int2 tk = tasks[task];
    const int o = tk.x;
    const int j = tk.y;
    const int* ord = orders + static_cast<long long>(o) * p;
    const int v = ord[j];
    const double pen = 0.5 * log(n_samples) * alpha;
    const double Cvv = C[v * p + v];

    for (int i = lane; i < p; i += kLanes) inpa[i] = 0;
    if (lane == 0) {
        kk[0] = 0;
        sc[0] = -0.5 * n_samples * (1.0 + log(Cvv)) - pen;
    }
    __syncwarp();

    // ---- grow: add the predecessor with the highest local score while it strictly improves
    while (true) {
        const int k = kk[0];
        if (k > 0) chol(C, p, pa, k, L, lane);
        if (lane == 0) {
            const double ss = fsolve(C, p, pa, k, L, v, y);
            sc[1] = Cvv - ss;
        }
        __syncwarp();
        const double sig0 = sc[1];
        const double cur = sc[0];
        double bs = cur;
        int bq = kNoCandidate;
        if (k < KMAX) {
            double l[KMAX];
            for (int q = lane; q < j; q += kLanes) {
                const int w = ord[q];
                if (inpa[w]) continue;
                const double ll = fsolve(C, p, pa, k, L, w, l);
                const double d2 = C[w * p + w] - ll;
                if (d2 <= 0.0) continue;
                double cvw = C[w * p + v];
                for (int t = 0; t < k; ++t) cvw -= l[t] * y[t];
                const double s2 = sig0 - cvw * cvw / d2;
                if (s2 <= 0.0) continue;
                const double s = -0.5 * n_samples * (1.0 + log(s2)) - pen * (k + 2);
                if (s > bs || (s == bs && bq != kNoCandidate && q < bq)) {
                    bs = s;
                    bq = q;
                }
            }
        } else if (lane == 0) {
            flags[0] = 1;   // parent-set bound exceeded: the chunk must be re-run with a larger KMAX
        }
        for (int off = 16; off > 0; off >>= 1) {
            const double ob = __shfl_down_sync(0xffffffffu, bs, off);
            const int oq = __shfl_down_sync(0xffffffffu, bq, off);
            if (ob > bs || (ob == bs && oq < bq)) {
                bs = ob;
                bq = oq;
            }
        }
        bs = __shfl_sync(0xffffffffu, bs, 0);
        bq = __shfl_sync(0xffffffffu, bq, 0);
        if (bq == kNoCandidate) break;
        if (lane == 0) {
            const int w = ord[bq];
            pa[k] = w;
            inpa[w] = 1;
            kk[0] = k + 1;
            sc[0] = bs;
        }
        __syncwarp();
    }
    if (lane == 0) atomicMax(flags + 1, kk[0]);

    // ---- shrink: remove the parent whose removal gives the highest score while it strictly improves
    while (true) {
        const int k = kk[0];
        if (k == 0) break;
        chol(C, p, pa, k, L, lane);
        if (lane == 0) {
            const double ss = fsolve(C, p, pa, k, L, v, y);
            sc[1] = Cvv - ss;
            for (int t = k - 1; t >= 0; --t) {   // beta = L^-T y
                double s = y[t];
                for (int u = t + 1; u < k; ++u) s -= L[u * (u + 1) / 2 + t] * beta[u];
                beta[t] = s / L[t * (t + 1) / 2 + t];
            }
        }
        __syncwarp();
        const double sig0 = sc[1];
        const double cur = sc[0];
        double bs = cur;
        int bi = kNoCandidate;
        {
            double x[KMAX];
            for (int i = lane; i < k; i += kLanes) {
                double g = 0.0;   // |L^-1 e_i|^2 = (C[Pa,Pa]^-1)_ii
                for (int t = i; t < k; ++t) {
                    const double* Lt = L + t * (t + 1) / 2;
                    double s = (t == i) ? 1.0 : 0.0;
                    for (int u = i; u < t; ++u) s -= Lt[u] * x[u];
                    x[t] = s / Lt[t];
                    g += x[t] * x[t];
                }
                const double s2 = sig0 + beta[i] * beta[i] / g;
                const double s = -0.5 * n_samples * (1.0 + log(s2)) - pen * k;
                if (s > bs || (s == bs && bi != kNoCandidate && i < bi)) {
                    bs = s;
                    bi = i;
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const double ob = __shfl_down_sync(0xffffffffu, bs, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ob > bs || (ob == bs && oi < bi)) {
                bs = ob;
                bi = oi;
            }
        }
        bs = __shfl_sync(0xffffffffu, bs, 0);
        bi = __shfl_sync(0xffffffffu, bi, 0);
        if (bi == kNoCandidate) break;
        if (lane == 0) {
            inpa[pa[bi]] = 0;
            pa[bi] = pa[k - 1];
            kk[0] = k - 1;
            sc[0] = bs;
        }
        __syncwarp();
    }
    if (lane == 0) task_scores[task] = sc[0];
}

// ---- the default kernel: one thread per task. The same arithmetic as gs_warp_kernel in the same order (so the same
// scores), but every thread runs the whole grow-shrink search of its task serially, with its Cholesky factor and
// vectors in local memory.
__device__ __forceinline__ void chol_serial(const double* __restrict__ C, int p, const int* pa, int k, double* L) {
    for (int c = 0; c < k; ++c) {
        const int pc = pa[c];
        const double* Lc = L + c * (c + 1) / 2;
        double s = C[pc * p + pc];
        for (int t = 0; t < c; ++t) s -= Lc[t] * Lc[t];
        const double dcc = sqrt(s);
        for (int i = c; i < k; ++i) {
            double* Li = L + i * (i + 1) / 2;
            if (i == c) {
                Li[c] = dcc;
                continue;
            }
            double s2 = C[pa[i] * p + pc];
            for (int t = 0; t < c; ++t) s2 -= Li[t] * Lc[t];
            Li[c] = s2 / dcc;
        }
    }
}

constexpr int kThreadsPerBlock = 128;

template <int KMAX, bool SMEM_C>
__global__ void __launch_bounds__(kThreadsPerBlock)
gs_thread_kernel(const double* __restrict__ Cg, const int* __restrict__ orders, const int2* __restrict__ tasks,
                 long long T, int p, double n_samples, double alpha, double* __restrict__ task_scores,
                 int* __restrict__ flags) {
    extern __shared__ double smem[];
    const double* C = Cg;
    if constexpr (SMEM_C) {
        const int pp = p * p;
        for (int i = threadIdx.x; i < pp; i += blockDim.x) smem[i] = Cg[i];
        __syncthreads();
        C = smem;
    }
    const long long task = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (task >= T) return;
    constexpr int LSZ = Layout<KMAX>::LSZ;
    double L[LSZ];
    double y[KMAX];
    double beta[KMAX];
    double l[KMAX];
    int pa[KMAX];
    const int2 tk = tasks[task];
    const int* ord = orders + static_cast<long long>(tk.x) * p;
    const int j = tk.y;
    const int v = ord[j];
    const double pen = 0.5 * log(n_samples) * alpha;
    const double Cvv = C[v * p + v];
    int k = 0;
    double cur = -0.5 * n_samples * (1.0 + log(Cvv)) - pen;

    // ---- grow
    while (true) {
        if (k > 0) chol_serial(C, p, pa, k, L);
        const double sig0 = Cvv - fsolve(C, p, pa, k, L, v, y);
        double bs = cur;
        int bq = kNoCandidate;
        if (k < KMAX) {
            for (int q = 0; q < j; ++q) {
                const int w = ord[q];
                bool in = false;
                for (int t = 0; t < k; ++t) in = in || pa[t] == w;
                if (in) continue;
                const double ll = fsolve(C, p, pa, k, L, w, l);
                const double d2 = C[w * p + w] - ll;
                if (d2 <= 0.0) continue;
                double cvw = C[w * p + v];
                for (int t = 0; t < k; ++t) cvw -= l[t] * y[t];
                const double s2 = sig0 - cvw * cvw / d2;
                if (s2 <= 0.0) continue;
                const double s = -0.5 * n_samples * (1.0 + log(s2)) - pen * (k + 2);
                if (s > bs) {
                    bs = s;
                    bq = q;
                }
            }
        } else {
            flags[0] = 1;   // parent-set bound exceeded: the chunk must be re-run with a larger KMAX
        }
        if (bq == kNoCandidate) break;
        pa[k] = ord[bq];
        ++k;
        cur = bs;
    }
    atomicMax(flags + 1, k);

    // ---- shrink
    while (k > 0) {
        chol_serial(C, p, pa, k, L);
        const double sig0 = Cvv - fsolve(C, p, pa, k, L, v, y);
        for (int t = k - 1; t >= 0; --t) {   // beta = L^-T y
            double s = y[t];
            for (int u = t + 1; u < k; ++u) s -= L[u * (u + 1) / 2 + t] * beta[u];
            beta[t] = s / L[t * (t + 1) / 2 + t];
        }
        double bs = cur;
        int bi = kNoCandidate;
        for (int i = 0; i < k; ++i) {
            double g = 0.0;   // |L^-1 e_i|^2 = (C[Pa,Pa]^-1)_ii
            for (int t = i; t < k; ++t) {
                const double* Lt = L + t * (t + 1) / 2;
                double s = (t == i) ? 1.0 : 0.0;
                for (int u = i; u < t; ++u) s -= Lt[u] * l[u];
                l[t] = s / Lt[t];
                g += l[t] * l[t];
            }
            const double s2 = sig0 + beta[i] * beta[i] / g;
            const double s = -0.5 * n_samples * (1.0 + log(s2)) - pen * k;
            if (s > bs) {
                bs = s;
                bi = i;
            }
        }
        if (bi == kNoCandidate) break;
        pa[bi] = pa[k - 1];
        --k;
        cur = bs;
    }
    task_scores[task] = cur;
}

struct Slot {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_copy_start = nullptr, ev_kernel_start = nullptr, ev_kernel_end = nullptr, ev_done = nullptr;
    int* h_orders = nullptr;           // pinned, N*p
    int* d_orders = nullptr;
    int2* h_tasks = nullptr;           // pinned, T
    int2* d_tasks = nullptr;
    double* d_task_scores = nullptr;   // T
    double* h_task_scores = nullptr;   // pinned, T
    int* d_flags = nullptr;            // [0] overflow, [1] max k
    int* h_flags = nullptr;            // pinned
    std::size_t order_capacity = 0;    // ints of the N*p buffers
    std::size_t task_capacity = 0;     // entries of the task buffers
    int N = 0;
    long long T = 0;
    int kmax = 0;
    bool in_flight = false;
};

}  // namespace

struct BatchScorer::Impl {
    int p = 0;
    double n_samples = 0.0;
    double alpha = 0.0;
    int device = 0;
    SmemCov smem_mode = SmemCov::Auto;
    std::size_t smem_optin = 0;
    double* d_cov = nullptr;
    std::vector<Slot> slots;
    Stats stats;
    std::string device_name;
    bool attributes_set[kNumBounds][2] = {};
    KernelChoice kernel = KernelChoice::Auto;
    long long fill_tasks = 0;     // tasks that occupy every resident thread slot of the device
    bool fixed_kmax = false;      // ablation: always the largest parent-set bound (64)
    bool thread_attributes_set[kNumBounds][2] = {};

    template <int KMAX, bool SMEM_C>
    static void kernel_attribute(std::size_t bytes) {
        GS_CUDA_CHECK(cudaFuncSetAttribute(gs_warp_kernel<KMAX, SMEM_C>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(bytes)));
    }

    // Warps per block for a configuration, 0 if it does not fit.
    template <int KMAX>
    int warps_per_block(bool smem_cov) const {
        const std::size_t fixed = smem_cov ? static_cast<std::size_t>(p) * p * sizeof(double) : 0;
        if (fixed >= smem_optin) return 0;
        const std::size_t per_warp = per_warp_bytes<KMAX>(p);
        const int wpb = static_cast<int>((smem_optin - fixed) / per_warp);
        return std::min(wpb, kMaxWarpsPerBlock);
    }

    template <int KMAX>
    bool choose_smem_cov() const {
        if (smem_mode == SmemCov::Off) return false;
        const int with = warps_per_block<KMAX>(true);
        if (smem_mode == SmemCov::On) return with >= 1;
        // auto: stage the covariance only when it still leaves a reasonable number of warps per block, and when
        // it does not cost more than a quarter of the warps the configuration without it would have
        const int without = warps_per_block<KMAX>(false);
        return with >= 4 && with * 4 >= without * 3;
    }

    template <int KMAX, bool SMEM_C>
    void launch_impl(Slot& s, int bound_index) {
        const int wpb = warps_per_block<KMAX>(SMEM_C);
        if (wpb < 1) throw std::runtime_error("gsgpu: shared memory too small for this configuration");
        const std::size_t bytes = smem_bytes<KMAX>(wpb, p, SMEM_C);
        if (!attributes_set[bound_index][SMEM_C ? 1 : 0]) {
            kernel_attribute<KMAX, SMEM_C>(smem_optin);
            attributes_set[bound_index][SMEM_C ? 1 : 0] = true;
        }
        const long long blocks = (s.T + wpb - 1) / wpb;
        if (blocks > 0x7fffffffLL) throw std::runtime_error("gsgpu: chunk too large");
        GS_CUDA_CHECK(cudaMemsetAsync(s.d_flags, 0, 2 * sizeof(int), s.stream));
        GS_CUDA_CHECK(cudaEventRecord(s.ev_kernel_start, s.stream));
        gs_warp_kernel<KMAX, SMEM_C><<<static_cast<unsigned>(blocks), static_cast<unsigned>(wpb * kLanes), bytes,
                                       s.stream>>>(d_cov, s.d_orders, s.d_tasks, s.T, p, n_samples, alpha,
                                                   s.d_task_scores, s.d_flags);
        GS_CUDA_CHECK(cudaGetLastError());
        GS_CUDA_CHECK(cudaEventRecord(s.ev_kernel_end, s.stream));
        stats.launches += 1;
        stats.last_kmax = KMAX;
        stats.warps_per_block = wpb;
        stats.smem_cov = SMEM_C;
        s.kmax = KMAX;
    }

    template <int KMAX, bool SMEM_C>
    void launch_thread_impl(Slot& s, int bound_index) {
        const std::size_t bytes = SMEM_C ? static_cast<std::size_t>(p) * p * sizeof(double) : 0;
        if (!thread_attributes_set[bound_index][SMEM_C ? 1 : 0]) {
            GS_CUDA_CHECK(cudaFuncSetAttribute(gs_thread_kernel<KMAX, SMEM_C>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_optin)));
            thread_attributes_set[bound_index][SMEM_C ? 1 : 0] = true;
        }
        const long long blocks = (s.T + kThreadsPerBlock - 1) / kThreadsPerBlock;
        if (blocks > 0x7fffffffLL) throw std::runtime_error("gsgpu: chunk too large");
        GS_CUDA_CHECK(cudaMemsetAsync(s.d_flags, 0, 2 * sizeof(int), s.stream));
        GS_CUDA_CHECK(cudaEventRecord(s.ev_kernel_start, s.stream));
        gs_thread_kernel<KMAX, SMEM_C><<<static_cast<unsigned>(blocks), kThreadsPerBlock, bytes, s.stream>>>(
                d_cov, s.d_orders, s.d_tasks, s.T, p, n_samples, alpha, s.d_task_scores, s.d_flags);
        GS_CUDA_CHECK(cudaGetLastError());
        GS_CUDA_CHECK(cudaEventRecord(s.ev_kernel_end, s.stream));
        stats.launches += 1;
        stats.last_kmax = KMAX;
        stats.warps_per_block = kThreadsPerBlock / kLanes;
        stats.smem_cov = SMEM_C;
        s.kmax = KMAX;
    }

    template <int KMAX>
    bool choose_thread(const Slot& s) const {
        if (kernel == KernelChoice::Thread) return true;
        if (kernel == KernelChoice::Warp) return false;
        return s.T >= fill_tasks;
    }

    template <int KMAX>
    void launch_bound(Slot& s, int bound_index) {
        if (choose_thread<KMAX>(s)) {
            stats.thread_launches += 1;
            const bool fits = static_cast<std::size_t>(p) * p * sizeof(double) <= smem_optin;
            if (smem_mode != SmemCov::Off && fits) {
                launch_thread_impl<KMAX, true>(s, bound_index);
            } else {
                launch_thread_impl<KMAX, false>(s, bound_index);
            }
            return;
        }
        stats.warp_launches += 1;
        if (choose_smem_cov<KMAX>()) {
            launch_impl<KMAX, true>(s, bound_index);
        } else {
            launch_impl<KMAX, false>(s, bound_index);
        }
    }

    void launch(Slot& s, int kmax) {
        if (kmax <= 8) launch_bound<8>(s, 0);
        else if (kmax <= 16) launch_bound<16>(s, 1);
        else if (kmax <= 24) launch_bound<24>(s, 2);
        else if (kmax <= 32) launch_bound<32>(s, 3);
        else if (kmax <= 48) launch_bound<48>(s, 4);
        else launch_bound<64>(s, 5);
    }

    static int round_kmax(int hint) {
        for (int b : kBounds) {
            if (hint <= b) return b;
        }
        return kBounds[kNumBounds - 1];
    }

    static int next_kmax(int kmax) {
        for (int b : kBounds) {
            if (b > kmax) return b;
        }
        return kmax;
    }

    void ensure_capacity(Slot& s, std::size_t order_ints, std::size_t tasks) {
        if (s.order_capacity < order_ints) {
            if (s.h_orders) GS_CUDA_CHECK(cudaFreeHost(s.h_orders));
            if (s.d_orders) GS_CUDA_CHECK(cudaFree(s.d_orders));
            const std::size_t cap = std::max<std::size_t>(order_ints, 1024);
            GS_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_orders), cap * sizeof(int)));
            GS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&s.d_orders), cap * sizeof(int)));
            s.order_capacity = cap;
        }
        if (s.task_capacity < tasks) {
            if (s.h_tasks) GS_CUDA_CHECK(cudaFreeHost(s.h_tasks));
            if (s.d_tasks) GS_CUDA_CHECK(cudaFree(s.d_tasks));
            if (s.d_task_scores) GS_CUDA_CHECK(cudaFree(s.d_task_scores));
            if (s.h_task_scores) GS_CUDA_CHECK(cudaFreeHost(s.h_task_scores));
            const std::size_t cap = std::max<std::size_t>(tasks, 1024);
            GS_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_tasks), cap * sizeof(int2)));
            GS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&s.d_tasks), cap * sizeof(int2)));
            GS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&s.d_task_scores), cap * sizeof(double)));
            GS_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_task_scores), cap * sizeof(double)));
            s.task_capacity = cap;
        }
    }

    // Queue copy-in, kernel and copy-out on the slot's stream (orders and tasks already in the pinned buffers).
    void enqueue(Slot& s, int kmax) {
        const std::size_t order_ints = static_cast<std::size_t>(s.N) * p;
        GS_CUDA_CHECK(cudaEventRecord(s.ev_copy_start, s.stream));
        GS_CUDA_CHECK(cudaMemcpyAsync(s.d_orders, s.h_orders, order_ints * sizeof(int), cudaMemcpyHostToDevice,
                                      s.stream));
        GS_CUDA_CHECK(cudaMemcpyAsync(s.d_tasks, s.h_tasks, static_cast<std::size_t>(s.T) * sizeof(int2),
                                      cudaMemcpyHostToDevice, s.stream));
        launch(s, kmax);
        GS_CUDA_CHECK(cudaMemcpyAsync(s.h_task_scores, s.d_task_scores, static_cast<std::size_t>(s.T) * sizeof(double),
                                      cudaMemcpyDeviceToHost, s.stream));
        GS_CUDA_CHECK(cudaMemcpyAsync(s.h_flags, s.d_flags, 2 * sizeof(int), cudaMemcpyDeviceToHost, s.stream));
        GS_CUDA_CHECK(cudaEventRecord(s.ev_done, s.stream));
        s.in_flight = true;
    }

    // Wait for the slot and account its timings; returns the overflow flag.
    bool wait(Slot& s) {
        GS_CUDA_CHECK(cudaEventSynchronize(s.ev_done));
        float ms = 0.0f;
        GS_CUDA_CHECK(cudaEventElapsedTime(&ms, s.ev_kernel_start, s.ev_kernel_end));
        stats.kernel_seconds += ms / 1000.0;
        GS_CUDA_CHECK(cudaEventElapsedTime(&ms, s.ev_copy_start, s.ev_done));
        stats.slot_seconds += ms / 1000.0;
        s.in_flight = false;
        stats.max_parents_seen = std::max(stats.max_parents_seen, s.h_flags[1]);
        return s.h_flags[0] != 0;
    }
};

BatchScorer::BatchScorer(const double* cov, int p, double n_samples, double alpha, int n_slots, SmemCov smem,
                         int device, KernelChoice kernel, bool fixed_kmax)
    : impl_(std::make_unique<Impl>()) {
    if (p < 1 || p > 1024) throw std::runtime_error("gsgpu: p must be in 1..1024");
    if (n_slots < 1) n_slots = 1;
    impl_->p = p;
    impl_->n_samples = n_samples;
    impl_->alpha = alpha;
    impl_->device = device;
    impl_->smem_mode = smem;
    impl_->kernel = kernel;
    impl_->fixed_kmax = fixed_kmax;
    GS_CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    GS_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    impl_->device_name = prop.name;
    int optin = 0;
    GS_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    impl_->smem_optin = static_cast<std::size_t>(optin);
    impl_->fill_tasks = static_cast<long long>(prop.multiProcessorCount) * prop.maxThreadsPerMultiProcessor;
    if (impl_->warps_per_block<8>(false) < 1) throw std::runtime_error("gsgpu: p too large for shared memory");
    GS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl_->d_cov), static_cast<std::size_t>(p) * p * sizeof(double)));
    GS_CUDA_CHECK(cudaMemcpy(impl_->d_cov, cov, static_cast<std::size_t>(p) * p * sizeof(double), cudaMemcpyHostToDevice));
    impl_->slots.resize(static_cast<std::size_t>(n_slots));
    for (Slot& s : impl_->slots) {
        GS_CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
        GS_CUDA_CHECK(cudaEventCreate(&s.ev_copy_start));
        GS_CUDA_CHECK(cudaEventCreate(&s.ev_kernel_start));
        GS_CUDA_CHECK(cudaEventCreate(&s.ev_kernel_end));
        GS_CUDA_CHECK(cudaEventCreate(&s.ev_done));
        GS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&s.d_flags), 2 * sizeof(int)));
        GS_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_flags), 2 * sizeof(int)));
        impl_->ensure_capacity(s, static_cast<std::size_t>(4096) * p, static_cast<std::size_t>(4096) * p);
    }
}

BatchScorer::~BatchScorer() {
    if (!impl_) return;
    for (Slot& s : impl_->slots) {
        if (s.in_flight) cudaEventSynchronize(s.ev_done);
        if (s.h_orders) cudaFreeHost(s.h_orders);
        if (s.d_orders) cudaFree(s.d_orders);
        if (s.h_tasks) cudaFreeHost(s.h_tasks);
        if (s.d_tasks) cudaFree(s.d_tasks);
        if (s.d_task_scores) cudaFree(s.d_task_scores);
        if (s.h_task_scores) cudaFreeHost(s.h_task_scores);
        if (s.d_flags) cudaFree(s.d_flags);
        if (s.h_flags) cudaFreeHost(s.h_flags);
        if (s.ev_copy_start) cudaEventDestroy(s.ev_copy_start);
        if (s.ev_kernel_start) cudaEventDestroy(s.ev_kernel_start);
        if (s.ev_kernel_end) cudaEventDestroy(s.ev_kernel_end);
        if (s.ev_done) cudaEventDestroy(s.ev_done);
        if (s.stream) cudaStreamDestroy(s.stream);
    }
    if (impl_->d_cov) cudaFree(impl_->d_cov);
}

int BatchScorer::p() const { return impl_->p; }

void BatchScorer::reserve(int max_orders) {
    if (max_orders < 1) return;
    const std::size_t count = static_cast<std::size_t>(max_orders) * impl_->p;
    for (Slot& s : impl_->slots) {
        if (s.in_flight) GS_CUDA_CHECK(cudaEventSynchronize(s.ev_done));
        impl_->ensure_capacity(s, count, count);
    }
}
int BatchScorer::n_slots() const { return static_cast<int>(impl_->slots.size()); }
const Stats& BatchScorer::stats() const { return impl_->stats; }
std::string BatchScorer::device_name() const { return impl_->device_name; }

void BatchScorer::submit(int slot, const int* orders, int N, const Task* tasks, long long T, int kmax_hint) {
    if (slot < 0 || slot >= n_slots()) throw std::runtime_error("gsgpu: bad slot");
    Slot& s = impl_->slots[static_cast<std::size_t>(slot)];
    if (s.in_flight) throw std::runtime_error("gsgpu: slot submitted twice without collect");
    s.N = N;
    s.T = T;
    if (N < 1 || T < 1) {
        s.T = 0;
        return;
    }
    const std::size_t order_ints = static_cast<std::size_t>(N) * impl_->p;
    const auto t0 = std::chrono::steady_clock::now();
    impl_->ensure_capacity(s, order_ints, static_cast<std::size_t>(T));
    const auto t1 = std::chrono::steady_clock::now();
    std::memcpy(s.h_orders, orders, order_ints * sizeof(int));
    static_assert(sizeof(Task) == sizeof(int2), "Task must match int2");
    std::memcpy(s.h_tasks, tasks, static_cast<std::size_t>(T) * sizeof(int2));
    const auto t2 = std::chrono::steady_clock::now();
    impl_->stats.chunks += 1;
    impl_->stats.orders += N;
    impl_->stats.tasks += T;
    impl_->enqueue(s, impl_->fixed_kmax ? kBounds[kNumBounds - 1] : Impl::round_kmax(kmax_hint));
    const auto t3 = std::chrono::steady_clock::now();
    impl_->stats.host_capacity_seconds += std::chrono::duration<double>(t1 - t0).count();
    impl_->stats.host_memcpy_seconds += std::chrono::duration<double>(t2 - t1).count();
    impl_->stats.host_enqueue_seconds += std::chrono::duration<double>(t3 - t2).count();
}

bool BatchScorer::collect(int slot, double* task_scores) {
    if (slot < 0 || slot >= n_slots()) throw std::runtime_error("gsgpu: bad slot");
    Slot& s = impl_->slots[static_cast<std::size_t>(slot)];
    if (s.T == 0) return true;
    if (!s.in_flight) throw std::runtime_error("gsgpu: collect on a slot that was not submitted");
    bool overflow = impl_->wait(s);
    while (overflow && s.kmax < kBounds[kNumBounds - 1]) {
        impl_->stats.overflow_reruns += 1;
        impl_->enqueue(s, Impl::next_kmax(s.kmax));   // orders and tasks are still in the slot's buffers
        overflow = impl_->wait(s);
    }
    if (overflow) {
        impl_->stats.overflow_unresolved += 1;
        return false;
    }
    std::memcpy(task_scores, s.h_task_scores, static_cast<std::size_t>(s.T) * sizeof(double));
    return true;
}

bool BatchScorer::score(const int* orders, int N, double* scores, int kmax_hint) {
    const int p = impl_->p;
    std::vector<Task> tasks;
    tasks.reserve(static_cast<std::size_t>(N) * p);
    for (int j = p - 1; j >= 0; --j) {   // heaviest first
        for (int o = 0; o < N; ++o) tasks.push_back(Task{o, j});
    }
    std::vector<double> task_scores(tasks.size());
    submit(0, orders, N, tasks.data(), static_cast<long long>(tasks.size()), kmax_hint);
    if (!collect(0, task_scores.data())) return false;
    for (int o = 0; o < N; ++o) scores[o] = 0.0;
    for (int j = 0; j < p; ++j) {   // position order = the CPU summation order
        const std::size_t row = static_cast<std::size_t>(p - 1 - j) * N;
        for (int o = 0; o < N; ++o) scores[o] += task_scores[row + o];
    }
    return true;
}

bool available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return count > 0;
}

}  // namespace gsgpu
