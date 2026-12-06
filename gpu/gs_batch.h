#pragma once

// CUDA batch scorer for orderings: the grow-shrink projection with the BIC, one task per (ordering, position).
//
// This header is plain C++ (no CUDA types) so that the C++ core can include it; the implementation lives in
// gs_batch.cu and is compiled only when the core is built with -DMEC_GPU=ON.
//
// A task is one variable of one ordering: the variable at position j of ordering o is projected onto its
// predecessors (positions < j) by the grow-shrink search and its local BIC score is returned. The caller chooses the
// tasks: all p positions of every ordering for a full projection, or only the positions of a segment that differs
// from a base ordering whose other local scores are already known (the predecessor SET of a position outside such a
// segment is unchanged, hence so is its parent set and score). Tasks should be listed heaviest first (largest j).
//
// Kernels (gs_batch.cu). The thread kernel gives each task one thread that runs the whole grow-shrink search of its
// variable serially, with its Cholesky factor of C[Pa,Pa] in local memory; the parallelism is across the N*p tasks of
// a chunk. The warp kernel gives each task a warp whose 32 lanes evaluate the candidate parents of a grow step (or
// the candidate removals of a shrink step) in parallel, with a shuffle reduction and the Cholesky factor in shared
// memory. Neither wins everywhere: the thread kernel is about 3x faster on chunks large enough to fill the device
// (most lanes of a warp idle at p = 50), the warp kernel up to 50x faster on small chunks (too few threads to fill
// the device, each with a long serial search). By default (KernelChoice::Auto) every chunk takes the thread kernel
// when its tasks fill the device (SMs x resident threads per SM), the warp kernel otherwise;
// --gpu_ablation thread_kernel / warp_kernel force one of them. Both give the same scores. Optionally the covariance
// matrix is staged in shared memory. Instantiations for parent-set bounds 8/16/24/32/48/64 are selected from a hint
// and a chunk is re-run with the next bound on overflow.

#include <cstddef>
#include <memory>
#include <string>

namespace gsgpu {

enum class SmemCov { Auto, On, Off };
enum class KernelChoice { Auto, Thread, Warp };

struct Task {
    int order;      // index of the ordering within the chunk
    int position;   // position j in that ordering
};

struct Stats {
    long long chunks = 0;               // chunks submitted
    long long orders = 0;               // orderings in the submitted chunks
    long long tasks = 0;                // tasks scored (reruns not counted)
    long long launches = 0;             // kernel launches (reruns included)
    long long overflow_reruns = 0;      // chunks re-run with a larger parent-set bound
    long long overflow_unresolved = 0;  // chunks that overflowed the largest bound (caller must fall back)
    double kernel_seconds = 0.0;        // kernel time, CUDA events (streams may overlap)
    double slot_seconds = 0.0;          // copy-in .. copy-out per chunk, CUDA events
    double host_capacity_seconds = 0.0; // submit(): buffer (re)allocation
    double host_memcpy_seconds = 0.0;   // submit(): copies into pinned memory
    double host_enqueue_seconds = 0.0;  // submit(): queuing the copies and the kernel launch
    int max_parents_seen = 0;           // largest parent set after grow, over all chunks
    int last_kmax = 0;                  // bound of the last launch
    long long thread_launches = 0;      // launches of the thread kernel (reruns included)
    long long warp_launches = 0;        // launches of the warp kernel (reruns included)
    int warps_per_block = 0;            // of the last launch
    bool smem_cov = false;              // covariance staged in shared memory (last launch)
};

class BatchScorer {
public:
    // cov: p x p covariance used by the BIC (symmetric, so row- or column-major storage both work); n_samples and
    // alpha as in the BIC: local(v | Pa) = -n/2 (1 + log var(v|Pa)) - alpha/2 log(n) (|Pa| + 1).
    // n_slots: chunks that may be in flight at once, each on its own stream (double buffering: 2).
    // kernel: Auto chooses the thread or the warp kernel per chunk (see above); Thread / Warp force one of them (the
    // experiments, --gpu_ablation thread_kernel / warp_kernel). fixed_kmax (ablation): the largest parent-set bound
    // for every chunk instead of the one from the hint.
    BatchScorer(const double* cov, int p, double n_samples, double alpha, int n_slots = 2,
                SmemCov smem = SmemCov::Auto, int device = 0, KernelChoice kernel = KernelChoice::Auto,
                bool fixed_kmax = false);
    ~BatchScorer();
    BatchScorer(const BatchScorer&) = delete;
    BatchScorer& operator=(const BatchScorer&) = delete;

    int p() const;
    int n_slots() const;

    // Pre-size every slot for chunks of up to max_orders orderings (tasks up to max_orders * p): pinned-memory
    // allocation synchronizes the device and can take up to a second on a loaded host, so it must not happen in
    // the steady state. Called once the chunk size is known; submit() still grows the buffers if ever needed.
    void reserve(int max_orders);

    // Streaming interface. submit() copies the N x p block of 0-based orderings and the T tasks into the slot's
    // pinned buffers and queues the host-to-device copies, the kernel and the device-to-host copy on the slot's
    // stream; it returns at once. collect() waits for the slot and writes the T local scores in task order. A slot
    // must be collected before it is submitted again. kmax_hint is the expected largest parent set; the kernel
    // bound is the smallest of 8/16/24/32/48/64 that is >= the hint, and a chunk that overflows its bound is re-run
    // with the next bound automatically.
    void submit(int slot, const int* orders, int N, const Task* tasks, long long T, int kmax_hint);
    // false: the chunk overflowed even the largest bound; the scores are invalid and the caller must fall back.
    bool collect(int slot, double* task_scores);

    // Convenience: full projection of N orderings on slot 0, scores[o] = sum over positions (position order).
    bool score(const int* orders, int N, double* scores, int kmax_hint);

    const Stats& stats() const;
    std::string device_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// True when a CUDA device is present and usable.
bool available();

}  // namespace gsgpu
