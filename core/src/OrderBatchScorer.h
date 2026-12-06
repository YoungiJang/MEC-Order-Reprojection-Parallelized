#pragma once

#include "BICScorer.h"
#include "Scorer.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Scores chunks of candidate orderings for AMO-jump (and for --score_orders_file).
//
// A chunk is a vector of 0-based orderings. submit(slot, orders) starts scoring it; collect(slot) returns the scores
// of that chunk: for every ordering the score of its grow-shrink projection (project_order). A scorer with
// n_slots() > 1 keeps that many chunks in flight at once (CUDA streams), so the enumeration of the next chunk
// overlaps the scoring of the previous one; a slot must be collected before it is submitted again. Synchronous
// scorers have one slot.
class OrderBatchScorer {
public:
    virtual ~OrderBatchScorer() = default;
    virtual int n_slots() const { return 1; }
    virtual int default_chunk_size() const { return 1; }
    virtual void submit(int slot, const std::vector<std::vector<int>>& orders) = 0;
    virtual const std::vector<double>& collect(int slot) = 0;
    virtual std::string name() const = 0;
    // The largest chunk that will be submitted (lets a scorer allocate its buffers once).
    virtual void reserve_chunk(int) {}
    // Expected largest parent set of the orderings to come (lets the GPU pick its kernel instantiation).
    virtual void hint_max_parents(int) {}
    virtual void append_statistics(std::unordered_map<std::string, double>&) const {}
};

// One thread: every ordering of a chunk is projected with project_order (fresh grow-shrink trees per ordering, the
// research implementation's per-candidate scoring).
class CpuBatchScorer final : public OrderBatchScorer {
public:
    explicit CpuBatchScorer(Scorer& scorer);
    void submit(int slot, const std::vector<std::vector<int>>& orders) override;
    const std::vector<double>& collect(int slot) override;
    std::string name() const override { return "cpu"; }
    void append_statistics(std::unordered_map<std::string, double>& stats) const override;

private:
    Scorer& scorer_;
    std::vector<FlatSet> parents_;
    std::vector<double> scores_;
    long long orders_ = 0;
};

#ifdef MEC_OPENMP
// OpenMP over the orderings of a chunk, each projected with project_order; every thread owns a clone of the scorer
// (sharing the covariance).
class OmpBatchScorer final : public OrderBatchScorer {
public:
    OmpBatchScorer(const Scorer& scorer, int threads);
    int default_chunk_size() const override { return 16 * threads_; }
    void submit(int slot, const std::vector<std::vector<int>>& orders) override;
    const std::vector<double>& collect(int slot) override;
    std::string name() const override { return "omp"; }
    void append_statistics(std::unordered_map<std::string, double>& stats) const override;

private:
    struct Worker {
        std::unique_ptr<Scorer> scorer;
        std::vector<FlatSet> parents;
    };
    int threads_ = 1;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::vector<double> scores_;
    long long orders_ = 0;
    long long chunks_ = 0;
};
#endif

#ifdef MEC_GPU
namespace gsgpu { class BatchScorer; }

// CUDA batch scorer (gpu/gs_batch.cu): every ordering of a chunk is projected in full on the GPU, one task per
// (ordering, variable), by the thread or the warp kernel chosen per chunk. Chunks are copied to pinned memory and scored on a stream per slot. A chunk whose parent
// sets exceed the largest kernel bound (64) is scored on the CPU instead (counted as a fallback).
class GpuBatchScorer final : public OrderBatchScorer {
public:
    // ablation: comma-separated switches of the optimizations, for the experiments only (empty = all on):
    //   warp_kernel    always the warp kernel (one warp per task) instead of the per-chunk choice
    //   thread_kernel  always the thread kernel (one thread per task) instead of the per-chunk choice
    //   natural_order  tasks listed ordering by ordering (positions ascending) instead of heaviest position first
    //   fixed_kmax     every chunk launched with the largest parent-set bound (64) instead of the adaptive one
    //   sync           wait for every chunk right after submitting it (no overlap of enumeration, copies and kernel)
    GpuBatchScorer(Scorer& cpu_scorer, const BICScorer& bic, int slots, const std::string& smem_cov,
                   const std::string& ablation = "");
    ~GpuBatchScorer() override;
    int n_slots() const override;
    int default_chunk_size() const override { return 8192; }
    void submit(int slot, const std::vector<std::vector<int>>& orders) override;
    const std::vector<double>& collect(int slot) override;
    std::string name() const override { return "gpu"; }
    void reserve_chunk(int max_orders) override;
    void hint_max_parents(int k) override;
    void append_statistics(std::unordered_map<std::string, double>& stats) const override;

private:
    struct SlotState {
        std::vector<int> flat;         // N*p copy of the chunk (also the CPU fallback input)
        std::vector<int> tasks;        // 2*T ints: (ordering, position), heaviest position first
        std::vector<double> task_scores;
        std::vector<double> scores;
        int n = 0;
        long long t = 0;
        bool done = false;             // sync ablation: already collected in submit
        bool ok = true;
    };
    bool natural_order_ = false;
    bool sync_ = false;
    int p_;
    CpuBatchScorer fallback_;
    std::unique_ptr<gsgpu::BatchScorer> gpu_;
    std::vector<SlotState> slots_;
    int kmax_hint_ = 8;
    long long fallbacks_ = 0;
    double submit_seconds_ = 0.0;   // host-side time in submit (flattening, task list, copy to pinned memory)
    double wait_seconds_ = 0.0;     // host-side time waiting in collect
};
#endif

// kind: cpu, omp or gpu. Throws when the kind is not built in.
std::unique_ptr<OrderBatchScorer> make_batch_scorer(const std::string& kind,
                                                    BICScorer& scorer,
                                                    int omp_threads,
                                                    int gpu_slots,
                                                    const std::string& gpu_smem_cov,
                                                    const std::string& gpu_ablation = "");
