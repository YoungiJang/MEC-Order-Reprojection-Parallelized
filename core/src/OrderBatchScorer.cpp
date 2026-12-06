#include "OrderBatchScorer.h"

#include "GrowShrinkTree.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#ifdef MEC_OPENMP
#include <omp.h>
#endif
#ifdef MEC_GPU
#include "gs_batch.h"
#endif

// ---------------------------------------------------------------- CPU

CpuBatchScorer::CpuBatchScorer(Scorer& scorer) : scorer_(scorer) {}

void CpuBatchScorer::submit(int, const std::vector<std::vector<int>>& orders) {
    scores_.resize(orders.size());
    for (std::size_t i = 0; i < orders.size(); ++i) {
        scores_[i] = project_order(orders[i], scorer_, parents_);
    }
    orders_ += static_cast<long long>(orders.size());
}

const std::vector<double>& CpuBatchScorer::collect(int) { return scores_; }

void CpuBatchScorer::append_statistics(std::unordered_map<std::string, double>& stats) const {
    stats["batch_orders"] = static_cast<double>(orders_);
}

// ---------------------------------------------------------------- OpenMP

#ifdef MEC_OPENMP
OmpBatchScorer::OmpBatchScorer(const Scorer& scorer, int threads) {
    threads_ = threads > 0 ? threads : omp_get_max_threads();
    workers_.reserve(static_cast<std::size_t>(threads_));
    for (int t = 0; t < threads_; ++t) {
        auto w = std::make_unique<Worker>();
        w->scorer = scorer.clone();
        workers_.push_back(std::move(w));
    }
}

void OmpBatchScorer::submit(int, const std::vector<std::vector<int>>& orders) {
    scores_.resize(orders.size());
    const long n = static_cast<long>(orders.size());
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads_)
    for (long i = 0; i < n; ++i) {
        Worker& w = *workers_[static_cast<std::size_t>(omp_get_thread_num())];
        scores_[static_cast<std::size_t>(i)] = project_order(orders[static_cast<std::size_t>(i)], *w.scorer, w.parents);
    }
    orders_ += n;
    chunks_ += 1;
}

const std::vector<double>& OmpBatchScorer::collect(int) { return scores_; }

void OmpBatchScorer::append_statistics(std::unordered_map<std::string, double>& stats) const {
    stats["batch_orders"] = static_cast<double>(orders_);
    stats["batch_chunks"] = static_cast<double>(chunks_);
    stats["omp_threads"] = static_cast<double>(threads_);
    for (const auto& w : workers_) {
        w->scorer->append_statistics(stats);   // bic_calls summed over the threads
    }
}
#endif

// ---------------------------------------------------------------- GPU

#ifdef MEC_GPU
GpuBatchScorer::GpuBatchScorer(Scorer& cpu_scorer, const BICScorer& bic, int slots, const std::string& smem_cov,
                               const std::string& ablation)
    : p_(bic.variables()), fallback_(cpu_scorer) {
    gsgpu::KernelChoice kernel = gsgpu::KernelChoice::Auto;
    bool fixed_kmax = false;
    std::size_t start = 0;
    while (start < ablation.size()) {
        std::size_t end = ablation.find(',', start);
        if (end == std::string::npos) end = ablation.size();
        const std::string item = ablation.substr(start, end - start);
        if (item == "warp_kernel") {
            kernel = gsgpu::KernelChoice::Warp;
        } else if (item == "thread_kernel") {
            kernel = gsgpu::KernelChoice::Thread;
        } else if (item == "natural_order") {
            natural_order_ = true;
        } else if (item == "fixed_kmax") {
            fixed_kmax = true;
        } else if (item == "sync") {
            sync_ = true;
        } else if (!item.empty()) {
            throw std::runtime_error("gpu_ablation: unknown item '" + item +
                                     "' (warp_kernel, thread_kernel, natural_order, fixed_kmax, sync)");
        }
        start = end + 1;
    }
    gsgpu::SmemCov mode = gsgpu::SmemCov::Auto;
    if (smem_cov == "on") {
        mode = gsgpu::SmemCov::On;
    } else if (smem_cov == "off") {
        mode = gsgpu::SmemCov::Off;
    } else if (smem_cov != "auto") {
        throw std::runtime_error("gpu_smem_cov must be auto, on or off");
    }
    if (!gsgpu::available()) {
        throw std::runtime_error("--batch_scorer gpu: no CUDA device available");
    }
    // Eigen's MatrixXd is column-major; the covariance is symmetric, so its storage reads as row-major too.
    gpu_ = std::make_unique<gsgpu::BatchScorer>(bic.covariance().data(), p_, static_cast<double>(bic.samples()),
                                                bic.penalty_multiplier(), sync_ ? 1 : std::max(1, slots), mode,
                                                0, kernel, fixed_kmax);
    slots_.resize(static_cast<std::size_t>(gpu_->n_slots()));
}

GpuBatchScorer::~GpuBatchScorer() = default;

int GpuBatchScorer::n_slots() const { return gpu_->n_slots(); }

void GpuBatchScorer::hint_max_parents(int k) { kmax_hint_ = std::max(kmax_hint_, k); }

void GpuBatchScorer::reserve_chunk(int max_orders) { gpu_->reserve(max_orders); }

void GpuBatchScorer::submit(int slot, const std::vector<std::vector<int>>& orders) {
    const auto started = std::chrono::high_resolution_clock::now();
    SlotState& s = slots_.at(static_cast<std::size_t>(slot));
    s.n = static_cast<int>(orders.size());
    s.flat.resize(static_cast<std::size_t>(s.n) * p_);
    for (int i = 0; i < s.n; ++i) {
        const std::vector<int>& o = orders[static_cast<std::size_t>(i)];
        if (static_cast<int>(o.size()) != p_) {
            throw std::runtime_error("GpuBatchScorer: ordering of the wrong length");
        }
        std::copy(o.begin(), o.end(), s.flat.begin() + static_cast<long>(i) * p_);
    }
    // one task per (ordering, position), heaviest position first (ablation natural_order: ordering by ordering)
    s.tasks.resize(static_cast<std::size_t>(s.n) * p_ * 2);
    std::size_t k = 0;
    if (natural_order_) {
        for (int o = 0; o < s.n; ++o) {
            for (int j = 0; j < p_; ++j) {
                s.tasks[k++] = o;
                s.tasks[k++] = j;
            }
        }
    } else {
        for (int j = p_ - 1; j >= 0; --j) {
            for (int o = 0; o < s.n; ++o) {
                s.tasks[k++] = o;
                s.tasks[k++] = j;
            }
        }
    }
    s.t = static_cast<long long>(s.n) * p_;
    s.task_scores.resize(static_cast<std::size_t>(s.t));
    gpu_->submit(slot, s.flat.data(), s.n, reinterpret_cast<const gsgpu::Task*>(s.tasks.data()), s.t, kmax_hint_);
    submit_seconds_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    s.done = false;
    if (sync_) {   // ablation: block until the chunk is scored
        const auto waited = std::chrono::high_resolution_clock::now();
        s.ok = gpu_->collect(slot, s.task_scores.data());
        s.done = true;
        wait_seconds_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - waited).count();
    }
}

const std::vector<double>& GpuBatchScorer::collect(int slot) {
    const auto started = std::chrono::high_resolution_clock::now();
    SlotState& s = slots_.at(static_cast<std::size_t>(slot));
    s.scores.assign(static_cast<std::size_t>(s.n), 0.0);
    const bool ok = s.done ? s.ok : gpu_->collect(slot, s.task_scores.data());
    wait_seconds_ += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    if (!ok) {
        // parent sets beyond the largest kernel bound: score this chunk on the CPU
        std::vector<std::vector<int>> orders(static_cast<std::size_t>(s.n), std::vector<int>(static_cast<std::size_t>(p_)));
        for (int i = 0; i < s.n; ++i) {
            std::copy(s.flat.begin() + static_cast<long>(i) * p_, s.flat.begin() + static_cast<long>(i + 1) * p_,
                      orders[static_cast<std::size_t>(i)].begin());
        }
        fallback_.submit(0, orders);
        s.scores = fallback_.collect(0);
        fallbacks_ += 1;
    } else {
        // sum in position order: the CPU summation order
        for (int j = 0; j < p_; ++j) {
            for (int o = 0; o < s.n; ++o) {
                const std::size_t idx = natural_order_
                        ? static_cast<std::size_t>(o) * p_ + static_cast<std::size_t>(j)
                        : static_cast<std::size_t>(p_ - 1 - j) * static_cast<std::size_t>(s.n) + static_cast<std::size_t>(o);
                s.scores[static_cast<std::size_t>(o)] += s.task_scores[idx];
            }
        }
    }
    const int seen = gpu_->stats().max_parents_seen;
    if (seen + 1 > kmax_hint_) {
        kmax_hint_ = seen + 1;   // next chunks start from a bound that held so far
    }
    return s.scores;
}

void GpuBatchScorer::append_statistics(std::unordered_map<std::string, double>& stats) const {
    const gsgpu::Stats& g = gpu_->stats();
    stats["gpu_chunks"] = static_cast<double>(g.chunks);
    stats["gpu_orders"] = static_cast<double>(g.orders);
    stats["gpu_tasks"] = static_cast<double>(g.tasks);
    stats["gpu_launches"] = static_cast<double>(g.launches);
    stats["gpu_overflow_reruns"] = static_cast<double>(g.overflow_reruns);
    stats["gpu_cpu_fallbacks"] = static_cast<double>(fallbacks_);
    stats["gpu_kernel_seconds"] = g.kernel_seconds;
    stats["gpu_slot_seconds"] = g.slot_seconds;
    stats["gpu_submit_seconds"] = submit_seconds_;
    stats["gpu_submit_capacity_seconds"] = g.host_capacity_seconds;
    stats["gpu_submit_memcpy_seconds"] = g.host_memcpy_seconds;
    stats["gpu_submit_enqueue_seconds"] = g.host_enqueue_seconds;
    stats["gpu_wait_seconds"] = wait_seconds_;
    stats["gpu_max_parents_seen"] = static_cast<double>(g.max_parents_seen);
    stats["gpu_last_kmax"] = static_cast<double>(g.last_kmax);
    stats["gpu_thread_launches"] = static_cast<double>(g.thread_launches);
    stats["gpu_warp_launches"] = static_cast<double>(g.warp_launches);
    stats["gpu_warps_per_block"] = static_cast<double>(g.warps_per_block);
    stats["gpu_smem_cov"] = g.smem_cov ? 1.0 : 0.0;
    stats["gpu_slots"] = static_cast<double>(gpu_->n_slots());
    stats["gpu_ablation_natural_order"] = natural_order_ ? 1.0 : 0.0;
    stats["gpu_ablation_sync"] = sync_ ? 1.0 : 0.0;
    stats["batch_orders"] = static_cast<double>(g.orders);
}
#endif

// ---------------------------------------------------------------- factory

std::unique_ptr<OrderBatchScorer> make_batch_scorer(const std::string& kind,
                                                    BICScorer& scorer,
                                                    int omp_threads,
                                                    int gpu_slots,
                                                    const std::string& gpu_smem_cov,
                                                    const std::string& gpu_ablation) {
    if (kind == "cpu") {
        return std::make_unique<CpuBatchScorer>(scorer);
    }
    if (kind == "omp") {
#ifdef MEC_OPENMP
        return std::make_unique<OmpBatchScorer>(scorer, omp_threads);
#else
        (void)omp_threads;
        throw std::runtime_error("--batch_scorer omp: this binary was built without OpenMP (MEC_OPENMP)");
#endif
    }
    if (kind == "gpu") {
#ifdef MEC_GPU
        return std::make_unique<GpuBatchScorer>(scorer, scorer, gpu_slots, gpu_smem_cov, gpu_ablation);
#else
        (void)gpu_slots;
        (void)gpu_smem_cov;
        (void)gpu_ablation;
        throw std::runtime_error("--batch_scorer gpu: this binary was built without CUDA (-DMEC_GPU=ON)");
#endif
    }
    throw std::runtime_error("batch_scorer must be cpu, omp or gpu");
}
