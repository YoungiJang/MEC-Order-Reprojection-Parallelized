#pragma once

#include "ScorerInterface.h"
#define EIGEN_USE_BLAS
#include <Eigen/Dense>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <shared_mutex>
#include <memory>

using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::VectorXi;

// Specialize std::hash for std::set<int>
template<>
struct std::hash<FlatSet> {
    size_t operator()(const FlatSet &s) const noexcept {
        size_t hash_value = 0;
        for (const int &elem: s) {
            hash_value ^= hash<int>{}(elem) + 0x9e3779b9 + (hash_value << 6) +
                          (hash_value >> 2);
        }
        return hash_value;
    }
};// namespace std

class BICScorer final : public ScorerInterface {
private:
    long n_variables;
    long n_samples;

    const MatrixXd &data;
    double alpha;
    std::shared_ptr<const MatrixXd> covariance_matrix;

    // shared structure for the cache to allow shallow cloning
    struct SharedState {
        std::vector<std::unordered_map<FlatSet, double, std::hash<FlatSet>>> cache;
        std::unique_ptr<std::shared_mutex[]> mutexes;
        SharedState(int n_vars) : cache(n_vars), mutexes(std::make_unique<std::shared_mutex[]>(n_vars)) {}
    };
    std::shared_ptr<SharedState> shared_cache;
    std::vector<std::unordered_map<FlatSet, double, std::hash<FlatSet>>> local_cache;
    bool local_cache_enabled = true;
    bool shared_cache_read_through = true;
    bool shared_cache_write_back = true;
    bool defer_statistics = false;
    bool collect_parent_count_statistics = false;
    std::size_t local_cache_reserve_entries = 0;
    double local_score_calls_total = 0.0;
    double local_score_calls_local_hit = 0.0;
    double local_score_calls_shared_probe = 0.0;
    double local_score_calls_shared_hit = 0.0;
    double local_score_calls_nocache = 0.0;
    double local_score_calls_shared_write = 0.0;
    double local_score_parent_count_sum = 0.0;
    double local_score_parent_count_max = 0.0;
    double local_score_parent_count_0 = 0.0;
    double local_score_parent_count_1 = 0.0;
    double local_score_parent_count_2 = 0.0;
    double local_score_parent_count_3 = 0.0;
    double local_score_parent_count_4 = 0.0;
    double local_score_parent_count_5_8 = 0.0;
    double local_score_parent_count_9_16 = 0.0;
    double local_score_parent_count_17_plus = 0.0;

    void increment_statistic(const std::string& key, double& counter);
    void record_parent_count(std::size_t parent_count);
    void flush_cache_statistics();

public:
    BICScorer(const MatrixXd &data, double alpha);
    BICScorer(const BICScorer &other, bool shallow_cache);
    void set_local_cache_enabled(bool enabled);
    void set_shared_cache_policy(bool read_through, bool write_back);
    void set_collect_parent_count_statistics(bool collect);
    void set_defer_statistics(bool defer);
    void reserve_local_cache(std::size_t entries_per_target);
    void flush_statistics() final;
    double local_score(int target, const FlatSet &parents) final;
    std::unique_ptr<ScorerInterface> clone() const final;
};
