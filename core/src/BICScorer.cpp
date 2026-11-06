#include "BICScorer.h"

#include <algorithm>

namespace {

template<typename CacheVector>
void summarize_cache(const CacheVector& cache,
                     double& entries,
                     double& key_ints,
                     double& max_key_size) {
    entries = 0.0;
    key_ints = 0.0;
    max_key_size = 0.0;
    for (const auto& cache_target : cache) {
        entries += static_cast<double>(cache_target.size());
        for (const auto& [parents, score] : cache_target) {
            (void)score;
            const double parent_count = static_cast<double>(parents.size());
            key_ints += parent_count;
            max_key_size = std::max(max_key_size, parent_count);
        }
    }
}

} // namespace

MatrixXd compute_covariance(const MatrixXd &data) {
    const long n_samples = data.rows();

    const MatrixXd centered = data.rowwise() - data.colwise().mean();
    MatrixXd covariance_matrix = centered.adjoint() * centered / n_samples;
    return covariance_matrix;
}

MatrixXd compute_covariance(const MatrixXd &data, const VectorXi &interventions_index) {
    const long n_samples = data.rows();
    const MatrixXd centered = data.rowwise() - data.colwise().mean();
    MatrixXd covariance_matrix = centered.adjoint() * centered / n_samples;
    return covariance_matrix;
}

BICScorer::BICScorer(const MatrixXd &data, double alpha)
    : data(data), alpha(alpha), covariance_matrix(std::make_shared<MatrixXd>(compute_covariance(data))),
      shared_cache(std::make_shared<SharedState>(data.cols())),
      local_cache(data.cols()) {
    n_variables = data.cols();
    n_samples = data.rows();
}

BICScorer::BICScorer(const BICScorer &other, bool shallow_cache)
    : data(other.data), alpha(other.alpha), covariance_matrix(other.covariance_matrix),
      local_cache(other.n_variables) {
    n_variables = other.n_variables;
    n_samples = other.n_samples;
    if (shallow_cache) {
        shared_cache = other.shared_cache;
    } else {
        shared_cache = std::make_shared<SharedState>(n_variables);
    }
    local_cache_enabled = other.local_cache_enabled;
    shared_cache_read_through = other.shared_cache_read_through;
    shared_cache_write_back = other.shared_cache_write_back;
    defer_statistics = other.defer_statistics;
    collect_parent_count_statistics = other.collect_parent_count_statistics;
    local_cache_reserve_entries = other.local_cache_reserve_entries;
    reserve_local_cache(local_cache_reserve_entries);
}

std::unique_ptr<ScorerInterface> BICScorer::clone() const {
    return std::make_unique<BICScorer>(*this, true); // true = shallow_cache
}

void BICScorer::set_local_cache_enabled(bool enabled) {
    local_cache_enabled = enabled;
    statistics["local_score-local-cache-enabled"] = enabled ? 1.0 : 0.0;
}

void BICScorer::set_shared_cache_policy(bool read_through, bool write_back) {
    shared_cache_read_through = read_through;
    shared_cache_write_back = write_back;
    statistics["local_score-shared-cache-read-through"] = read_through ? 1.0 : 0.0;
    statistics["local_score-shared-cache-write-back"] = write_back ? 1.0 : 0.0;
}

void BICScorer::set_collect_parent_count_statistics(bool collect) {
    collect_parent_count_statistics = collect;
    statistics["local_score-parent-count-profiling-enabled"] = collect ? 1.0 : 0.0;
}

void BICScorer::set_defer_statistics(bool defer) {
    defer_statistics = defer;
}

void BICScorer::reserve_local_cache(std::size_t entries_per_target) {
    if (entries_per_target == 0) {
        return;
    }
    local_cache_reserve_entries = entries_per_target;
    for (auto& cache_target : local_cache) {
        cache_target.reserve(entries_per_target);
    }
}

void BICScorer::increment_statistic(const std::string& key, double& counter) {
    if (defer_statistics) {
        counter += 1.0;
    } else {
        statistics[key]++;
    }
}

void BICScorer::record_parent_count(std::size_t parent_count) {
    local_score_parent_count_sum += static_cast<double>(parent_count);
    local_score_parent_count_max =
            std::max(local_score_parent_count_max, static_cast<double>(parent_count));
    if (parent_count == 0) {
        local_score_parent_count_0 += 1.0;
    } else if (parent_count == 1) {
        local_score_parent_count_1 += 1.0;
    } else if (parent_count == 2) {
        local_score_parent_count_2 += 1.0;
    } else if (parent_count == 3) {
        local_score_parent_count_3 += 1.0;
    } else if (parent_count == 4) {
        local_score_parent_count_4 += 1.0;
    } else if (parent_count <= 8) {
        local_score_parent_count_5_8 += 1.0;
    } else if (parent_count <= 16) {
        local_score_parent_count_9_16 += 1.0;
    } else {
        local_score_parent_count_17_plus += 1.0;
    }
}

void BICScorer::flush_statistics() {
    if (defer_statistics) {
        statistics["local_score-#calls-total"] = local_score_calls_total;
        statistics["local_score-#calls-local-hit"] = local_score_calls_local_hit;
        statistics["local_score-#calls-shared-probe"] = local_score_calls_shared_probe;
        statistics["local_score-#calls-shared-hit"] = local_score_calls_shared_hit;
        statistics["local_score-#calls-nocache"] = local_score_calls_nocache;
        statistics["local_score-#calls-shared-write"] = local_score_calls_shared_write;
    }
    statistics["local_score-parent-count-profiling-enabled"] =
            collect_parent_count_statistics ? 1.0 : 0.0;
    if (collect_parent_count_statistics) {
        statistics["local_score-parent-count-sum"] = local_score_parent_count_sum;
        statistics["local_score-parent-count-mean"] =
                local_score_calls_total > 0.0 ? local_score_parent_count_sum / local_score_calls_total : 0.0;
        statistics["local_score-parent-count-max"] = local_score_parent_count_max;
        statistics["local_score-parent-count-0"] = local_score_parent_count_0;
        statistics["local_score-parent-count-1"] = local_score_parent_count_1;
        statistics["local_score-parent-count-2"] = local_score_parent_count_2;
        statistics["local_score-parent-count-3"] = local_score_parent_count_3;
        statistics["local_score-parent-count-4"] = local_score_parent_count_4;
        statistics["local_score-parent-count-5-8"] = local_score_parent_count_5_8;
        statistics["local_score-parent-count-9-16"] = local_score_parent_count_9_16;
        statistics["local_score-parent-count-17-plus"] = local_score_parent_count_17_plus;
    }
    statistics["local_score-local-cache-enabled"] = local_cache_enabled ? 1.0 : 0.0;
    statistics["local_score-shared-cache-read-through"] = shared_cache_read_through ? 1.0 : 0.0;
    statistics["local_score-shared-cache-write-back"] = shared_cache_write_back ? 1.0 : 0.0;
    flush_cache_statistics();
}

void BICScorer::flush_cache_statistics() {
    double local_entries = 0.0;
    double local_key_ints = 0.0;
    double local_max_key_size = 0.0;
    summarize_cache(local_cache, local_entries, local_key_ints, local_max_key_size);

    double shared_entries = 0.0;
    double shared_key_ints = 0.0;
    double shared_max_key_size = 0.0;
    for (long target = 0; target < n_variables; ++target) {
        std::shared_lock<std::shared_mutex> lock(shared_cache->mutexes[target]);
        const auto& cache_target = shared_cache->cache[target];
        shared_entries += static_cast<double>(cache_target.size());
        for (const auto& [parents, score] : cache_target) {
            (void)score;
            const double parent_count = static_cast<double>(parents.size());
            shared_key_ints += parent_count;
            shared_max_key_size = std::max(shared_max_key_size, parent_count);
        }
    }

    statistics["local_score-cache-local-entries"] = local_entries;
    statistics["local_score-cache-local-key-ints"] = local_key_ints;
    statistics["local_score-cache-local-mean-key-size"] =
            local_entries > 0.0 ? local_key_ints / local_entries : 0.0;
    statistics["local_score-cache-local-max-key-size"] = local_max_key_size;
    statistics["local_score-cache-shared-entries"] = shared_entries;
    statistics["local_score-cache-shared-key-ints"] = shared_key_ints;
    statistics["local_score-cache-shared-mean-key-size"] =
            shared_entries > 0.0 ? shared_key_ints / shared_entries : 0.0;
    statistics["local_score-cache-shared-max-key-size"] = shared_max_key_size;
    statistics["local_score-cache-flatset-sizeof"] = static_cast<double>(sizeof(FlatSet));
    statistics["local_score-cache-flatset-inline-capacity"] =
            static_cast<double>(FLATSET_INLINE_CAPACITY);
    statistics["local_score-cache-double-sizeof"] = static_cast<double>(sizeof(double));
}

double log_binomial(const int n, const int k) {
    // by definition: log(n choose k) = log(n!) - log(k!) - log((n-k)!)
    // and log-gamma(n+1) = log(n!)
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1);
}


double BICScorer::local_score(int target, const FlatSet &parents) {
    // opt #6: static key avoids constructing/allocating the std::string per call
    // (24-char key exceeds SSO -> a heap alloc on every local_score otherwise).
    static const std::string k_calls_total{"local_score-#calls-total"};
    increment_statistic(k_calls_total, local_score_calls_total);
    if (collect_parent_count_statistics) {
        record_parent_count(parents.size());
    }

    auto &local_cache_target = local_cache[target];
    if (local_cache_enabled) {
        auto local_it = local_cache_target.find(parents);
        if (local_it != local_cache_target.end()) {
            static const std::string k_calls_local_hit{"local_score-#calls-local-hit"};
            increment_statistic(k_calls_local_hit, local_score_calls_local_hit);
            return local_it->second;
        }
    }

    if (shared_cache_read_through) {
        static const std::string k_shared_probe{"local_score-#calls-shared-probe"};
        increment_statistic(k_shared_probe, local_score_calls_shared_probe);
        std::shared_lock<std::shared_mutex> lock(shared_cache->mutexes[target]);
        auto &cache_target = shared_cache->cache[target];
        auto it = cache_target.find(parents);
        if (it != cache_target.end()) {
            static const std::string k_shared_hit{"local_score-#calls-shared-hit"};
            increment_statistic(k_shared_hit, local_score_calls_shared_hit);
            if (local_cache_enabled) {
                local_cache_target.emplace(parents, it->second);
            }
            return it->second;
        }
    }

    static const std::string k_calls_nocache{"local_score-#calls-nocache"};
    increment_statistic(k_calls_nocache, local_score_calls_nocache);

    // compute score
    // Extracting 'cov_target_target' value
    const MatrixXd& covariance = *covariance_matrix;
    double cov_target_target = covariance(target, target);

    double sigma;
    if (parents.empty()) {
        sigma = cov_target_target;
    } else {
        const int p_size = parents.size();
        // opt #1 (practical arena): reuse per-thread grow-only scratch buffers instead
        // of allocating a fresh matrix/vector on every cache-missing local_score call
        // ("reuse, don't free"). thread_local is safe: each worker thread evaluates
        // candidates serially, and a global pmr arena is unsafe here because temporary
        // and persistent FlatSets share one type.
        static thread_local std::vector<int> parents_vector;
        static thread_local MatrixXd cov_pp_buf;
        static thread_local VectorXd cov_pt_buf;
        parents_vector.assign(parents.begin(), parents.end());
        if (cov_pp_buf.rows() < p_size) cov_pp_buf.resize(p_size, p_size);
        if (cov_pt_buf.size() < p_size) cov_pt_buf.resize(p_size);

        // Building the 'cov_parents_parents' matrix (top-left block of the buffer)
        auto cov_parents_parents = cov_pp_buf.topLeftCorner(p_size, p_size);
        for (int i = 0; i < p_size; ++i) {
            for (int j = 0; j < p_size; ++j) {
                cov_parents_parents(i, j) =
                        covariance(parents_vector[i], parents_vector[j]);
            }
        }
        // Building the 'cov_parents_target' vector (head of the buffer)
        auto cov_parents_target = cov_pt_buf.head(p_size);
        for (int i = 0; i < p_size; ++i) {
            cov_parents_target(i) = covariance(parents_vector[i], target);
        }

        VectorXd beta = cov_parents_parents.llt().solve(cov_parents_target);
        sigma = cov_target_target - (cov_parents_target.transpose() * beta).value();
    }
    // Calculating the log-likelihood without the constant
    double log_likelihood_no_constant = -0.5 * n_samples * (1 + std::log(sigma));

    // Calculating the BIC regularization term
    double bic_regularization = 0.5 * std::log(n_samples) * (parents.size() + 1.) * alpha;

    //    double prior_regularization = log_binomial(n_variables - 1, parents.size());
    // makes things worse

    // Calculating the BIC score
    double bic = log_likelihood_no_constant - bic_regularization;
    // bic = bic / n_samples;
    if (local_cache_enabled) {
        local_cache_target.emplace(parents, bic);
    }

    if (shared_cache_write_back) {
        static const std::string k_shared_write{"local_score-#calls-shared-write"};
        increment_statistic(k_shared_write, local_score_calls_shared_write);
        std::unique_lock<std::shared_mutex> lock(shared_cache->mutexes[target]);
        auto &shared_cache_target = shared_cache->cache[target];
        shared_cache_target.emplace(parents, bic);
    }

    return bic;
}
