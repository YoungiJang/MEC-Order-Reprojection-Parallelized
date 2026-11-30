#include "BICScorer.h"

#include <cmath>

namespace {

Eigen::MatrixXd compute_covariance(const Eigen::MatrixXd& data) {
    const long n_samples = data.rows();
    const Eigen::MatrixXd centered = data.rowwise() - data.colwise().mean();
    Eigen::MatrixXd covariance = centered.adjoint() * centered / n_samples;
    return covariance;
}

}  // namespace

BICScorer::BICScorer(const Eigen::MatrixXd& data, double alpha)
    : n_variables_(static_cast<int>(data.cols())),
      n_samples_(data.rows()),
      alpha_(alpha),
      covariance_(std::make_shared<Eigen::MatrixXd>(compute_covariance(data))) {}

BICScorer::BICScorer(const BICScorer& other)
    : n_variables_(other.n_variables_),
      n_samples_(other.n_samples_),
      alpha_(other.alpha_),
      covariance_(other.covariance_) {}

std::unique_ptr<Scorer> BICScorer::clone() const { return std::make_unique<BICScorer>(*this); }

double BICScorer::local_score(int target, const FlatSet& parents) {
    calls_ += 1.0;

    const Eigen::MatrixXd& covariance = *covariance_;
    const double cov_target_target = covariance(target, target);
    double sigma;
    if (parents.empty()) {
        sigma = cov_target_target;
    } else {
        const int k = static_cast<int>(parents.size());
        // per-thread grow-only scratch buffers: no allocation on the hot path
        static thread_local std::vector<int> parent_values;
        static thread_local Eigen::MatrixXd cov_pp_buf;
        static thread_local Eigen::VectorXd cov_pt_buf;
        parent_values.assign(parents.begin(), parents.end());
        if (cov_pp_buf.rows() < k) cov_pp_buf.resize(k, k);
        if (cov_pt_buf.size() < k) cov_pt_buf.resize(k);
        auto cov_parents_parents = cov_pp_buf.topLeftCorner(k, k);
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j) {
                cov_parents_parents(i, j) = covariance(parent_values[static_cast<std::size_t>(i)],
                                                       parent_values[static_cast<std::size_t>(j)]);
            }
        }
        auto cov_parents_target = cov_pt_buf.head(k);
        for (int i = 0; i < k; ++i) {
            cov_parents_target(i) = covariance(parent_values[static_cast<std::size_t>(i)], target);
        }
        const Eigen::VectorXd beta = cov_parents_parents.llt().solve(cov_parents_target);
        sigma = cov_target_target - (cov_parents_target.transpose() * beta).value();
    }
    const double log_likelihood = -0.5 * static_cast<double>(n_samples_) * (1.0 + std::log(sigma));
    const double penalty = 0.5 * std::log(static_cast<double>(n_samples_)) * (static_cast<double>(parents.size()) + 1.0) * alpha_;
    return log_likelihood - penalty;
}

void BICScorer::append_statistics(std::unordered_map<std::string, double>& stats) const {
    stats["bic_calls"] += calls_;
}
