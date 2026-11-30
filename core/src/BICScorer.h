#pragma once

#include "Scorer.h"

#define EIGEN_USE_BLAS
#include <Eigen/Dense>

#include <memory>
#include <unordered_map>
#include <vector>

using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// BIC local score of a linear-Gaussian model:
//   local(v | Pa) = -n/2 (1 + log var(v | Pa)) - alpha/2 log(n) (|Pa| + 1),
//   var(v | Pa)   = C[v,v] - C[Pa,v]^T C[Pa,Pa]^-1 C[Pa,v],
// with C the sample covariance (centred, divided by n). Every call computes the score (no cache), as the research
// implementation does by default.
class BICScorer final : public Scorer {
public:
    BICScorer(const Eigen::MatrixXd& data, double alpha);   // data: n x p
    BICScorer(const BICScorer& other);                      // shares the covariance

    double local_score(int target, const FlatSet& parents) override;
    std::unique_ptr<Scorer> clone() const override;
    void append_statistics(std::unordered_map<std::string, double>& stats) const override;

    // Ingredients of the score, for scorers that reproduce it elsewhere (the CUDA batch scorer).
    const Eigen::MatrixXd& covariance() const { return *covariance_; }
    long samples() const { return n_samples_; }
    int variables() const { return n_variables_; }
    double penalty_multiplier() const { return alpha_; }

private:
    int n_variables_ = 0;
    long n_samples_ = 0;
    double alpha_ = 2.0;
    std::shared_ptr<const Eigen::MatrixXd> covariance_;
    double calls_ = 0.0;
};
