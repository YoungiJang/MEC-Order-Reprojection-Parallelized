#pragma once

#include "set_ops.h"

#include <memory>
#include <string>
#include <unordered_map>

// Local score of a variable given a parent set. The score of a DAG is the sum of its variables' local scores.
// clone() returns an independent copy for another thread; it shares the read-only data (the covariance).
class Scorer {
public:
    virtual ~Scorer() = default;
    virtual double local_score(int target, const FlatSet& parents) = 0;
    virtual std::unique_ptr<Scorer> clone() const = 0;
    virtual void append_statistics(std::unordered_map<std::string, double>&) const {}
};
