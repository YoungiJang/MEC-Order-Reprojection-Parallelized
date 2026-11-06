#pragma once

#include "set_ops.h"
#include "utils.h"
#include <memory>
#include <string>
#include <unordered_map>

using namespace std::chrono;

class ScorerInterface {
public:
    std::unordered_map<std::string, double> statistics;
    virtual ~ScorerInterface() = default;

    virtual double local_score(int target, const FlatSet &parents) = 0;
    virtual std::unique_ptr<ScorerInterface> clone() const = 0;
    virtual void flush_statistics() {}

    void merge_statistics(const std::unordered_map<std::string, double>& minor_stats) {
        for (const auto& [key, value] : minor_stats) {
            statistics[key] += value;
        }
    }

    double score_insert(int target, const FlatSet &parents, int parent_to_add) {
        // opt #6: static keys (avoid per-call std::string alloc); opt #1/#3: reuse a
        // per-thread scratch set (cache copies the key, so no aliasing). thread_local
        // is safe: score_insert is called serially within each worker thread.
        static const std::string k_calls{"score_insert-#calls"}, k_time{"score_insert-time"};
        statistics[k_calls]++;

        auto start_time = high_resolution_clock::now();
        double score_without_new_parent = local_score(target, parents);
        static thread_local FlatSet parents_with_new_parent;
        union_with_single_element(parents, parent_to_add, parents_with_new_parent);
        double score_with_new_parent = local_score(target, parents_with_new_parent);

        statistics[k_time] += measure_time(start_time);

        return score_with_new_parent - score_without_new_parent;
    }

    double score_delete(int target, const FlatSet &parents, int parent_to_remove) {
        static const std::string k_calls{"score_delete-#calls"}, k_time{"score_delete-time"};
        statistics[k_calls]++;

        auto start_time = high_resolution_clock::now();
        double score_with_old_parent = local_score(target, parents);
        static thread_local FlatSet parents_without_old_parent;
        parents_without_old_parent.clear();
        for (auto p: parents) {
            if (p != parent_to_remove) { parents_without_old_parent.insert(p); }
        }
        double score_without_old_parent = local_score(target, parents_without_old_parent);

        statistics[k_time] += measure_time(start_time);

        return score_without_old_parent - score_with_old_parent;
    }
};
