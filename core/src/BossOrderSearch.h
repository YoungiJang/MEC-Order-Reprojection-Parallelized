#pragma once

#include "ScorerInterface.h"
#include "set_ops.h"

#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

struct BossOrderOptions {
    int serial_max_sweeps = 0;          // 0 means run to convergence.
    unsigned seed = 20260525;
    unsigned initial_order_seed = 20260525;
    double min_gain = 1e-6;
    bool boss_use_gst = true;
    bool random_initial_order = false;
    bool trace_enabled = false;
    int trace_move_stride = 1;          // Serial/tail accepted-move trace stride.
    std::string trace_phase = "serial";
};

struct BossTraceEvent {
    double time_s = 0.0;
    double score = 0.0;
    double gain = 0.0;
    std::string phase;
    std::string event;
    int sweep = 0;
    int variable = -1;
    int accepted = 0;
    int committed = 0;
};

struct BossOrderResult {
    std::vector<int> order;
    std::vector<int> initial_order;
    std::vector<FlatSet> parents;
    std::vector<BossTraceEvent> trace_events;
    double score = 0.0;
    double runtime_s = 0.0;
    std::unordered_map<std::string, double> statistics;
};

class BossGSTNode;

class BossGST {
public:
    BossGST(int vertex,
            ScorerInterface* scorer,
            int n_variables,
            bool use_cache = true);
    double trace(const std::vector<char>& prefix_mask, FlatSet& parents);
    void append_statistics(std::unordered_map<std::string, double>& statistics,
                           const std::string& prefix) const;

private:
    friend class BossGSTNode;
    int vertex;
    ScorerInterface* scorer;
    bool use_cache = true;
    std::vector<int> available_template;
    std::unique_ptr<BossGSTNode> root;
    double trace_calls = 0.0;
    double cached_node_visits = 0.0;
    double cached_distinct_node_visits = 0.0;
    double cached_nodes_allocated = 0.0;
    double cached_grow_builds = 0.0;
    double cached_grow_candidate_checks = 0.0;
    double cached_branch_entries = 0.0;
    double cached_positive_branches = 0.0;
    double cached_child_materializations = 0.0;
    double cached_branch_considerations = 0.0;
    double cached_branch_prefix_hits = 0.0;
    double cached_shrink_builds = 0.0;
    double cached_shrink_candidate_checks = 0.0;
    double cached_shrink_removes = 0.0;
    double nocache_trace_calls = 0.0;
    double nocache_grow_candidate_checks = 0.0;
    double nocache_positive_branches = 0.0;
    double nocache_shrink_candidate_checks = 0.0;
    double nocache_shrink_removes = 0.0;

    double trace_without_cache(double current_score,
                               const std::vector<char>& prefix_mask,
                               std::vector<int>& available,
                               FlatSet& parents);
    double greedy_shrink(double current_score, FlatSet& parents);
};

class BossOrderSearch {
public:
    BossOrderSearch(int n_variables, ScorerInterface* scorer);

    BossOrderResult run_serial(const BossOrderOptions& options,
                               const std::vector<int>* initial_order = nullptr);
    BossOrderResult score_order(const BossOrderOptions& options,
                                const std::vector<int>* initial_order = nullptr);
    std::vector<double> score_orders(const BossOrderOptions& options,
                                     const std::vector<std::vector<int>>& orders,
                                     std::unordered_map<std::string, double>* statistics = nullptr);

private:
    int n_variables;
    ScorerInterface* scorer;

    std::vector<std::unique_ptr<BossGST>> make_gsts(ScorerInterface* scorer_for_gsts,
                                                    bool use_gst_cache = true) const;
    double trace_order(const std::vector<int>& order,
                       std::vector<std::unique_ptr<BossGST>>& gsts,
                       std::vector<FlatSet>& parents) const;
    // Port of Tetrad's single-thread Boss.betterMutation (numThreads==1 default relocation
    // move). This is the sole relocation path used by run_serial; with the single-thread
    // tie-break it reproduces Tetrad's default BOSS exactly (validated to SHD 0 on 100 seeds).
    bool tetrad_better_mutation(std::vector<int>& order,
                                std::vector<std::unique_ptr<BossGST>>& gsts,
                                int x,
                                double min_gain) const;
};
