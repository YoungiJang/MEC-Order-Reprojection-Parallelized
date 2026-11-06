#include "BossOrderSearch.h"
#include "utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

using namespace std::chrono;

namespace {

void erase_value(std::vector<int>& values, int v) {
    auto it = std::find(values.begin(), values.end(), v);
    if (it != values.end()) {
        values.erase(it);
    }
}

std::vector<int> identity_order(int n) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    return order;
}

std::vector<int> make_initial_order(int n, const BossOrderOptions& options) {
    std::vector<int> order = identity_order(n);
    if (options.random_initial_order) {
        std::mt19937 rng(options.initial_order_seed);
        std::shuffle(order.begin(), order.end(), rng);
    }
    return order;
}

} // namespace

class BossGSTNode {
public:
    BossGSTNode(BossGST* tree, int add = -1, double score = std::numeric_limits<double>::quiet_NaN())
        : tree(tree), add(add) {
        tree->cached_nodes_allocated += 1.0;
        if (std::isnan(score)) {
            FlatSet empty;
            score = tree->scorer->local_score(tree->vertex, empty);
        }
        grow_score = score;
        shrink_score = score;
    }

    double trace(const std::vector<char>& prefix_mask, std::vector<int>& available, FlatSet& parents) {
        tree->cached_node_visits += 1.0;
        if (!ever_visited) {
            ever_visited = true;
            tree->cached_distinct_node_visits += 1.0;
        }
        if (!branches_built) {
            grow(available, parents, grow_score);
        }
        for (auto& branch : branches) {
            tree->cached_branch_considerations += 1.0;
            erase_value(available, branch.add);
            if (prefix_mask[branch.add]) {
                tree->cached_branch_prefix_hits += 1.0;
                if (!branch.child) {
                    branch.child = std::make_unique<BossGSTNode>(tree, branch.add, branch.grow_score);
                    tree->cached_child_materializations += 1.0;
                }
                parents.insert(branch.add);
                return branch.child->trace(prefix_mask, available, parents);
            }
        }
        if (!shrink_built) {
            shrink(parents);
            return shrink_score;
        }
        for (int remove : remove_sequence) {
            parents.erase(remove);
        }
        return shrink_score;
    }

private:
    BossGST* tree;
    int add;
    double grow_score = 0.0;
    double shrink_score = 0.0;
    bool branches_built = false;
    bool shrink_built = false;
    bool ever_visited = false;
    struct Branch {
        int add = -1;
        double grow_score = 0.0;
        std::unique_ptr<BossGSTNode> child;

        Branch(int add, double grow_score) : add(add), grow_score(grow_score) {}
        Branch(Branch&&) noexcept = default;
        Branch& operator=(Branch&&) noexcept = default;
        Branch(const Branch&) = delete;
        Branch& operator=(const Branch&) = delete;
    };
    std::vector<Branch> branches;
    std::vector<int> remove_sequence;

    double greedy_shrink(double current_score, FlatSet& parents, std::vector<int>& sequence) {
        sequence.clear();
        while (true) {
            int best_remove = -1;
            std::vector<int> parent_values(parents.begin(), parents.end());
            for (int candidate : parent_values) {
                tree->cached_shrink_candidate_checks += 1.0;
                parents.erase(candidate);
                const double score = tree->scorer->local_score(tree->vertex, parents);
                parents.insert(candidate);
                if (score > current_score) {
                    current_score = score;
                    best_remove = candidate;
                }
            }
            if (best_remove < 0) {
                break;
            }
            sequence.push_back(best_remove);
            tree->cached_shrink_removes += 1.0;
            parents.erase(best_remove);
        }
        return current_score;
    }

    void grow(const std::vector<int>& available, FlatSet& parents, double base_score) {
        tree->cached_grow_builds += 1.0;
        branches.clear();
        for (int candidate : available) {
            if (parents.contains(candidate)) {
                continue;
            }
            tree->cached_grow_candidate_checks += 1.0;
            parents.insert(candidate);
            const double score = tree->scorer->local_score(tree->vertex, parents);
            parents.erase(candidate);
            if (score > base_score) {
                tree->cached_branch_entries += 1.0;
                tree->cached_positive_branches += 1.0;
                branches.emplace_back(candidate, score);
            }
        }
        std::sort(branches.begin(), branches.end(),
                  [](const Branch& lhs, const Branch& rhs) {
                      return lhs.grow_score > rhs.grow_score;
                  });
        branches_built = true;
    }

    void shrink(FlatSet& parents) {
        tree->cached_shrink_builds += 1.0;
        shrink_score = greedy_shrink(grow_score, parents, remove_sequence);
        shrink_built = true;
    }
};

BossGST::BossGST(int vertex, ScorerInterface* scorer, int n_variables, bool use_cache)
    : vertex(vertex), scorer(scorer), use_cache(use_cache) {
    available_template.reserve(n_variables - 1);
    for (int i = 0; i < n_variables; ++i) {
        if (i != vertex) {
            available_template.push_back(i);
        }
    }
    if (this->use_cache) {
        root = std::make_unique<BossGSTNode>(this);
    }
}

double BossGST::greedy_shrink(double current_score, FlatSet& parents) {
    while (true) {
        int best_remove = -1;
        std::vector<int> parent_values(parents.begin(), parents.end());
        for (int candidate : parent_values) {
            nocache_shrink_candidate_checks += 1.0;
            parents.erase(candidate);
            const double shrunk_score = scorer->local_score(vertex, parents);
            parents.insert(candidate);
            if (shrunk_score > current_score) {
                current_score = shrunk_score;
                best_remove = candidate;
            }
        }
        if (best_remove < 0) {
            break;
        }
        nocache_shrink_removes += 1.0;
        parents.erase(best_remove);
    }
    return current_score;
}

double BossGST::trace_without_cache(double current_score,
                                    const std::vector<char>& prefix_mask,
                                    std::vector<int>& available,
                                    FlatSet& parents) {
    std::vector<std::pair<int, double>> branches;
    branches.reserve(available.size());
    nocache_trace_calls += 1.0;
    for (int candidate : available) {
        if (parents.contains(candidate)) {
            continue;
        }
        nocache_grow_candidate_checks += 1.0;
        parents.insert(candidate);
        const double score = scorer->local_score(vertex, parents);
        parents.erase(candidate);
        if (score > current_score) {
            nocache_positive_branches += 1.0;
            branches.emplace_back(candidate, score);
        }
    }
    std::sort(branches.begin(), branches.end(),
              [](const auto& lhs, const auto& rhs) {
                  return lhs.second > rhs.second;
              });
    for (const auto& [add, score] : branches) {
        erase_value(available, add);
        if (prefix_mask[add]) {
            parents.insert(add);
            return trace_without_cache(score, prefix_mask, available, parents);
        }
    }
    return greedy_shrink(current_score, parents);
}

double BossGST::trace(const std::vector<char>& prefix_mask, FlatSet& parents) {
    trace_calls += 1.0;
    parents.clear();
    static thread_local std::vector<int> available;
    available.assign(available_template.begin(), available_template.end());
    if (!use_cache) {
        FlatSet empty;
        const double root_score = scorer->local_score(vertex, empty);
        return trace_without_cache(root_score, prefix_mask, available, parents);
    }
    return root->trace(prefix_mask, available, parents);
}

void BossGST::append_statistics(std::unordered_map<std::string, double>& statistics,
                                const std::string& prefix) const {
    statistics[prefix + "trace_calls"] += trace_calls;
    statistics[prefix + "cached_node_visits"] += cached_node_visits;
    statistics[prefix + "cached_distinct_node_visits"] += cached_distinct_node_visits;
    statistics[prefix + "cached_nodes_allocated"] += cached_nodes_allocated;
    statistics[prefix + "cached_unvisited_nodes"] +=
            std::max(0.0, cached_nodes_allocated - cached_distinct_node_visits);
    statistics[prefix + "cached_grow_builds"] += cached_grow_builds;
    statistics[prefix + "cached_grow_candidate_checks"] += cached_grow_candidate_checks;
    statistics[prefix + "cached_branch_entries"] += cached_branch_entries;
    statistics[prefix + "cached_positive_branches"] += cached_positive_branches;
    statistics[prefix + "cached_child_materializations"] += cached_child_materializations;
    statistics[prefix + "cached_child_nodes_allocated"] +=
            std::max(0.0, cached_nodes_allocated - (use_cache ? 1.0 : 0.0));
    statistics[prefix + "cached_branch_considerations"] += cached_branch_considerations;
    statistics[prefix + "cached_branch_prefix_hits"] += cached_branch_prefix_hits;
    statistics[prefix + "cached_branch_prefix_hit_rate_num"] += cached_branch_prefix_hits;
    statistics[prefix + "cached_branch_prefix_hit_rate_den"] += cached_branch_considerations;
    statistics[prefix + "cached_shrink_builds"] += cached_shrink_builds;
    statistics[prefix + "cached_shrink_candidate_checks"] += cached_shrink_candidate_checks;
    statistics[prefix + "cached_shrink_removes"] += cached_shrink_removes;
    statistics[prefix + "nocache_trace_calls"] += nocache_trace_calls;
    statistics[prefix + "nocache_grow_candidate_checks"] += nocache_grow_candidate_checks;
    statistics[prefix + "nocache_positive_branches"] += nocache_positive_branches;
    statistics[prefix + "nocache_shrink_candidate_checks"] += nocache_shrink_candidate_checks;
    statistics[prefix + "nocache_shrink_removes"] += nocache_shrink_removes;
}

BossOrderSearch::BossOrderSearch(int n_variables, ScorerInterface* scorer)
    : n_variables(n_variables), scorer(scorer) {}

std::vector<std::unique_ptr<BossGST>> BossOrderSearch::make_gsts(ScorerInterface* scorer_for_gsts,
                                                                 bool use_gst_cache) const {
    std::vector<std::unique_ptr<BossGST>> gsts;
    gsts.reserve(n_variables);
    for (int v = 0; v < n_variables; ++v) {
        gsts.push_back(std::make_unique<BossGST>(v, scorer_for_gsts, n_variables, use_gst_cache));
    }
    return gsts;
}

double BossOrderSearch::trace_order(const std::vector<int>& order,
                                    std::vector<std::unique_ptr<BossGST>>& gsts,
                                    std::vector<FlatSet>& parents) const {
    parents.assign(n_variables, FlatSet{});
    std::vector<char> prefix_mask(n_variables, 0);
    FlatSet pa;
    double total = 0.0;
    for (int node : order) {
        const double score = gsts[node]->trace(prefix_mask, pa);
        parents[node] = pa;
        total += score;
        prefix_mask[node] = 1;
    }
    return total;
}

bool BossOrderSearch::tetrad_better_mutation(std::vector<int>& order,
                                             std::vector<std::unique_ptr<BossGST>>& gsts,
                                             int x,
                                             double min_gain) const {
    // Port of Tetrad's single-thread Boss.betterMutation (numThreads==1, the default
    // relocation path). We build the same per-insertion scores as betterMutationAsync
    // (indexed over the x-removed list `others`), then select with the single-thread
    // tie-break: an m+2-slot enumeration that carries a *duplicate* score at x's own
    // original position. That duplicate makes the "best > orig -> best--" adjustment land
    // x one index later than the async path on equal-score ties -- the two paths diverge
    // into different local optima on ill-conditioned data, and Tetrad's numThreads==1
    // default takes this single-thread branch, so we match it exactly (see selection below).
    const int n = static_cast<int>(order.size());
    // Reused scratch buffers ("reuse, don't free"): serial relocation runs on one
    // thread, so thread_local avoids a fresh allocation on every call.
    static thread_local std::vector<int> others;
    static thread_local std::vector<char> Z;
    static thread_local std::vector<double> prefix_without, base_x, with_k, suffix_with, scores;
    FlatSet pa;

    // Build the x-removed sequence `others` and x's current position `curr`.
    others.clear();
    int curr = 0;
    for (int pos = 0; pos < n; ++pos) {
        if (order[pos] == x) {
            curr = static_cast<int>(others.size());
        } else {
            others.push_back(order[pos]);
        }
    }
    const int m = static_cast<int>(others.size());  // == n - 1

    Z.assign(n_variables, 0);
    prefix_without.assign(m + 1, 0.0);
    base_x.assign(m + 1, 0.0);
    with_k.assign(m, 0.0);
    suffix_with.assign(m + 1, 0.0);
    scores.assign(m + 1, 0.0);

    // scores[i] = total grow-shrink score of `others` with x inserted at slot i:
    //   sum_{k<i} trace(others[k], others[:k])           (prefix, without x)
    //   + trace(x, others[:i])                           (x itself)
    //   + sum_{k>=i} trace(others[k], others[:k] + {x})  (suffix, with x)

    // Prefix part (without x) and x's own score: grow Z over `others` in order
    // (incremental prefix — cache-friendly for the grow-shrink tree).
    for (int i = 0; i <= m; ++i) {
        base_x[i] = gsts[x]->trace(Z, pa);
        if (i < m) {
            prefix_without[i + 1] = prefix_without[i] + gsts[others[i]]->trace(Z, pa);
            Z[others[i]] = 1;
        }
    }
    // Suffix part (with x): Z currently holds all of `others`; add x and peel nodes
    // off the tail so the with-x prefixes shrink the same way propose_move queries
    // them, which keeps the grow-shrink tree's cached nodes reusable.
    Z[x] = 1;
    for (int k = m - 1; k >= 0; --k) {
        Z[others[k]] = 0;  // Z == {x} ∪ others[:k]
        with_k[k] = gsts[others[k]]->trace(Z, pa);
    }
    for (int i = m - 1; i >= 0; --i) {
        suffix_with[i] = suffix_with[i + 1] + with_k[i];
    }
    for (int i = 0; i <= m; ++i) {
        scores[i] = prefix_without[i] + base_x[i] + suffix_with[i];
    }

    // Single-thread betterMutation tie-break: reconstruct Tetrad's suborder.size()+1 = m+2
    // slot array, inserting a duplicate of the original-position score at `curr` (Tetrad's
    // forward loop emits `scores[index++]` at x without advancing the prefix, so x's slot is
    // scored twice). Selecting over this m+2 array reproduces numThreads==1 exactly.
    static thread_local std::vector<double> scores_full;
    scores_full.clear();
    scores_full.reserve(m + 2);
    for (int i = 0; i <= m; ++i) {
        if (i == curr) scores_full.push_back(scores[curr]);  // duplicate slot at x's original position
        scores_full.push_back(scores[i]);
    }
    const int original_position = curr;                       // the duplicate sits at index `curr`
    const int n_slots = static_cast<int>(scores_full.size());
    int best = n_slots - 1;
    for (int j = n_slots - 1; j >= 0; --j) {
        if (scores_full[j] + min_gain > scores_full[best]) {
            best = j;
        }
    }
    if (scores_full[original_position] + min_gain > scores_full[best]) {
        return false;
    }
    if (best > original_position) {
        --best;
    }
    // `best` is now an insertion slot into `others`; rebuild the order with x at that slot.
    order.assign(others.begin(), others.begin() + best);
    order.push_back(x);
    order.insert(order.end(), others.begin() + best, others.end());
    return true;
}

BossOrderResult BossOrderSearch::run_serial(const BossOrderOptions& options,
                                            const std::vector<int>* initial_order) {
    auto started = high_resolution_clock::now();
    BossOrderResult result;
    std::mt19937 rng(options.seed);
    std::vector<int> order = initial_order ? *initial_order : make_initial_order(n_variables, options);
    result.initial_order = order;
    std::vector<int> variables = identity_order(n_variables);
    auto gsts = make_gsts(scorer, options.boss_use_gst);
    std::vector<FlatSet> trace_parents;
    std::unique_ptr<ScorerInterface> trace_scorer;
    std::vector<std::unique_ptr<BossGST>> trace_gsts;
    double current_score = 0.0;
    if (options.trace_enabled) {
        trace_scorer = scorer->clone();
        trace_gsts = make_gsts(trace_scorer.get(), options.boss_use_gst);
        current_score = trace_order(order, trace_gsts, trace_parents);
        result.trace_events.push_back(BossTraceEvent{
                .time_s = measure_time(started),
                .score = current_score,
                .phase = options.trace_phase,
                .event = "initial"});
    }

    int sweeps = 0;
    int accepted = 0;
    while (true) {
        bool improved = false;
        int sweep_accepted = 0;
        // Tetrad alignment: visit a per-sweep snapshot of the current order,
        // front-to-back (Tetrad's `new ArrayList(suborder)`), with no shuffle.
        variables = order;
        for (int v : variables) {
            const bool changed = tetrad_better_mutation(order, gsts, v, options.min_gain);
            improved = improved || changed;
            accepted += static_cast<int>(changed);
            sweep_accepted += static_cast<int>(changed);
            if (changed && options.trace_enabled && options.trace_move_stride > 0 &&
                accepted % options.trace_move_stride == 0) {
                result.trace_events.push_back(BossTraceEvent{
                        .time_s = measure_time(started),
                        .score = current_score,
                        .phase = options.trace_phase,
                        .event = "accept",
                        .sweep = sweeps + 1,
                        .variable = v,
                        .accepted = accepted});
            }
        }
        sweeps += 1;
        if (options.trace_enabled) {
            result.trace_events.push_back(BossTraceEvent{
                    .time_s = measure_time(started),
                    .score = current_score,
                    .phase = options.trace_phase,
                    .event = "sweep",
                    .sweep = sweeps,
                    .accepted = accepted,
                    .committed = sweep_accepted});
        }
        // Single-thread betterMutation accepts only strictly-improving relocations, so the total
        // score rises on every accepted move and the search is monotone: `!improved` always fires
        // at a local optimum. This is exactly Tetrad's `do { ... } while (improved)` loop, so no
        // oscillation guard is needed. `serial_max_sweeps` (the --sweeps option) is an optional
        // user cap only.
        if (!improved) {
            break;
        }
        if (options.serial_max_sweeps > 0 && sweeps >= options.serial_max_sweeps) {
            break;
        }
    }

    result.order = std::move(order);
    result.score = trace_order(result.order, gsts, result.parents);
    result.runtime_s = measure_time(started);
    if (options.trace_enabled) {
        result.trace_events.push_back(BossTraceEvent{
                .time_s = result.runtime_s,
                .score = result.score,
                .phase = options.trace_phase,
                .event = "final",
                .sweep = sweeps,
                .accepted = accepted});
    }
    result.statistics["boss_serial_sweeps"] = sweeps;
    result.statistics["boss_serial_accepted"] = accepted;
    result.statistics["boss_use_gst"] = options.boss_use_gst ? 1 : 0;
    for (const auto& gst : gsts) {
        gst->append_statistics(result.statistics, "boss_gst_");
    }
    const double allocated = result.statistics["boss_gst_cached_nodes_allocated"];
    const double distinct_visited = result.statistics["boss_gst_cached_distinct_node_visits"];
    const double node_visits = result.statistics["boss_gst_cached_node_visits"];
    const double branch_den = result.statistics["boss_gst_cached_branch_prefix_hit_rate_den"];
    const double branch_num = result.statistics["boss_gst_cached_branch_prefix_hit_rate_num"];
    const double branch_entries = result.statistics["boss_gst_cached_branch_entries"];
    const double child_nodes = result.statistics["boss_gst_cached_child_nodes_allocated"];
    result.statistics["boss_gst_cached_node_reuse_ratio"] =
            allocated > 0.0 ? node_visits / allocated : 0.0;
    result.statistics["boss_gst_cached_distinct_visit_fraction"] =
            allocated > 0.0 ? distinct_visited / allocated : 0.0;
    result.statistics["boss_gst_cached_branch_prefix_hit_rate"] =
            branch_den > 0.0 ? branch_num / branch_den : 0.0;
    result.statistics["boss_gst_cached_child_materialization_rate"] =
            branch_entries > 0.0 ? child_nodes / branch_entries : 0.0;
    return result;
}

BossOrderResult BossOrderSearch::score_order(const BossOrderOptions& options,
                                             const std::vector<int>* initial_order) {
    auto started = high_resolution_clock::now();
    BossOrderResult result;
    std::vector<int> order = initial_order ? *initial_order : make_initial_order(n_variables, options);
    result.initial_order = order;
    result.order = order;
    auto gsts = make_gsts(scorer, options.boss_use_gst);
    result.score = trace_order(result.order, gsts, result.parents);
    result.runtime_s = measure_time(started);
    result.statistics["boss_serial_sweeps"] = 0;
    result.statistics["boss_serial_accepted"] = 0;
    result.statistics["boss_use_gst"] = options.boss_use_gst ? 1 : 0;
    result.statistics["boss_score_initial_only"] = 1;
    for (const auto& gst : gsts) {
        gst->append_statistics(result.statistics, "boss_gst_");
    }
    const double allocated = result.statistics["boss_gst_cached_nodes_allocated"];
    const double distinct_visited = result.statistics["boss_gst_cached_distinct_node_visits"];
    const double node_visits = result.statistics["boss_gst_cached_node_visits"];
    const double branch_den = result.statistics["boss_gst_cached_branch_prefix_hit_rate_den"];
    const double branch_num = result.statistics["boss_gst_cached_branch_prefix_hit_rate_num"];
    const double branch_entries = result.statistics["boss_gst_cached_branch_entries"];
    const double child_nodes = result.statistics["boss_gst_cached_child_nodes_allocated"];
    result.statistics["boss_gst_cached_node_reuse_ratio"] =
            allocated > 0.0 ? node_visits / allocated : 0.0;
    result.statistics["boss_gst_cached_distinct_visit_fraction"] =
            allocated > 0.0 ? distinct_visited / allocated : 0.0;
    result.statistics["boss_gst_cached_branch_prefix_hit_rate"] =
            branch_den > 0.0 ? branch_num / branch_den : 0.0;
    result.statistics["boss_gst_cached_child_materialization_rate"] =
            branch_entries > 0.0 ? child_nodes / branch_entries : 0.0;
    return result;
}

std::vector<double> BossOrderSearch::score_orders(
        const BossOrderOptions& options,
        const std::vector<std::vector<int>>& orders,
        std::unordered_map<std::string, double>* statistics) {
    auto gsts = make_gsts(scorer, options.boss_use_gst);
    std::vector<FlatSet> parents;
    std::vector<double> scores;
    scores.reserve(orders.size());
    for (const std::vector<int>& order : orders) {
        scores.push_back(trace_order(order, gsts, parents));
    }
    if (statistics != nullptr) {
        (*statistics)["boss_score_orders_count"] = static_cast<double>(orders.size());
        (*statistics)["boss_use_gst"] = options.boss_use_gst ? 1 : 0;
        for (const auto& gst : gsts) {
            gst->append_statistics(*statistics, "boss_gst_");
        }
        const double allocated = (*statistics)["boss_gst_cached_nodes_allocated"];
        const double distinct_visited = (*statistics)["boss_gst_cached_distinct_node_visits"];
        const double node_visits = (*statistics)["boss_gst_cached_node_visits"];
        const double branch_den = (*statistics)["boss_gst_cached_branch_prefix_hit_rate_den"];
        const double branch_num = (*statistics)["boss_gst_cached_branch_prefix_hit_rate_num"];
        const double branch_entries = (*statistics)["boss_gst_cached_branch_entries"];
        const double child_nodes = (*statistics)["boss_gst_cached_child_nodes_allocated"];
        (*statistics)["boss_gst_cached_node_reuse_ratio"] =
                allocated > 0.0 ? node_visits / allocated : 0.0;
        (*statistics)["boss_gst_cached_distinct_visit_fraction"] =
                allocated > 0.0 ? distinct_visited / allocated : 0.0;
        (*statistics)["boss_gst_cached_branch_prefix_hit_rate"] =
                branch_den > 0.0 ? branch_num / branch_den : 0.0;
        (*statistics)["boss_gst_cached_child_materialization_rate"] =
                branch_entries > 0.0 ? child_nodes / branch_entries : 0.0;
    }
    return scores;
}

