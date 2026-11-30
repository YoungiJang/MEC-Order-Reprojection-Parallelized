#include "GrowShrinkTree.h"

#include <algorithm>
#include <numeric>
#include <random>

namespace {

void erase_value(std::vector<int>& values, int v) {
    auto it = std::find(values.begin(), values.end(), v);
    if (it != values.end()) {
        values.erase(it);
    }
}

}  // namespace

class GrowShrinkTree::Node {
public:
    Node(GrowShrinkTree* tree, double score) : tree_(tree), grow_score_(score), shrink_score_(score) {}

    double trace(const std::vector<char>& prefix_mask, std::vector<int>& available, FlatSet& parents) {
        if (!branches_built_) {
            grow(available, parents);
        }
        for (auto& branch : branches_) {
            erase_value(available, branch.add);
            if (prefix_mask[static_cast<std::size_t>(branch.add)]) {
                if (!branch.child) {
                    branch.child = std::make_unique<Node>(tree_, branch.score);
                }
                parents.insert(branch.add);
                return branch.child->trace(prefix_mask, available, parents);
            }
        }
        if (!shrink_built_) {
            shrink(parents);
            return shrink_score_;
        }
        for (int remove : remove_sequence_) {
            parents.erase(remove);
        }
        return shrink_score_;
    }

private:
    struct Branch {
        int add = -1;
        double score = 0.0;
        std::unique_ptr<Node> child;
        Branch(int a, double s) : add(a), score(s) {}
    };

    void grow(const std::vector<int>& available, FlatSet& parents) {
        static thread_local FlatSet trial;
        branches_.clear();
        for (int candidate : available) {
            if (parents.contains(candidate)) {
                continue;
            }
            union_with_single_element(parents, candidate, trial);
            const double score = tree_->scorer_.local_score(tree_->vertex_, trial);
            if (score > grow_score_) {
                branches_.emplace_back(candidate, score);
            }
        }
        std::sort(branches_.begin(), branches_.end(), [](const Branch& a, const Branch& b) {
            return a.score > b.score || (a.score == b.score && a.add < b.add);
        });
        branches_built_ = true;
    }

    void shrink(FlatSet& parents) {
        static thread_local FlatSet trial;
        double current = grow_score_;
        remove_sequence_.clear();
        while (true) {
            int best_remove = -1;
            for (const int candidate : parents) {   // ascending: the first maximum is the smallest index
                trial = parents;
                trial.erase(candidate);
                const double score = tree_->scorer_.local_score(tree_->vertex_, trial);
                if (score > current) {
                    current = score;
                    best_remove = candidate;
                }
            }
            if (best_remove < 0) {
                break;
            }
            remove_sequence_.push_back(best_remove);
            parents.erase(best_remove);
        }
        shrink_score_ = current;
        shrink_built_ = true;
    }

    GrowShrinkTree* tree_;
    double grow_score_;
    double shrink_score_;
    bool branches_built_ = false;
    bool shrink_built_ = false;
    std::vector<Branch> branches_;
    std::vector<int> remove_sequence_;
};

GrowShrinkTree::GrowShrinkTree(int vertex, Scorer& scorer, int n_variables) : vertex_(vertex), scorer_(scorer) {
    available_template_.reserve(static_cast<std::size_t>(n_variables));
    for (int i = 0; i < n_variables; ++i) {
        if (i != vertex) {
            available_template_.push_back(i);
        }
    }
    const FlatSet empty;
    root_ = std::make_unique<Node>(this, scorer_.local_score(vertex_, empty));
}

GrowShrinkTree::~GrowShrinkTree() = default;

double GrowShrinkTree::trace(const std::vector<char>& prefix_mask, FlatSet& parents) {
    parents.clear();
    static thread_local std::vector<int> available;
    available.assign(available_template_.begin(), available_template_.end());
    return root_->trace(prefix_mask, available, parents);
}

double project_order(const std::vector<int>& order, Scorer& scorer, std::vector<FlatSet>& parents) {
    const int p = static_cast<int>(order.size());
    // fresh trees for every ordering, built up front as in the research implementation (make_gsts + trace_order)
    std::vector<std::unique_ptr<GrowShrinkTree>> trees;
    trees.reserve(static_cast<std::size_t>(p));
    for (int v = 0; v < p; ++v) {
        trees.push_back(std::make_unique<GrowShrinkTree>(v, scorer, p));
    }
    parents.assign(static_cast<std::size_t>(p), FlatSet{});
    std::vector<char> prefix_mask(static_cast<std::size_t>(p), 0);
    FlatSet pa;
    double total = 0.0;
    for (int node : order) {
        const double score = trees[static_cast<std::size_t>(node)]->trace(prefix_mask, pa);
        parents[static_cast<std::size_t>(node)] = pa;
        total += score;
        prefix_mask[static_cast<std::size_t>(node)] = 1;
    }
    return total;
}

std::vector<int> make_initial_order(int p, bool random, unsigned seed) {
    std::vector<int> order(static_cast<std::size_t>(p));
    std::iota(order.begin(), order.end(), 0);
    if (random) {
        std::mt19937 rng(seed);
        std::shuffle(order.begin(), order.end(), rng);
    }
    return order;
}
