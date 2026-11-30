#pragma once

#include "Scorer.h"

#include <memory>
#include <vector>

// Grow-shrink tree (GST) of one variable, as in BOSS (Andrews et al., 2023) and in the research implementation:
// a node is a parent set reached by greedy growth; it stores, once computed, the candidates that improve its score
// sorted by score (ties: smaller index), and a child per candidate that has been followed. Projecting the variable
// onto a prefix walks from the root, at every node taking the first stored candidate that lies in the prefix, and
// applies the stored greedy shrink at the end: grow adds the predecessor with the highest local score while that
// strictly improves the score (ties: smaller index), shrink removes the parent whose removal gives the highest
// score while that strictly improves it (ties: smaller index).
//
// The tree only pays off when it is kept across many orderings. AMO-jump in the research implementation builds
// fresh trees for every ordering it projects (BossOrderSearch::score_order) and discards them; project_order()
// reproduces exactly that: p new trees per ordering.
class GrowShrinkTree {
public:
    GrowShrinkTree(int vertex, Scorer& scorer, int n_variables);
    ~GrowShrinkTree();
    // Parent set and local score of the vertex given its predecessors (prefix_mask[v] != 0).
    double trace(const std::vector<char>& prefix_mask, FlatSet& parents);

private:
    class Node;
    int vertex_;
    Scorer& scorer_;
    std::vector<int> available_template_;
    std::unique_ptr<Node> root_;
};

// Grow-shrink projection of an ordering through p freshly built trees (the research implementation's projection).
// Returns the score of the projected DAG (sum of the local scores in position order); parents[v] receives the
// parent set of v.
double project_order(const std::vector<int>& order, Scorer& scorer, std::vector<FlatSet>& parents);

// The identity ordering, or a uniformly random permutation drawn with std::mt19937(seed) and std::shuffle
// (the generator of the research pipeline, so the same seed gives the same ordering).
std::vector<int> make_initial_order(int p, bool random, unsigned seed);
