#pragma once

#include "set_ops.h"

#include <vector>

// Convert a DAG into its CPDAG (completed PDAG / essential graph) using
// Chickering's two-pass algorithm (ORDER-EDGES + LABEL-EDGES). This is the same
// construction Tetrad's `dag2cpdag` uses, so the result is the Markov-equivalence
// class representative that can be compared directly against the original BOSS.
//
// Input and output both use the BOSS parent-set convention:
//   `parents[child]` holds every node `p` with an edge `p -> child`.
//
// In the returned CPDAG, a compelled (directed) edge `x -> y` appears as
// `x` in `cpdag[y]`, while a reversible (undirected) edge `x - y` appears in
// both directions: `x` in `cpdag[y]` and `y` in `cpdag[x]`.
std::vector<FlatSet> dag_to_cpdag(const std::vector<FlatSet>& parents);
