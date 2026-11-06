#pragma once

#include <cstddef>
#include <functional>
#include <vector>

// MCS-ENUM (Wienobst, Luttermann, Bannach & Liskiewicz, AAAI 2023, Algorithm 1): enumerate the acyclic
// moral orientations (AMOs) of a connected chordal graph, emitting exactly one maximum-cardinality-search
// ordering per AMO. Each emitted ordering is a topological order of its AMO (a before b <=> a -> b), so it can be
// handed to grow-shrink directly. Worst-case delay O(n + m); no counting, no clique tree.
//
// `nodes` are the component's node ids (ascending); `adj[v]` lists the undirected neighbours of node v (global
// ids; neighbours outside `nodes` are ignored). `visit` receives each ordering in global ids; returning false
// stops the enumeration early (lazy first-improvement use). Returns the number of orderings emitted.
std::size_t mcs_enum(const std::vector<int>& nodes,
                     const std::vector<std::vector<int>>& adj,
                     const std::function<bool(const std::vector<int>&)>& visit);
