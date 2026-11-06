#pragma once

#include "set_ops.h"

#include <vector>

// Tie-break between chain components that are simultaneously ready in the topological block order:
//   Index   = the component with the smallest index (= smallest node id) first (the rule of the Python pipeline),
//   Current = the component whose earliest node in the current ordering comes first (keeps the base ordering
//             close to the current ordering, so re-linearising moves fewer nodes across blocks).
enum class BlockTieRule { Index, Current };

struct ChainDecomposition {
    std::vector<std::vector<int>> components;      // node ids ascending; components indexed by their smallest node
    std::vector<std::vector<int>> undirected_adj;  // per node, ascending neighbour ids over the undirected edges
    std::vector<int> block_order;                  // component indices, topological w.r.t. the compelled edges
};

// Chain components of a CPDAG in the dag_to_cpdag convention (undirected edge = both directions present,
// compelled edge x -> y = x in cpdag[y] only) and a topological order of the components: component A precedes
// component B whenever a compelled edge runs from a node of A to a node of B.
ChainDecomposition decompose_cpdag(const std::vector<FlatSet>& cpdag,
                                   BlockTieRule rule,
                                   const std::vector<int>& current_order);

// The base ordering of a round: blocks in block_order, each block's nodes in their current_order positions.
std::vector<std::vector<int>> block_segments(const ChainDecomposition& dec, const std::vector<int>& current_order);
