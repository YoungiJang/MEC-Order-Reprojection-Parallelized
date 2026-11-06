#include "cpdag.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <queue>
#include <vector>

namespace {

enum class EdgeLabel { Unknown, Compelled, Reversible };

struct Edge {
    int from = -1;        // tail x of x -> y
    int to = -1;          // head y of x -> y
    int order = -1;       // ORDER-EDGES rank; -1 means unordered
    EdgeLabel label = EdgeLabel::Unknown;
};

// Deterministic topological sort via Kahn's algorithm. Ties are broken by the
// lowest node index so the resulting CPDAG is reproducible run to run.
std::vector<int> topological_rank(const std::vector<FlatSet>& parents) {
    const int n = static_cast<int>(parents.size());
    std::vector<int> indegree(n, 0);
    std::vector<std::vector<int>> children(n);
    for (int child = 0; child < n; ++child) {
        indegree[child] = static_cast<int>(parents[child].size());
        for (int parent : parents[child]) {
            children[parent].push_back(child);
        }
    }

    // Min-heap keyed by node index: emit the lowest-index available node each
    // step, reproducing the original linear scan's tie-break exactly (so the
    // resulting CPDAG is bit-identical) while running in O((n + e) log n)
    // instead of O(n^2). Nodes left in a stray cycle keep rank -1, as before.
    std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
    for (int node = 0; node < n; ++node) {
        if (indegree[node] == 0) {
            ready.push(node);
        }
    }
    std::vector<int> rank(n, -1);
    int assigned = 0;
    while (!ready.empty()) {
        const int next = ready.top();
        ready.pop();
        rank[next] = assigned++;
        for (int child : children[next]) {
            if (--indegree[child] == 0) {
                ready.push(child);
            }
        }
    }
    return rank;
}

}  // namespace

std::vector<FlatSet> dag_to_cpdag(const std::vector<FlatSet>& parents) {
    const int n = static_cast<int>(parents.size());
    const std::vector<int> rank = topological_rank(parents);

    // Collect every directed edge of the DAG.
    std::vector<Edge> edges;
    std::vector<std::vector<int>> incoming(n);  // edge indices with `to == y`.
    for (int child = 0; child < n; ++child) {
        for (int parent : parents[child]) {
            incoming[child].push_back(static_cast<int>(edges.size()));
            edges.push_back(Edge{parent, child, -1, EdgeLabel::Unknown});
        }
    }
    const int edge_count = static_cast<int>(edges.size());

    // --- ORDER-EDGES -------------------------------------------------------
    // Classic rule: repeatedly take the lowest-ordered head y with an unordered
    // incoming edge, then its highest-ordered tail x. Since a head y is fully
    // processed before any higher-ranked head, this is equivalent to visiting
    // heads in increasing rank and emitting their incoming edges in decreasing
    // tail rank. That reproduces the same order sequence in O(E log E) instead
    // of the old O(E * n) rescans. (Sorting incoming[y] is safe: LABEL-EDGES
    // below only tests existence conditions, so its iteration order is irrelevant.)
    std::vector<int> node_by_rank(n, -1);
    for (int node = 0; node < n; ++node) {
        if (rank[node] >= 0) {
            node_by_rank[rank[node]] = node;
        }
    }
    int next_order = 0;
    for (int r = 0; r < n; ++r) {
        const int y = node_by_rank[r];
        if (y < 0) {
            continue;
        }
        std::sort(incoming[y].begin(), incoming[y].end(),
                  [&](int lhs, int rhs) {
                      return rank[edges[lhs].from] > rank[edges[rhs].from];
                  });
        for (int edge_index : incoming[y]) {
            edges[edge_index].order = next_order++;
        }
    }

    // --- LABEL-EDGES -------------------------------------------------------
    // Process unknown edges in increasing ORDER-EDGES order.
    std::vector<int> edges_by_order(edge_count);
    for (int i = 0; i < edge_count; ++i) {
        edges_by_order[i] = i;
    }
    std::sort(edges_by_order.begin(), edges_by_order.end(),
              [&](int lhs, int rhs) { return edges[lhs].order < edges[rhs].order; });

    auto is_parent = [&](int candidate, int node) {
        return parents[node].contains(candidate);
    };

    for (int edge_index : edges_by_order) {
        if (edges[edge_index].label != EdgeLabel::Unknown) {
            continue;
        }
        const int x = edges[edge_index].from;
        const int y = edges[edge_index].to;

        bool labelled = false;
        // For every w -> x labelled compelled: if w is not a parent of y, then
        // x -> y and all edges into y are compelled; otherwise w -> y compelled.
        for (int in_x : incoming[x]) {
            if (edges[in_x].label != EdgeLabel::Compelled) {
                continue;
            }
            const int w = edges[in_x].from;
            if (!is_parent(w, y)) {
                for (int into_y : incoming[y]) {
                    edges[into_y].label = EdgeLabel::Compelled;
                }
                labelled = true;
                break;
            }
            for (int into_y : incoming[y]) {
                if (edges[into_y].from == w) {
                    edges[into_y].label = EdgeLabel::Compelled;
                }
            }
        }
        if (labelled) {
            continue;
        }

        // Is there z -> y with z != x and z not a parent of x? If so the edge
        // (and remaining unknown edges into y) are compelled; else reversible.
        bool has_unshielded = false;
        for (int into_y : incoming[y]) {
            const int z = edges[into_y].from;
            if (z != x && !is_parent(z, x)) {
                has_unshielded = true;
                break;
            }
        }
        const EdgeLabel decision =
                has_unshielded ? EdgeLabel::Compelled : EdgeLabel::Reversible;
        for (int into_y : incoming[y]) {
            if (edges[into_y].label == EdgeLabel::Unknown) {
                edges[into_y].label = decision;
            }
        }
    }

    // --- Assemble CPDAG ----------------------------------------------------
    std::vector<FlatSet> cpdag(n);
    for (const Edge& edge : edges) {
        cpdag[edge.to].insert(edge.from);
        if (edge.label == EdgeLabel::Reversible) {
            cpdag[edge.from].insert(edge.to);
        }
    }
    return cpdag;
}
