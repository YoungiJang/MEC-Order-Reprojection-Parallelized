#include "ChainComponents.h"

#include <algorithm>
#include <set>
#include <utility>

ChainDecomposition decompose_cpdag(const std::vector<FlatSet>& cpdag,
                                   BlockTieRule rule,
                                   const std::vector<int>& current_order) {
    const int p = static_cast<int>(cpdag.size());
    ChainDecomposition dec;
    dec.undirected_adj.assign(p, {});
    std::vector<std::pair<int, int>> directed;                       // (from, to) compelled edges
    for (int v = 0; v < p; ++v) {
        for (int u : cpdag[v]) {                                     // u in parents[v]
            if (cpdag[u].contains(v)) {                              // and v in parents[u]: undirected u - v
                if (u < v) {
                    dec.undirected_adj[u].push_back(v);
                    dec.undirected_adj[v].push_back(u);
                }
            } else {
                directed.emplace_back(u, v);
            }
        }
    }
    for (auto& adj : dec.undirected_adj) {
        std::sort(adj.begin(), adj.end());
    }

    // connected components of the undirected skeleton, discovered from the smallest node upwards
    std::vector<int> comp_of(p, -1);
    for (int v = 0; v < p; ++v) {
        if (comp_of[v] >= 0) {
            continue;
        }
        const int ci = static_cast<int>(dec.components.size());
        std::vector<int> comp;
        std::vector<int> stack{v};
        comp_of[v] = ci;
        while (!stack.empty()) {
            const int x = stack.back();
            stack.pop_back();
            comp.push_back(x);
            for (int w : dec.undirected_adj[x]) {
                if (comp_of[w] < 0) {
                    comp_of[w] = ci;
                    stack.push_back(w);
                }
            }
        }
        std::sort(comp.begin(), comp.end());
        dec.components.push_back(std::move(comp));
    }

    // component DAG induced by the compelled edges, then Kahn's algorithm with the chosen tie-break
    const int k = static_cast<int>(dec.components.size());
    std::vector<std::set<int>> succ(k);
    std::vector<int> indeg(k, 0);
    for (const auto& [a, b] : directed) {
        const int ca = comp_of[a], cb = comp_of[b];
        if (ca != cb && succ[ca].insert(cb).second) {
            ++indeg[cb];
        }
    }
    std::vector<int> pos(p, 0);
    for (int i = 0; i < static_cast<int>(current_order.size()); ++i) {
        pos[current_order[i]] = i;
    }
    std::vector<int> key(k, 0);
    for (int ci = 0; ci < k; ++ci) {
        if (rule == BlockTieRule::Index) {
            key[ci] = ci;
        } else {
            int best = p;
            for (int v : dec.components[ci]) {
                best = std::min(best, pos[v]);
            }
            key[ci] = best;
        }
    }
    auto before = [&](int a, int b) { return key[a] != key[b] ? key[a] < key[b] : a < b; };
    std::vector<int> ready;
    for (int ci = 0; ci < k; ++ci) {
        if (indeg[ci] == 0) {
            ready.push_back(ci);
        }
    }
    std::sort(ready.begin(), ready.end(), before);
    while (!ready.empty()) {
        const int ci = ready.front();
        ready.erase(ready.begin());
        dec.block_order.push_back(ci);
        for (int cj : succ[ci]) {
            if (--indeg[cj] == 0) {
                ready.push_back(cj);
                std::sort(ready.begin(), ready.end(), before);
            }
        }
    }
    return dec;
}

std::vector<std::vector<int>> block_segments(const ChainDecomposition& dec, const std::vector<int>& current_order) {
    std::vector<int> pos(current_order.size(), 0);
    for (int i = 0; i < static_cast<int>(current_order.size()); ++i) {
        pos[current_order[i]] = i;
    }
    std::vector<std::vector<int>> segments;
    segments.reserve(dec.block_order.size());
    for (int ci : dec.block_order) {
        std::vector<int> seg = dec.components[ci];
        std::sort(seg.begin(), seg.end(), [&](int a, int b) { return pos[a] < pos[b]; });
        segments.push_back(std::move(seg));
    }
    return segments;
}
