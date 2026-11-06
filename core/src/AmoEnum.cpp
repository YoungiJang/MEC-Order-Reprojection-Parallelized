#include "AmoEnum.h"

#include <algorithm>
#include <set>
#include <unordered_map>

namespace {

class McsEnumerator {
public:
    McsEnumerator(const std::vector<int>& nodes,
                  const std::vector<std::vector<int>>& global_adj,
                  const std::function<bool(const std::vector<int>&)>& visit)
        : nodes(nodes), visit_cb(visit), n(static_cast<int>(nodes.size())) {
        std::unordered_map<int, int> local;
        for (int i = 0; i < n; ++i) {
            local[nodes[i]] = i;
        }
        adj.assign(n, {});
        for (int i = 0; i < n; ++i) {
            for (int w : global_adj[nodes[i]]) {
                auto it = local.find(w);
                if (it != local.end()) {
                    adj[i].push_back(it->second);
                }
            }
            std::sort(adj[i].begin(), adj[i].end());
        }
        label.assign(n, 0);
        buckets.assign(n + 1, {});
        for (int i = 0; i < n; ++i) {
            buckets[0].insert(i);
        }
        visited.assign(n, 0);
        out.assign(n, 0);
    }

    std::size_t run() {
        if (n == 0) {
            return 0;
        }
        enumerate();
        return count;
    }

private:
    const std::vector<int>& nodes;
    const std::function<bool(const std::vector<int>&)>& visit_cb;
    int n;
    std::vector<std::vector<int>> adj;        // local ids
    std::vector<int> label;                   // number of visited neighbours
    std::vector<std::set<int>> buckets;       // A[i] = unvisited vertices with label i
    std::vector<char> visited;
    std::vector<int> tau;                     // visited sequence (local ids)
    std::vector<int> out;
    std::size_t count = 0;
    bool stop = false;

    void visit(int x) {
        buckets[label[x]].erase(x);
        visited[x] = 1;
        tau.push_back(x);
        for (int w : adj[x]) {
            if (!visited[w]) {
                buckets[label[w]].erase(w);
                ++label[w];
                buckets[label[w]].insert(w);
            }
        }
    }

    void unvisit(int x) {
        for (int w : adj[x]) {
            if (!visited[w]) {
                buckets[label[w]].erase(w);
                --label[w];
                buckets[label[w]].insert(w);
            }
        }
        tau.pop_back();
        visited[x] = 0;
        buckets[label[x]].insert(x);
    }

    void enumerate() {
        if (stop) {
            return;
        }
        if (static_cast<int>(tau.size()) == n) {
            for (int i = 0; i < n; ++i) {
                out[i] = nodes[tau[i]];
            }
            ++count;
            if (!visit_cb(out)) {
                stop = true;
            }
            return;
        }
        int i = n - 1;
        while (buckets[i].empty()) {
            --i;
        }
        const int v = *buckets[i].begin();          // smallest vertex of the highest-label set
        int x = v;
        std::vector<int> branch;                     // the other vertices of v's component in G[A[i]], ascending
        while (true) {
            visit(x);
            enumerate();
            unvisit(x);
            if (stop) {
                return;
            }
            if (x == v) {
                std::set<int> seen{v};
                std::vector<int> stack{v};
                branch.clear();
                while (!stack.empty()) {
                    const int a = stack.back();
                    stack.pop_back();
                    for (int b : adj[a]) {
                        if (buckets[i].count(b) && !seen.count(b)) {
                            seen.insert(b);
                            branch.push_back(b);
                            stack.push_back(b);
                        }
                    }
                }
                std::sort(branch.begin(), branch.end(), std::greater<int>());   // pop_back() yields ascending
            }
            if (branch.empty()) {
                break;
            }
            x = branch.back();
            branch.pop_back();
        }
    }
};

} // namespace

std::size_t mcs_enum(const std::vector<int>& nodes,
                     const std::vector<std::vector<int>>& adj,
                     const std::function<bool(const std::vector<int>&)>& visit) {
    McsEnumerator enumerator(nodes, adj, visit);
    return enumerator.run();
}
