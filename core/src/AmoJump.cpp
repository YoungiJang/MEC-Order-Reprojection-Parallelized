#include "AmoJump.h"

#include "AmoEnum.h"
#include "OrderBatchScorer.h"
#include "GrowShrinkTree.h"
#include "cpdag.h"
#include "utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <stdexcept>

namespace {

void concat_into(std::vector<int>& order, const std::vector<std::vector<int>>& segments) {
    order.clear();
    for (const auto& seg : segments) {
        order.insert(order.end(), seg.begin(), seg.end());
    }
}

// A chunk of candidate orderings; orders[0 .. used) are the candidates, the rest keep their capacity for reuse.
struct Chunk {
    std::vector<std::vector<int>> orders;
    std::size_t used = 0;
};

// Streams candidates through an OrderBatchScorer in chunks of `chunk_size`, keeping up to scorer.n_slots()
// chunks in flight, and hands every scored chunk to `on_scored`. Chunk storage rotates between the slots and the
// chunk under construction, so after warm-up no allocation happens per candidate.
class CandidatePipeline {
public:
    CandidatePipeline(OrderBatchScorer& scorer,
                      std::size_t chunk_size,
                      std::function<void(const std::vector<std::vector<int>>&, const std::vector<double>&)> on_scored)
        : scorer_(scorer),
          chunk_size_(std::max<std::size_t>(1, chunk_size)),
          on_scored_(std::move(on_scored)),
          slots_(static_cast<std::size_t>(std::max(1, scorer.n_slots()))) {}

    void push(const std::vector<int>& order) {
        if (cur_.used == cur_.orders.size()) {
            cur_.orders.emplace_back();
        }
        cur_.orders[cur_.used].assign(order.begin(), order.end());
        ++cur_.used;
        if (cur_.used >= chunk_size_) {
            flush();
        }
    }
    long scored() const { return scored_; }

    // Submit the partial chunk and collect every chunk still in flight.
    void drain() {
        flush();
        while (!queue_.empty()) {
            collect_oldest();
        }
    }

private:
    void flush() {
        if (cur_.used == 0) {
            return;
        }
        if (queue_.size() == slots_.size()) {
            collect_oldest();
        }
        const int s = next_slot_;
        Chunk& chunk = slots_[static_cast<std::size_t>(s)];
        std::swap(cur_, chunk);            // the collected chunk's storage becomes the next current chunk
        cur_.used = 0;
        chunk.orders.resize(chunk.used);   // the scorer sees exactly the candidates (a shorter last chunk only)
        scorer_.submit(s, chunk.orders);
        queue_.push_back(s);
        next_slot_ = (next_slot_ + 1) % static_cast<int>(slots_.size());
    }

    void collect_oldest() {
        const int s = queue_.front();
        queue_.pop_front();
        const std::vector<double>& scores = scorer_.collect(s);
        scored_ += static_cast<long>(scores.size());
        on_scored_(slots_[static_cast<std::size_t>(s)].orders, scores);
        slots_[static_cast<std::size_t>(s)].used = 0;
    }

    OrderBatchScorer& scorer_;
    std::size_t chunk_size_;
    std::function<void(const std::vector<std::vector<int>>&, const std::vector<double>&)> on_scored_;
    std::vector<Chunk> slots_;
    std::deque<int> queue_;
    Chunk cur_;
    int next_slot_ = 0;
    long scored_ = 0;
};

} // namespace

AmoJumpResult amo_jump(const std::vector<int>& start, Scorer& scorer, const AmoJumpOptions& opts) {
    if (opts.batch == nullptr) {
        throw std::runtime_error("amo_jump: a batch scorer is required");
    }
    const auto started = std::chrono::high_resolution_clock::now();
    AmoJumpResult r;
    struct Projected {
        std::vector<int> order;
        std::vector<FlatSet> parents;
        double score = 0.0;
    };
    auto project = [&](const std::vector<int>& order) {
        Projected res;
        res.order = order;
        res.score = project_order(order, scorer, res.parents);
        ++r.orders_scored;
        return res;
    };
    OrderBatchScorer& batch = *opts.batch;
    const std::size_t chunk = static_cast<std::size_t>(std::max(1, opts.batch_size));

    Projected cur = project(start);
    r.start_order = cur.order;
    r.start_score = cur.score;

    for (int round = 0; round < opts.max_jumps; ++round) {
        ++r.rounds;
        const std::vector<FlatSet> cpdag = dag_to_cpdag(cur.parents);
        const ChainDecomposition dec = decompose_cpdag(cpdag, opts.ties, cur.order);
        const std::vector<std::vector<int>> segments = block_segments(dec, cur.order);
        std::vector<int> base;
        concat_into(base, segments);
        const double s0 = project(base).score;
        r.base_dev = std::max(r.base_dev, std::fabs(s0 - cur.score));
        {
            int max_parents = 0;
            for (const FlatSet& pa : cur.parents) {
                max_parents = std::max(max_parents, static_cast<int>(pa.size()));
            }
            batch.hint_max_parents(max_parents + 1);
        }

        // AMO orderings of every non-trivial block (each list truncated at the cap).
        std::vector<std::size_t> blocks;                               // positions of the non-trivial blocks
        std::vector<std::vector<std::vector<int>>> lists;
        for (std::size_t bi = 0; bi < dec.block_order.size(); ++bi) {
            const std::vector<int>& comp = dec.components[dec.block_order[bi]];
            if (comp.size() < 2) {
                continue;
            }
            std::vector<std::vector<int>> orderings;
            mcs_enum(comp, dec.undirected_adj, [&](const std::vector<int>& tau) {
                if (static_cast<long>(orderings.size()) >= opts.cap) {
                    r.capped = true;                                   // list truncated at the cap
                    return false;
                }
                orderings.push_back(tau);
                return true;
            });
            r.enumerated += static_cast<long>(orderings.size());
            blocks.push_back(bi);
            lists.push_back(std::move(orderings));
        }
        if (blocks.empty()) {
            break;                                                     // the class has a single DAG
        }

        // The Cartesian product in mixed-radix order: every DAG of the class, scored in chunks; keep the best.
        std::vector<std::size_t> counter(blocks.size(), 0);
        std::vector<std::vector<int>> combined = segments;
        double best = cur.score + kJumpTolerance;
        std::vector<int> best_order;
        bool have_best = false;
        CandidatePipeline pipe(batch, chunk, [&](const std::vector<std::vector<int>>& orders, const std::vector<double>& sc) {
            for (std::size_t i = 0; i < sc.size(); ++i) {
                if (sc[i] > best) {
                    best = sc[i];
                    best_order = orders[i];
                    have_best = true;
                }
            }
        });
        std::vector<int> scratch;
        long tried = 0;
        while (true) {
            for (std::size_t j = 0; j < blocks.size(); ++j) {
                combined[blocks[j]] = lists[j][counter[j]];
            }
            concat_into(scratch, combined);
            pipe.push(scratch);
            ++tried;
            if (tried >= opts.cap) {
                r.capped = true;                                       // combination budget exhausted
                break;
            }
            // next combination: increment the last block's index, carry towards the first block
            int j = static_cast<int>(blocks.size()) - 1;
            while (j >= 0) {
                if (++counter[static_cast<std::size_t>(j)] < lists[static_cast<std::size_t>(j)].size()) {
                    break;
                }
                counter[static_cast<std::size_t>(j)] = 0;
                --j;
            }
            if (j < 0) {
                break;
            }
        }
        pipe.drain();
        r.orders_scored += pipe.scored();
        r.candidates += pipe.scored();

        if (!have_best) {
            break;
        }
        Projected res = project(best_order);
        if (res.score > cur.score + kJumpTolerance) {
            cur = std::move(res);
            ++r.jumps;
        } else {
            break;
        }
    }
    r.order = cur.order;
    r.parents = cur.parents;
    r.score = cur.score;
    r.runtime_s = measure_time(started);
    return r;
}
