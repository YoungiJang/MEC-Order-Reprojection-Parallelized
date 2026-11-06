#include "AmoJump.h"

#include "AmoEnum.h"
#include "cpdag.h"
#include "utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace {

std::vector<int> concat(const std::vector<std::vector<int>>& segments) {
    std::vector<int> order;
    for (const auto& seg : segments) {
        order.insert(order.end(), seg.begin(), seg.end());
    }
    return order;
}

std::vector<int> splice(const std::vector<std::vector<int>>& segments, std::size_t pos, const std::vector<int>& seg) {
    std::vector<int> order;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const auto& s = (i == pos) ? seg : segments[i];
        order.insert(order.end(), s.begin(), s.end());
    }
    return order;
}

} // namespace

AmoJumpResult amo_jump(BossOrderSearch& search,
                       const BossOrderOptions& boss_options,
                       const std::vector<int>* start,
                       const AmoJumpOptions& opts) {
    const auto started = std::chrono::high_resolution_clock::now();
    AmoJumpResult r;
    BossOrderResult cur = search.score_order(boss_options, start);     // projection of the start ordering
    ++r.orders_scored;
    r.start_order = cur.order;
    r.start_score = cur.score;

    for (int round = 0; round < opts.max_jumps; ++round) {
        ++r.rounds;
        const std::vector<FlatSet> cpdag = dag_to_cpdag(cur.parents);
        const ChainDecomposition dec = decompose_cpdag(cpdag, opts.ties, cur.order);
        const std::vector<std::vector<int>> segments = block_segments(dec, cur.order);
        const std::vector<int> base = concat(segments);
        const BossOrderResult base_res = search.score_order(boss_options, &base);
        ++r.orders_scored;
        const double s0 = base_res.score;
        r.base_dev = std::max(r.base_dev, std::fabs(s0 - cur.score));
        bool improved = false;

        if (opts.space == AmoJumpOptions::Space::Product) {
            // AMO orderings of every non-trivial block (each list truncated at the cap), then the Cartesian
            // product in mixed-radix order: the first block is the slowest index, the last block the fastest.
            std::vector<std::size_t> blocks;                           // positions of the non-trivial blocks
            std::vector<std::vector<std::vector<int>>> lists;
            for (std::size_t bi = 0; bi < dec.block_order.size(); ++bi) {
                const std::vector<int>& comp = dec.components[dec.block_order[bi]];
                if (comp.size() < 2) {
                    continue;
                }
                std::vector<std::vector<int>> orderings;
                mcs_enum(comp, dec.undirected_adj, [&](const std::vector<int>& tau) {
                    if (static_cast<long>(orderings.size()) >= opts.cap) {
                        r.capped = true;                               // list truncated at the cap
                        return false;
                    }
                    orderings.push_back(tau);
                    return true;
                });
                r.enumerated += static_cast<long>(orderings.size());
                blocks.push_back(bi);
                lists.push_back(std::move(orderings));
            }
            if (!blocks.empty()) {
                std::vector<std::size_t> counter(blocks.size(), 0);
                std::vector<std::vector<int>> combined = segments;
                double best = cur.score + kJumpTolerance;
                std::vector<std::size_t> best_counter;
                long tried = 0;
                bool more = true;
                while (more) {
                    for (std::size_t j = 0; j < blocks.size(); ++j) {
                        combined[blocks[j]] = lists[j][counter[j]];
                    }
                    const std::vector<int> cand = concat(combined);
                    BossOrderResult res = search.score_order(boss_options, &cand);
                    ++r.orders_scored;
                    ++tried;
                    if (opts.mode == AmoJumpOptions::Mode::First) {
                        if (res.score > s0 + kJumpTolerance && res.score > cur.score + kJumpTolerance) {
                            cur = std::move(res);
                            ++r.jumps;
                            improved = true;
                            break;
                        }
                    } else if (res.score > best) {
                        best = res.score;
                        best_counter = counter;
                    }
                    if (tried >= opts.cap) {
                        r.capped = true;                               // combination budget exhausted
                        break;
                    }
                    // next combination: increment the last block's index, carry towards the first block
                    int j = static_cast<int>(blocks.size()) - 1;
                    while (j >= 0) {
                        if (++counter[j] < lists[j].size()) {
                            break;
                        }
                        counter[j] = 0;
                        --j;
                    }
                    more = j >= 0;
                }
                if (opts.mode == AmoJumpOptions::Mode::Best && !best_counter.empty()) {
                    for (std::size_t j = 0; j < blocks.size(); ++j) {
                        combined[blocks[j]] = lists[j][best_counter[j]];
                    }
                    const std::vector<int> cand = concat(combined);
                    BossOrderResult res = search.score_order(boss_options, &cand);
                    ++r.orders_scored;
                    if (res.score > cur.score + kJumpTolerance) {
                        cur = std::move(res);
                        ++r.jumps;
                        improved = true;
                    }
                }
            }
        } else if (opts.mode == AmoJumpOptions::Mode::First) {
            for (std::size_t bi = 0; bi < dec.block_order.size() && !improved; ++bi) {
                const std::vector<int>& comp = dec.components[dec.block_order[bi]];
                if (comp.size() < 2) {
                    continue;
                }
                long tried = 0;
                mcs_enum(comp, dec.undirected_adj, [&](const std::vector<int>& tau) {
                    ++tried;
                    ++r.enumerated;
                    const std::vector<int> cand = splice(segments, bi, tau);
                    BossOrderResult res = search.score_order(boss_options, &cand);
                    ++r.orders_scored;
                    if (res.score > s0 + kJumpTolerance && res.score > cur.score + kJumpTolerance) {
                        cur = std::move(res);
                        ++r.jumps;
                        improved = true;
                        return false;                                  // accepted: restart from the first block
                    }
                    if (tried >= opts.cap) {
                        r.capped = true;                               // budget exhausted: skip this component
                        return false;
                    }
                    return true;
                });
            }
        } else {
            std::vector<std::vector<int>> combined = segments;
            bool any = false;
            for (std::size_t bi = 0; bi < dec.block_order.size(); ++bi) {
                const std::vector<int>& comp = dec.components[dec.block_order[bi]];
                if (comp.size() < 2) {
                    continue;
                }
                std::vector<std::vector<int>> orderings;
                bool exhaustive = true;
                mcs_enum(comp, dec.undirected_adj, [&](const std::vector<int>& tau) {
                    if (static_cast<long>(orderings.size()) >= opts.cap) {
                        exhaustive = false;                            // more AMOs than the cap: give up on it
                        return false;
                    }
                    orderings.push_back(tau);
                    return true;
                });
                r.enumerated += static_cast<long>(orderings.size()) + (exhaustive ? 0 : 1);
                if (!exhaustive) {
                    r.capped = true;
                    continue;
                }
                double best = s0 + kJumpTolerance;
                const std::vector<int>* best_tau = nullptr;
                for (const auto& tau : orderings) {
                    const std::vector<int> cand = splice(segments, bi, tau);
                    const BossOrderResult res = search.score_order(boss_options, &cand);
                    ++r.orders_scored;
                    if (res.score > best) {
                        best = res.score;
                        best_tau = &tau;
                    }
                }
                if (best_tau != nullptr) {
                    combined[bi] = *best_tau;
                    any = true;
                }
            }
            if (any) {
                const std::vector<int> cand = concat(combined);
                BossOrderResult res = search.score_order(boss_options, &cand);
                ++r.orders_scored;
                if (res.score > cur.score + kJumpTolerance) {
                    cur = std::move(res);
                    ++r.jumps;
                    improved = true;
                }
            }
        }
        if (!improved) {
            break;
        }
    }
    r.order = cur.order;
    r.parents = cur.parents;
    r.score = cur.score;
    r.runtime_s = measure_time(started);
    return r;
}
