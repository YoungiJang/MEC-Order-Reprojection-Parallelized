#include "AmoJump.h"

#include "AmoEnum.h"
#include "OrderBatchScorer.h"
#include "GrowShrinkTree.h"
#include "cpdag.h"
#include "utils.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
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

// ---- checkpoint file: "key value..." lines; doubles in hexadecimal floating point (exact round trip)
struct Checkpoint {
    int n_variables = 0;
    long cap = 0;
    int ties = 0;
    std::vector<int> start_order, cur_order, best_order;
    double start_score = 0.0, cur_score = 0.0, best = 0.0, base_dev = 0.0, elapsed = 0.0;
    int rounds = 0, jumps = 0, segments = 1;
    bool capped = false, have_best = false;
    long orders_scored = 0, candidates = 0, enumerated = 0, tried = 0;
};

std::string hex_double(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%a", v);
    return buf;
}

void save_checkpoint(const std::string& path, const Checkpoint& c) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp);
        if (!f) {
            throw std::runtime_error("could not write checkpoint: " + tmp);
        }
        auto order = [&](const char* key, const std::vector<int>& o) {
            f << key;
            for (int v : o) {
                f << ' ' << v;
            }
            f << '\n';
        };
        f << "amojump_checkpoint 1\n";
        f << "n_variables " << c.n_variables << "\ncap " << c.cap << "\nties " << c.ties << '\n';
        order("start_order", c.start_order);
        order("cur_order", c.cur_order);
        order("best_order", c.best_order);
        f << "start_score " << hex_double(c.start_score) << "\ncur_score " << hex_double(c.cur_score)
          << "\nbest " << hex_double(c.best) << "\nbase_dev " << hex_double(c.base_dev)
          << "\nelapsed " << hex_double(c.elapsed) << '\n';
        f << "rounds " << c.rounds << "\njumps " << c.jumps << "\nsegments " << c.segments
          << "\ncapped " << (c.capped ? 1 : 0) << "\nhave_best " << (c.have_best ? 1 : 0)
          << "\norders_scored " << c.orders_scored << "\ncandidates " << c.candidates
          << "\nenumerated " << c.enumerated << "\ntried " << c.tried << "\nend\n";
        if (!f) {
            throw std::runtime_error("could not write checkpoint: " + tmp);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        throw std::runtime_error("could not rename checkpoint to " + path);
    }
}

bool load_checkpoint(const std::string& path, Checkpoint& c) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::unordered_map<std::string, std::string> kv;
    std::string line;
    bool complete = false;
    while (std::getline(f, line)) {
        if (line == "end") {
            complete = true;
            break;
        }
        const std::size_t sp = line.find(' ');
        kv[line.substr(0, sp)] = sp == std::string::npos ? "" : line.substr(sp + 1);
    }
    if (!complete || kv["amojump_checkpoint"] != "1") {
        throw std::runtime_error("malformed checkpoint: " + path);
    }
    auto order = [&](const char* key) {
        std::vector<int> o;
        std::istringstream in(kv[key]);
        int v;
        while (in >> v) {
            o.push_back(v);
        }
        return o;
    };
    auto dbl = [&](const char* key) { return std::strtod(kv[key].c_str(), nullptr); };
    c.n_variables = std::stoi(kv["n_variables"]);
    c.cap = std::stol(kv["cap"]);
    c.ties = std::stoi(kv["ties"]);
    c.start_order = order("start_order");
    c.cur_order = order("cur_order");
    c.best_order = order("best_order");
    c.start_score = dbl("start_score");
    c.cur_score = dbl("cur_score");
    c.best = dbl("best");
    c.base_dev = dbl("base_dev");
    c.elapsed = dbl("elapsed");
    c.rounds = std::stoi(kv["rounds"]);
    c.jumps = std::stoi(kv["jumps"]);
    c.segments = std::stoi(kv["segments"]);
    c.capped = kv["capped"] == "1";
    c.have_best = kv["have_best"] == "1";
    c.orders_scored = std::stol(kv["orders_scored"]);
    c.candidates = std::stol(kv["candidates"]);
    c.enumerated = std::stol(kv["enumerated"]);
    c.tried = std::stol(kv["tried"]);
    return true;
}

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

    // ---- checkpoint: resume when the file exists
    const bool checkpointing = !opts.checkpoint_path.empty();
    Checkpoint ck;
    const bool resume = checkpointing && load_checkpoint(opts.checkpoint_path, ck);
    if (resume && (ck.n_variables != opts.n_variables || ck.cap != opts.cap ||
                   ck.ties != static_cast<int>(opts.ties))) {
        throw std::runtime_error("checkpoint " + opts.checkpoint_path + " was written with other settings");
    }
    double elapsed_before = 0.0;                                    // search time of earlier segments
    auto segment_start = started;
    auto last_checkpoint = started;

    Projected cur = project(resume ? ck.cur_order : start);
    int first_round = 0;
    if (resume) {
        if (std::fabs(cur.score - ck.cur_score) > 1e-9 * std::max(1.0, std::fabs(ck.cur_score))) {
            throw std::runtime_error("checkpoint " + opts.checkpoint_path + " does not match the data");
        }
        r.start_order = ck.start_order;
        r.start_score = ck.start_score;
        r.jumps = ck.jumps;
        r.rounds = ck.rounds - 1;                                   // the interrupted round is counted again below
        r.segments = ck.segments + 1;
        elapsed_before = ck.elapsed;
        first_round = ck.rounds - 1;
    } else {
        r.start_order = cur.order;
        r.start_score = cur.score;
    }

    for (int round = first_round; round < opts.max_jumps; ++round) {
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
        long tried = 0;
        if (resume && round == first_round) {
            // continue the interrupted round at candidate `ck.tried`; the counters are those of the checkpoint
            r.orders_scored = ck.orders_scored;
            r.candidates = ck.candidates;
            r.enumerated = ck.enumerated;
            r.capped = r.capped || ck.capped;
            r.base_dev = std::max(r.base_dev, ck.base_dev);
            best = ck.best;
            best_order = ck.best_order;
            have_best = ck.have_best;
            tried = ck.tried;
            long rest = tried;
            for (int j = static_cast<int>(blocks.size()) - 1; j >= 0; --j) {
                const long radix = static_cast<long>(lists[static_cast<std::size_t>(j)].size());
                counter[static_cast<std::size_t>(j)] = static_cast<std::size_t>(rest % radix);
                rest /= radix;
            }
            segment_start = std::chrono::high_resolution_clock::now();  // re-enumeration is not search time
            last_checkpoint = segment_start;
        }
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
        while (true) {
            if (checkpointing && (tried & 1023) == 0 && measure_time(last_checkpoint) >= opts.checkpoint_interval) {
                pipe.drain();                                          // every candidate before `tried` is scored
                Checkpoint c;
                c.n_variables = opts.n_variables;
                c.cap = opts.cap;
                c.ties = static_cast<int>(opts.ties);
                c.start_order = r.start_order;
                c.start_score = r.start_score;
                c.cur_order = cur.order;
                c.cur_score = cur.score;
                c.best_order = best_order;
                c.best = best;
                c.have_best = have_best;
                c.base_dev = r.base_dev;
                c.elapsed = elapsed_before + measure_time(segment_start);
                c.rounds = r.rounds;
                c.jumps = r.jumps;
                c.segments = r.segments;
                c.capped = r.capped;
                c.orders_scored = r.orders_scored + pipe.scored();
                c.candidates = r.candidates + pipe.scored();
                c.enumerated = r.enumerated;
                c.tried = tried;
                save_checkpoint(opts.checkpoint_path, c);
                last_checkpoint = std::chrono::high_resolution_clock::now();
            }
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
    r.runtime_s = elapsed_before + measure_time(segment_start);
    return r;
}
