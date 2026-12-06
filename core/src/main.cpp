// amojump: AMO-jump from an initial ordering. Every round scores one candidate ordering per DAG of the current
// Markov equivalence class and moves to the best one if it improves; the candidates are scored by a CPU, OpenMP or
// CUDA batch scorer. The search itself (chain components, MCS-ENUM, acceptance) runs on the CPU.

#include "AmoJump.h"
#include "BICScorer.h"
#include "OrderBatchScorer.h"
#include "GrowShrinkTree.h"
#include "cpdag.h"

#include "cnpy.h"
#include "cxxopts.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

RowMajorMatrixXd load_npy_double_matrix(const std::string& filename) {
    cnpy::NpyArray arr = cnpy::npy_load(filename);
    if (arr.shape.size() != 2) {
        throw std::runtime_error("input .npy must be a 2D array");
    }
    if (arr.word_size != sizeof(double)) {
        throw std::runtime_error("input .npy must have dtype float64");
    }
    if (arr.fortran_order) {
        throw std::runtime_error("input .npy must be C-contiguous, not Fortran-order");
    }
    const auto rows = static_cast<Eigen::Index>(arr.shape[0]);
    const auto cols = static_cast<Eigen::Index>(arr.shape[1]);
    return Eigen::Map<const RowMajorMatrixXd>(arr.data<double>(), rows, cols);
}

std::string lowercase_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

std::vector<int> parse_order_line(std::string line) {
    for (char& ch : line) {
        if (ch == ',') {
            ch = ' ';
        }
    }
    std::stringstream ss(line);
    std::vector<int> order;
    int value;
    while (ss >> value) {
        order.push_back(value);
    }
    return order;
}

void check_order(const std::vector<int>& order, int n_variables, const std::string& what) {
    if (static_cast<int>(order.size()) != n_variables) {
        throw std::runtime_error(what + " has the wrong length");
    }
    std::vector<int> seen(static_cast<std::size_t>(n_variables), 0);
    for (int v : order) {
        if (v < 0 || v >= n_variables) {
            throw std::runtime_error(what + " contains an out-of-range index");
        }
        if (seen[static_cast<std::size_t>(v)]) {
            throw std::runtime_error(what + " contains a duplicate index");
        }
        seen[static_cast<std::size_t>(v)] = 1;
    }
}

std::vector<int> load_order_file(const std::string& filename, int n_variables) {
    std::ifstream in(filename);
    if (!in) {
        throw std::runtime_error("could not open initial_order_file: " + filename);
    }
    std::vector<int> order;
    std::string line;
    while (std::getline(in, line)) {
        const std::vector<int> part = parse_order_line(line);
        order.insert(order.end(), part.begin(), part.end());
    }
    check_order(order, n_variables, "initial_order_file");
    return order;
}

int count_edges(const std::vector<FlatSet>& parents) {
    int edges = 0;
    for (const FlatSet& parent_set : parents) {
        edges += static_cast<int>(parent_set.size());
    }
    return edges;
}

void write_adjacency_matrix(const fs::path& output_path, const std::vector<FlatSet>& parents) {
    std::ofstream out(output_path);
    if (!out) {
        throw std::runtime_error("could not open output file: " + output_path.string());
    }
    const int n = static_cast<int>(parents.size());
    for (int node = 0; node < n; ++node) {
        if (node > 0) {
            out << ',';
        }
        out << node;
    }
    out << '\n';
    for (int parent = 0; parent < n; ++parent) {
        for (int child = 0; child < n; ++child) {
            if (child > 0) {
                out << ',';
            }
            out << (parents[static_cast<std::size_t>(child)].contains(parent) ? 1 : 0);
        }
        out << '\n';
    }
}

void write_order(std::ofstream& out, const std::string& name, const std::vector<int>& order) {
    out << name;
    for (int v : order) {
        out << ", " << v;
    }
    out << '\n';
}

void write_sorted_statistics(std::ofstream& out, const std::unordered_map<std::string, double>& statistics) {
    std::vector<std::pair<std::string, double>> items(statistics.begin(), statistics.end());
    std::sort(items.begin(), items.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    for (const auto& [key, value] : items) {
        out << key << ", " << value << '\n';
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    std::cout << std::setprecision(16);

    cxxopts::Options options("amojump", "AMO-jump from an initial ordering; candidate orderings scored by a CPU, "
                                        "OpenMP or CUDA batch scorer");
    options.add_options()
            ("input", "Input data as a C-contiguous float64 .npy matrix (n x p)", cxxopts::value<std::string>())
            ("output", "Output adjacency-matrix CSV", cxxopts::value<std::string>()->default_value("amojump-graph.csv"))
            ("stats", "Output key/value statistics file", cxxopts::value<std::string>()->default_value("amojump-stats.txt"))
            ("graph_type", "Output graph type: cpdag or dag", cxxopts::value<std::string>()->default_value("cpdag"))
            ("alpha,a", "BIC penalty multiplier", cxxopts::value<double>()->default_value("2.0"))
            ("initial_order", "Initial ordering: random (a uniformly random permutation from --seed) or identity",
             cxxopts::value<std::string>()->default_value("random"))
            ("seed", "Seed of the random initial ordering", cxxopts::value<int>()->default_value("42"))
            ("initial_order_file", "Optional comma/space separated 0-based initial ordering (overrides --initial_order)",
             cxxopts::value<std::string>()->default_value(""))
            ("jump_cap", "Budget: AMO orderings per component and candidate orderings (DAGs of the class) per round",
             cxxopts::value<long>()->default_value("2000000"))
            ("max_jumps", "Maximum accepted jumps", cxxopts::value<int>()->default_value("100000"))
            ("block_ties", "Block order tie-break between ready components: current (earliest in the current "
                           "ordering) or index (smallest component index)",
             cxxopts::value<std::string>()->default_value("current"))
            ("batch_scorer", "How candidates are scored: cpu (one thread; fresh grow-shrink trees per candidate, as in "
                             "the research implementation), omp (the same on OpenMP threads over the candidates of a "
                             "chunk) or gpu (CUDA batch scorer, gpu/)",
             cxxopts::value<std::string>()->default_value("cpu"))
            ("batch_size", "Candidates per scored chunk; 0 = 1 for cpu, 16 x threads for omp, 8192 for gpu",
             cxxopts::value<int>()->default_value("0"))
            ("omp_threads", "[omp] worker threads; 0 = the OpenMP default", cxxopts::value<int>()->default_value("0"))
            ("gpu_slots", "[gpu] chunks kept in flight on separate CUDA streams (enumeration overlaps scoring)",
             cxxopts::value<int>()->default_value("2"))
            ("gpu_smem_cov", "[gpu] stage the covariance matrix in shared memory: auto, on or off",
             cxxopts::value<std::string>()->default_value("auto"))
            ("gpu_ablation", "[gpu] experiments only: switch optimizations off, comma separated: warp_kernel, thread_kernel, "
                             "natural_order, fixed_kmax, sync (see OrderBatchScorer.h); the result is unchanged",
             cxxopts::value<std::string>()->default_value(""))
            ("checkpoint", "Checkpoint file: the search state is saved there periodically, and a run that finds the "
                           "file resumes from it (same result as an uninterrupted run); removed when the run finishes",
             cxxopts::value<std::string>()->default_value(""))
            ("checkpoint_interval", "Seconds of search time between checkpoints",
             cxxopts::value<double>()->default_value("1800"))
            ("help,h", "Print usage");
    try {
        auto args = options.parse(argc, argv);
        if (args.count("help") > 0) {
            std::cout << options.help() << '\n';
            return 0;
        }
        if (args.count("input") == 0) {
            std::cerr << "error: --input is required\n\n" << options.help() << '\n';
            return 1;
        }

        AmoJumpOptions jump_options;
        jump_options.cap = args["jump_cap"].as<long>();
        jump_options.max_jumps = args["max_jumps"].as<int>();
        if (jump_options.cap < 1 || jump_options.max_jumps < 0) {
            throw std::runtime_error("jump_cap must be >= 1 and max_jumps >= 0");
        }
        const std::string block_ties = lowercase_copy(args["block_ties"].as<std::string>());
        if (block_ties == "current") {
            jump_options.ties = BlockTieRule::Current;
        } else if (block_ties == "index") {
            jump_options.ties = BlockTieRule::Index;
        } else {
            throw std::runtime_error("block_ties must be current or index");
        }
        const std::string graph_type = lowercase_copy(args["graph_type"].as<std::string>());
        if (graph_type != "dag" && graph_type != "cpdag") {
            throw std::runtime_error("graph_type must be dag or cpdag");
        }
        const std::string initial_order_kind = lowercase_copy(args["initial_order"].as<std::string>());
        if (initial_order_kind != "random" && initial_order_kind != "identity") {
            throw std::runtime_error("initial_order must be random or identity");
        }
        const int seed = args["seed"].as<int>();

        // ---- data and scorer
        auto started = std::chrono::high_resolution_clock::now();
        std::cout << "Loading " << args["input"].as<std::string>() << '\n';
        const RowMajorMatrixXd data = load_npy_double_matrix(args["input"].as<std::string>());
        const long n_samples = static_cast<long>(data.rows());
        const int n_variables = static_cast<int>(data.cols());
        std::cout << "Data shape: " << n_samples << " x " << n_variables << '\n';
        const Eigen::MatrixXd data_column_major = data;
        BICScorer scorer(data_column_major, args["alpha"].as<double>());
        std::cout << "Covariance ready in " << std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - started).count() << " seconds\n";

        const std::string batch_kind = lowercase_copy(args["batch_scorer"].as<std::string>());
        std::unique_ptr<OrderBatchScorer> batch_scorer =
                make_batch_scorer(batch_kind, scorer, args["omp_threads"].as<int>(), args["gpu_slots"].as<int>(),
                                  lowercase_copy(args["gpu_smem_cov"].as<std::string>()),
                                  lowercase_copy(args["gpu_ablation"].as<std::string>()));
        int batch_size = args["batch_size"].as<int>();
        if (batch_size < 0) {
            throw std::runtime_error("batch_size must be >= 0");
        }
        if (batch_size == 0) {
            batch_size = batch_scorer->default_chunk_size();
        }
        batch_scorer->reserve_chunk(batch_size);
        jump_options.batch = batch_scorer.get();
        jump_options.n_variables = n_variables;
        jump_options.checkpoint_path = args["checkpoint"].as<std::string>();
        jump_options.checkpoint_interval = args["checkpoint_interval"].as<double>();
        if (jump_options.checkpoint_interval <= 0.0) {
            throw std::runtime_error("checkpoint_interval must be > 0");
        }
        jump_options.batch_size = batch_size;
        std::cout << "Batch scorer: " << batch_scorer->name() << ", chunk " << batch_size << '\n';

        // ---- AMO-jump
        const std::string initial_order_file = args["initial_order_file"].as<std::string>();
        const std::vector<int> start = initial_order_file.empty()
                ? make_initial_order(n_variables, initial_order_kind == "random", static_cast<unsigned>(seed))
                : load_order_file(initial_order_file, n_variables);
        std::cout << "Running AMO-jump\n";
        started = std::chrono::high_resolution_clock::now();
        const AmoJumpResult jump = amo_jump(start, scorer, jump_options);
        // resumed from a checkpoint: the summed search time of the segments (see AmoJumpOptions)
        const double elapsed_secs = jump.segments > 1
                ? jump.runtime_s
                : std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();

        const std::vector<FlatSet> output_graph = graph_type == "cpdag" ? dag_to_cpdag(jump.parents) : jump.parents;
        write_adjacency_matrix(args["output"].as<std::string>(), output_graph);

        std::ofstream stats_file(args["stats"].as<std::string>());
        if (!stats_file) {
            throw std::runtime_error("could not open stats file: " + args["stats"].as<std::string>());
        }
        std::unordered_map<std::string, double> statistics;
        batch_scorer->append_statistics(statistics);
        scorer.append_statistics(statistics);
        stats_file << std::setprecision(16);
        stats_file << "mode, amojump\n";
        stats_file << "graph_type, " << graph_type << '\n';
        stats_file << "n_samples, " << n_samples << '\n';
        stats_file << "n_variables, " << n_variables << '\n';
        write_order(stats_file, "initial_order", jump.start_order);
        write_order(stats_file, "final_order", jump.order);
        stats_file << "initial_order_file, " << initial_order_file << '\n';
        stats_file << "initial_order_kind, " << (initial_order_file.empty() ? initial_order_kind : "file") << '\n';
        stats_file << "seed, " << seed << '\n';
        stats_file << "time, " << elapsed_secs << '\n';
        stats_file << "score, " << jump.score << '\n';
        stats_file << "edges, " << count_edges(jump.parents) << '\n';
        stats_file << "jump_cap, " << jump_options.cap << '\n';
        stats_file << "block_ties, " << block_ties << '\n';
        stats_file << "jump_time, " << jump.runtime_s << '\n';
        stats_file << "pj_jumps, " << jump.jumps << '\n';
        stats_file << "pj_rounds, " << jump.rounds << '\n';
        stats_file << "pj_capped, " << (jump.capped ? 1 : 0) << '\n';
        stats_file << "pj_orders, " << jump.orders_scored << '\n';
        stats_file << "pj_candidates, " << jump.candidates << '\n';
        stats_file << "pj_enum, " << jump.enumerated << '\n';
        stats_file << "pj_base_dev, " << jump.base_dev << '\n';
        stats_file << "pj_start_score, " << jump.start_score << '\n';
        stats_file << "batch_scorer, " << batch_kind << '\n';
        stats_file << "batch_size, " << batch_size << '\n';
        stats_file << "segments, " << jump.segments << '\n';
        stats_file << "gpu_ablation, " << args["gpu_ablation"].as<std::string>() << '\n';
        write_sorted_statistics(stats_file, statistics);

        stats_file.close();
        if (!jump_options.checkpoint_path.empty()) {
            std::remove(jump_options.checkpoint_path.c_str());       // the run is complete
        }
        std::cout << "Done in " << elapsed_secs << " seconds\n";
        std::cout << "Score: " << jump.score << '\n';
        std::cout << "Edges: " << count_edges(jump.parents) << '\n';
        std::cout << "Wrote graph: " << args["output"].as<std::string>() << '\n';
        std::cout << "Wrote stats: " << args["stats"].as<std::string>() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
