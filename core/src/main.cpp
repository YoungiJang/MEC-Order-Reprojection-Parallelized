#include "AmoJump.h"
#include "BICScorer.h"
#include "BossOrderSearch.h"
#include "cpdag.h"

#include "cnpy.h"
#include "cxxopts.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cctype>
#include <chrono>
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
using RowMajorMatrixXd =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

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
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

bool parse_bool_argument(const std::string& value, const std::string& option_name) {
    const std::string lowered = lowercase_copy(value);
    if (lowered == "1" || lowered == "true" || lowered == "yes" || lowered == "on") {
        return true;
    }
    if (lowered == "0" || lowered == "false" || lowered == "no" || lowered == "off") {
        return false;
    }
    throw std::runtime_error(option_name + " must be true/false, 1/0, yes/no, or on/off");
}

std::string canonical_bool_option(const std::string& token) {
    if (token == "--use_gst") {
        return "--use_gst";
    }
    if (token == "--bic_defer_stats") {
        return "--bic_defer_stats";
    }
    if (token == "--bic_profile_parent_counts") {
        return "--bic_profile_parent_counts";
    }
    if (token == "--score_initial_only") {
        return "--score_initial_only";
    }
    return "";
}

std::vector<std::string> normalize_bool_arguments(int argc, char* argv[]) {
    std::vector<std::string> normalized;
    normalized.reserve(static_cast<std::size_t>(argc));
    if (argc > 0) {
        normalized.emplace_back(argv[0]);
    }
    for (int i = 1; i < argc; ++i) {
        const std::string token = argv[i];
        const std::string canonical = canonical_bool_option(token);
        if (!canonical.empty() && i + 1 < argc && argv[i + 1][0] != '-') {
            normalized.push_back(canonical + "=" + argv[i + 1]);
            ++i;
        } else {
            normalized.push_back(token);
        }
    }
    return normalized;
}

std::vector<int> load_order_file(const std::string& filename, int n_variables) {
    std::ifstream in(filename);
    if (!in) {
        throw std::runtime_error("could not open initial_order_file: " + filename);
    }
    std::vector<int> order;
    std::string line;
    while (std::getline(in, line)) {
        for (char& ch : line) {
            if (ch == ',') {
                ch = ' ';
            }
        }
        std::stringstream ss(line);
        int value;
        while (ss >> value) {
            order.push_back(value);
        }
    }
    if (static_cast<int>(order.size()) != n_variables) {
        throw std::runtime_error("initial_order_file length does not match the number of variables");
    }
    std::vector<int> seen(n_variables, 0);
    for (int value : order) {
        if (value < 0 || value >= n_variables) {
            throw std::runtime_error("initial_order_file contains an out-of-range index");
        }
        if (seen[value]) {
            throw std::runtime_error("initial_order_file contains a duplicate index");
        }
        seen[value] = 1;
    }
    return order;
}

std::vector<std::vector<int>> load_order_rows_file(const std::string& filename,
                                                   int n_variables) {
    std::ifstream in(filename);
    if (!in) {
        throw std::runtime_error("could not open score_orders_file: " + filename);
    }
    std::vector<std::vector<int>> orders;
    std::string line;
    int line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;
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
        if (order.empty()) {
            continue;
        }
        if (static_cast<int>(order.size()) != n_variables) {
            throw std::runtime_error("score_orders_file line " + std::to_string(line_number) +
                                     " has the wrong length");
        }
        std::vector<int> seen(n_variables, 0);
        for (int v : order) {
            if (v < 0 || v >= n_variables) {
                throw std::runtime_error("score_orders_file line " + std::to_string(line_number) +
                                         " has an out-of-range index");
            }
            if (seen[v]) {
                throw std::runtime_error("score_orders_file line " + std::to_string(line_number) +
                                         " has a duplicate index");
            }
            seen[v] = 1;
        }
        orders.push_back(std::move(order));
    }
    if (orders.empty()) {
        throw std::runtime_error("score_orders_file contains no valid orders");
    }
    return orders;
}

int count_edges(const std::vector<FlatSet>& parents) {
    int edges = 0;
    for (const FlatSet& parent_set : parents) {
        edges += static_cast<int>(parent_set.size());
    }
    return edges;
}

void write_adjacency_matrix(const fs::path& output_path,
                            const std::vector<FlatSet>& parents) {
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
            out << (parents[child].contains(parent) ? 1 : 0);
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

void write_sorted_statistics(std::ofstream& out,
                             const std::unordered_map<std::string, double>& statistics) {
    std::vector<std::pair<std::string, double>> items(statistics.begin(), statistics.end());
    std::sort(items.begin(), items.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    for (const auto& [key, value] : items) {
        out << key << ", " << value << '\n';
    }
}

void write_trace_file(const fs::path& trace_path,
                      const std::vector<BossTraceEvent>& trace_events) {
    if (trace_path.empty()) {
        return;
    }
    std::ofstream trace_file(trace_path);
    if (!trace_file) {
        throw std::runtime_error("could not open trace file: " + trace_path.string());
    }
    trace_file << std::setprecision(16);
    trace_file << "time_s,phase,event,score,gain,sweep,variable,accepted,committed\n";
    for (const BossTraceEvent& event : trace_events) {
        trace_file << event.time_s << ','
                   << event.phase << ','
                   << event.event << ','
                   << event.score << ','
                   << event.gain << ','
                   << event.sweep << ','
                   << event.variable << ','
                   << event.accepted << ','
                   << event.committed << '\n';
    }
}

void configure_cache(BICScorer& scorer,
                     const std::string& policy,
                     bool defer_stats,
                     bool profile_parent_counts,
                     int local_cache_reserve) {
    if (local_cache_reserve < 0) {
        throw std::runtime_error("bic_local_cache_reserve must be >= 0");
    }
    scorer.set_defer_statistics(defer_stats);
    scorer.set_collect_parent_count_statistics(profile_parent_counts);
    scorer.reserve_local_cache(static_cast<std::size_t>(local_cache_reserve));

    const std::string lowered = lowercase_copy(policy);
    if (lowered == "readwrite") {
        scorer.set_local_cache_enabled(true);
        scorer.set_shared_cache_policy(true, true);
    } else if (lowered == "local") {
        scorer.set_local_cache_enabled(true);
        scorer.set_shared_cache_policy(false, false);
    } else if (lowered == "readonly") {
        scorer.set_local_cache_enabled(true);
        scorer.set_shared_cache_policy(true, false);
    } else if (lowered == "writeonly") {
        scorer.set_local_cache_enabled(true);
        scorer.set_shared_cache_policy(false, true);
    } else if (lowered == "none" || lowered == "off") {
        scorer.set_local_cache_enabled(false);
        scorer.set_shared_cache_policy(false, false);
    } else {
        throw std::runtime_error("bic_shared_cache must be readwrite, local, readonly, writeonly, or none");
    }
}

int main(int argc, char* argv[]) {
    std::cout << std::setprecision(16);

    cxxopts::Options options("boss", "MEC-Order Reprojection: serial BOSS order search, order projection (grow-shrink) and order scoring");
    options.add_options()
            ("input", "Input data as a C-contiguous float64 .npy matrix",
             cxxopts::value<std::string>())
            ("output", "Output adjacency-matrix file",
             cxxopts::value<std::string>()->default_value("boss-graph.csv"))
            ("stats", "Output key/value statistics file",
             cxxopts::value<std::string>()->default_value("boss-stats.txt"))
            ("graph_type", "Output graph type: dag or cpdag",
             cxxopts::value<std::string>()->default_value("cpdag"))
            ("alpha,a", "BIC penalty multiplier",
             cxxopts::value<double>()->default_value("2.0"))
            ("algorithm", "boss | boss+amojump (BOSS, then AMO-jump from its final order) | amojump (AMO-jump from the "
                          "grow-shrink projection of the initial order, no relocation))",
             cxxopts::value<std::string>()->default_value("boss"))
            ("jump_mode", "AMO-jump acceptance: first (first improving candidate) or best (per-component best, combined)",
             cxxopts::value<std::string>()->default_value("first"))
            ("jump_space", "AMO-jump candidate space: sum (one component at a time, scanned top-down) or product "
                           "(every combination over all components = every DAG of the class)",
             cxxopts::value<std::string>()->default_value("sum"))
            ("jump_cap", "AMO-jump budget per component (sum) or per component and per round (product)",
             cxxopts::value<long>()->default_value("200000"))
            ("max_jumps", "AMO-jump: maximum accepted jumps",
             cxxopts::value<int>()->default_value("1000"))
            ("block_ties", "AMO-jump block order tie-break between ready components: current (earliest in the current "
                           "order) or index (smallest component index)",
             cxxopts::value<std::string>()->default_value("current"))
            ("sweeps", "Maximum serial sweeps; 0 runs to convergence",
             cxxopts::value<int>()->default_value("0"))
            ("seed", "RNG seed for variable visit order",
             cxxopts::value<int>()->default_value("20260525"))
            ("initial_order", "Serial initial order: identity or random",
             cxxopts::value<std::string>()->default_value("identity"))
            ("initial_order_file", "Optional comma/space separated 0-based initial order",
             cxxopts::value<std::string>()->default_value(""))
            ("initial_seed", "Initial-order RNG seed; -1 reuses seed",
             cxxopts::value<int>()->default_value("-1"))
            ("use_gst", "Use the BOSS grow-shrink trace cache",
             cxxopts::value<std::string>()->default_value("true")->implicit_value("true"))
            ("trace", "Optional CSV trace file for the selected run",
             cxxopts::value<std::string>()->default_value(""))
            ("trace_move_stride", "Trace every kth accepted move",
             cxxopts::value<int>()->default_value("1"))
            ("score_initial_only", "Score the initial order without relocation sweeps",
             cxxopts::value<std::string>()->default_value("false")->implicit_value("true"))
            ("score_orders_file", "Score one 0-based order per line and exit",
             cxxopts::value<std::string>()->default_value(""))
            ("order_scores", "CSV output for --score_orders_file",
             cxxopts::value<std::string>()->default_value(""))
            ("bic_shared_cache", "BIC cache policy: readwrite, local, readonly, writeonly, or none",
             cxxopts::value<std::string>()->default_value("none"))
            ("bic_defer_stats", "Defer local-score counters until final stats output",
             cxxopts::value<std::string>()->default_value("false")->implicit_value("true"))
            ("bic_profile_parent_counts", "Collect local-score parent-count histogram",
             cxxopts::value<std::string>()->default_value("false")->implicit_value("true"))
            ("bic_local_cache_reserve", "Reserve local-score cache entries per target",
             cxxopts::value<int>()->default_value("0"))
            ("help,h", "Print usage");
    try {
        const std::vector<std::string> normalized_args = normalize_bool_arguments(argc, argv);
        std::vector<const char*> normalized_argv;
        normalized_argv.reserve(normalized_args.size());
        for (const std::string& arg : normalized_args) {
            normalized_argv.push_back(arg.c_str());
        }
        auto args = options.parse(static_cast<int>(normalized_argv.size()), normalized_argv.data());

        if (args.count("help") > 0) {
            std::cout << options.help() << '\n';
            return 0;
        }
        if (args.count("input") == 0) {
            std::cerr << "error: --input is required\n\n" << options.help() << '\n';
            return 1;
        }

        const std::string algorithm = lowercase_copy(args["algorithm"].as<std::string>());
        if (algorithm != "boss" && algorithm != "boss+amojump" && algorithm != "amojump") {
            throw std::runtime_error("algorithm must be boss, boss+amojump or amojump");
        }
        AmoJumpOptions jump_options;
        const std::string jump_mode = lowercase_copy(args["jump_mode"].as<std::string>());
        if (jump_mode == "first") {
            jump_options.mode = AmoJumpOptions::Mode::First;
        } else if (jump_mode == "best") {
            jump_options.mode = AmoJumpOptions::Mode::Best;
        } else {
            throw std::runtime_error("jump_mode must be first or best");
        }
        const std::string jump_space = lowercase_copy(args["jump_space"].as<std::string>());
        if (jump_space == "sum") {
            jump_options.space = AmoJumpOptions::Space::Sum;
        } else if (jump_space == "product") {
            jump_options.space = AmoJumpOptions::Space::Product;
        } else {
            throw std::runtime_error("jump_space must be sum or product");
        }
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

        const bool use_gst = parse_bool_argument(args["use_gst"].as<std::string>(), "use_gst");
        const bool score_initial_only =
                parse_bool_argument(args["score_initial_only"].as<std::string>(),
                                    "score_initial_only");
        const bool bic_defer_stats =
                parse_bool_argument(args["bic_defer_stats"].as<std::string>(),
                                    "bic_defer_stats");
        const bool bic_profile_parent_counts =
                parse_bool_argument(args["bic_profile_parent_counts"].as<std::string>(),
                                    "bic_profile_parent_counts");

        auto started = std::chrono::high_resolution_clock::now();
        long long n_samples = 0;
        int n_variables = 0;
        RowMajorMatrixXd data;
        std::unique_ptr<BICScorer> scorer_owner;
        std::cout << "Loading " << args["input"].as<std::string>() << '\n';
        data = load_npy_double_matrix(args["input"].as<std::string>());
        n_samples = static_cast<long long>(data.rows());
        n_variables = static_cast<int>(data.cols());
        std::cout << "Data shape: " << n_samples << " x " << n_variables << '\n';
        scorer_owner = std::make_unique<BICScorer>(data, args["alpha"].as<double>());
        data.resize(0, 0);
        BICScorer &scorer = *scorer_owner;
        configure_cache(scorer,
                        args["bic_shared_cache"].as<std::string>(),
                        bic_defer_stats,
                        bic_profile_parent_counts,
                        args["bic_local_cache_reserve"].as<int>());
        std::cout << "Covariance ready in " << measure_time(started) << " seconds\n";

        BossOrderOptions boss_options;
        boss_options.serial_max_sweeps = args["sweeps"].as<int>();
        boss_options.boss_use_gst = use_gst;
        boss_options.seed = static_cast<unsigned>(args["seed"].as<int>());
        boss_options.trace_enabled = !args["trace"].as<std::string>().empty();
        boss_options.trace_move_stride = args["trace_move_stride"].as<int>();
        boss_options.trace_phase = "serial";
        if (boss_options.serial_max_sweeps < 0) {
            throw std::runtime_error("sweeps must be >= 0");
        }
        if (boss_options.trace_move_stride < 1) {
            throw std::runtime_error("trace_move_stride must be >= 1");
        }

        const std::string initial_order = lowercase_copy(args["initial_order"].as<std::string>());
        if (initial_order == "identity") {
            boss_options.random_initial_order = false;
        } else if (initial_order == "random") {
            boss_options.random_initial_order = true;
        } else {
            throw std::runtime_error("initial_order must be identity or random");
        }
        const int initial_seed_arg = args["initial_seed"].as<int>();
        if (initial_seed_arg < -1) {
            throw std::runtime_error("initial_seed must be >= -1");
        }
        boss_options.initial_order_seed =
                static_cast<unsigned>(initial_seed_arg >= 0 ? initial_seed_arg
                                                            : args["seed"].as<int>());

        const std::string initial_order_file = args["initial_order_file"].as<std::string>();
        std::vector<int> explicit_initial_order;
        const std::vector<int>* explicit_initial_order_ptr = nullptr;
        if (!initial_order_file.empty()) {
            explicit_initial_order = load_order_file(initial_order_file, n_variables);
            explicit_initial_order_ptr = &explicit_initial_order;
        }

        BossOrderSearch boss_search(n_variables, &scorer);

        const std::string score_orders_file = args["score_orders_file"].as<std::string>();
        if (!score_orders_file.empty()) {
            const std::string order_scores_file = args["order_scores"].as<std::string>();
            if (order_scores_file.empty()) {
                throw std::runtime_error("order_scores is required when score_orders_file is set");
            }
            const std::vector<std::vector<int>> orders =
                    load_order_rows_file(score_orders_file, n_variables);
            std::unordered_map<std::string, double> batch_statistics;
            started = std::chrono::high_resolution_clock::now();
            const std::vector<double> scores =
                    boss_search.score_orders(boss_options, orders, &batch_statistics);
            const double elapsed_secs = measure_time(started);
            scorer.flush_statistics();

            std::ofstream scores_file(order_scores_file);
            if (!scores_file) {
                throw std::runtime_error("could not open order_scores: " + order_scores_file);
            }
            scores_file << std::setprecision(16);
            scores_file << "index,score\n";
            double best_score = scores[0];
            int best_index = 0;
            double score_sum = 0.0;
            for (std::size_t i = 0; i < scores.size(); ++i) {
                scores_file << i << ',' << scores[i] << '\n';
                score_sum += scores[i];
                if (scores[i] > best_score) {
                    best_score = scores[i];
                    best_index = static_cast<int>(i);
                }
            }

            std::ofstream stats_file(args["stats"].as<std::string>());
            if (!stats_file) {
                throw std::runtime_error("could not open stats file: " +
                                         args["stats"].as<std::string>());
            }
            stats_file << std::setprecision(16);
            stats_file << "mode, score_orders\n";
            stats_file << "n_samples, " << n_samples << '\n';
            stats_file << "n_variables, " << n_variables << '\n';
            stats_file << "score_orders_file, " << score_orders_file << '\n';
            stats_file << "order_scores, " << order_scores_file << '\n';
            stats_file << "score_orders_count, " << scores.size() << '\n';
            stats_file << "score_orders_best_index, " << best_index << '\n';
            stats_file << "time, " << elapsed_secs << '\n';
            stats_file << "score, " << best_score << '\n';
            stats_file << "score_orders_mean_score, "
                       << (score_sum / static_cast<double>(scores.size())) << '\n';
            write_sorted_statistics(stats_file, batch_statistics);
            write_sorted_statistics(stats_file, scorer.statistics);
            std::cout << "Scored " << scores.size() << " orders in " << elapsed_secs
                      << " seconds\n";
            return 0;
        }

        if (score_initial_only && algorithm != "boss") {
            throw std::runtime_error("score_initial_only applies to --algorithm boss only");
        }
        BossOrderResult result;
        AmoJumpResult jump;
        double boss_secs = 0.0;
        started = std::chrono::high_resolution_clock::now();
        if (algorithm != "amojump") {
            std::cout << "Running serial BOSS\n";
            if (score_initial_only) {
                result = boss_search.score_order(boss_options, explicit_initial_order_ptr);
            } else {
                result = boss_search.run_serial(boss_options, explicit_initial_order_ptr);
            }
            boss_secs = measure_time(started);
        }
        if (algorithm != "boss") {
            std::cout << "Running AMO-jump (" << jump_space << ", " << jump_mode << ")\n";
            const std::vector<int>* jump_start =
                    algorithm == "boss+amojump" ? &result.order : explicit_initial_order_ptr;
            jump = amo_jump(boss_search, boss_options, jump_start, jump_options);
            if (algorithm == "amojump") {
                result.initial_order = jump.start_order;
            }
            result.order = jump.order;
            result.parents = jump.parents;
            result.score = jump.score;
        }
        const double elapsed_secs = measure_time(started);
        scorer.flush_statistics();

        const std::vector<FlatSet> output_graph =
                graph_type == "cpdag" ? dag_to_cpdag(result.parents) : result.parents;
        write_adjacency_matrix(args["output"].as<std::string>(), output_graph);
        write_trace_file(args["trace"].as<std::string>(), result.trace_events);

        std::ofstream stats_file(args["stats"].as<std::string>());
        if (!stats_file) {
            throw std::runtime_error("could not open stats file: " +
                                     args["stats"].as<std::string>());
        }
        stats_file << std::setprecision(16);
        stats_file << "mode, serial\n";
        stats_file << "algorithm, " << algorithm << '\n';
        stats_file << "graph_type, " << graph_type << '\n';
        stats_file << "n_samples, " << n_samples << '\n';
        stats_file << "n_variables, " << n_variables << '\n';
        write_order(stats_file, "initial_order", result.initial_order);
        write_order(stats_file, "final_order", result.order);
        stats_file << "initial_order_file, " << initial_order_file << '\n';
        stats_file << "initial_seed, " << boss_options.initial_order_seed << '\n';
        stats_file << "seed, " << boss_options.seed << '\n';
        stats_file << "time, " << elapsed_secs << '\n';
        stats_file << "score, " << result.score << '\n';
        stats_file << "edges, " << count_edges(result.parents) << '\n';
        if (algorithm == "boss+amojump" || algorithm == "amojump") {
            stats_file << "jump_mode, " << jump_mode << '\n';
            stats_file << "jump_space, " << jump_space << '\n';
            stats_file << "jump_cap, " << jump_options.cap << '\n';
            stats_file << "block_ties, " << block_ties << '\n';
            stats_file << "jump_time, " << jump.runtime_s << '\n';
            stats_file << "pj_jumps, " << jump.jumps << '\n';
            stats_file << "pj_rounds, " << jump.rounds << '\n';
            stats_file << "pj_capped, " << (jump.capped ? 1 : 0) << '\n';
            stats_file << "pj_orders, " << jump.orders_scored << '\n';
            stats_file << "pj_enum, " << jump.enumerated << '\n';
            stats_file << "pj_base_dev, " << jump.base_dev << '\n';
            stats_file << "pj_start_score, " << jump.start_score << '\n';
        }
        if (algorithm == "boss+amojump") {
            stats_file << "boss_time, " << boss_secs << '\n';
            stats_file << "boss_score, " << jump.start_score << '\n';
        }
        write_sorted_statistics(stats_file, result.statistics);
        write_sorted_statistics(stats_file, scorer.statistics);

        std::cout << "Done in " << elapsed_secs << " seconds\n";
        std::cout << "Score: " << result.score << '\n';
        std::cout << "Edges: " << count_edges(result.parents) << '\n';
        std::cout << "Wrote graph: " << args["output"].as<std::string>() << '\n';
        std::cout << "Wrote stats: " << args["stats"].as<std::string>() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
