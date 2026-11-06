#pragma once

#include "BossOrderSearch.h"
#include "ChainComponents.h"

#include <vector>

// AMO-jump: local search over the DAGs of the current Markov equivalence class. Each round decomposes the
// current CPDAG into chain components and lays the components out in topological block order (the "base"
// ordering, each block in the current ordering). Candidates are orderings in which blocks are replaced by
// MCS-ENUM orderings of their AMOs; a candidate is grow-shrunk as a whole (fresh grow-shrink trees, no reuse
// across candidates) and accepted when its score beats the current score. The search then restarts on the
// new CPDAG and stops when a round finds no improvement.
//
// Candidate space:
//   Sum     - one block changes at a time, every other block fixed at the base; blocks are scanned from the
//             first block downwards (sum over components of their AMO counts).
//   Product - every combination of AMO choices over all non-trivial blocks, i.e. every DAG of the current
//             equivalence class, enumerated in mixed-radix order with the first block as the slowest index
//             (product over components of their AMO counts).
// Acceptance:
//   First   - the first candidate that improves is accepted and the round ends.
//   Best    - Sum: per block the best candidate; all improving blocks are combined into one candidate and
//             accepted if it improves. Product: the best combination, accepted if it improves.
struct AmoJumpOptions {
    enum class Mode { First, Best };
    enum class Space { Sum, Product };
    Mode mode = Mode::First;
    Space space = Space::Sum;
    long cap = 200000;              // budget. Sum: per block (First = orderings tried per scan, then the block is
                                    // skipped this round; Best = enumeration limit, a block with more AMOs is
                                    // skipped). Product: per block enumeration limit AND combinations tried per
                                    // round (Best takes the best of the first `cap` combinations).
    int max_jumps = 1000;           // cap on accepted jumps / rounds
    BlockTieRule ties = BlockTieRule::Current;
};

struct AmoJumpResult {
    std::vector<int> start_order;
    std::vector<int> order;
    std::vector<FlatSet> parents;
    double start_score = 0.0;
    double score = 0.0;
    int jumps = 0;
    int rounds = 0;
    bool capped = false;
    long orders_scored = 0;         // grow-shrink projections of candidate / base / combined orderings
    long enumerated = 0;            // AMO orderings generated
    double base_dev = 0.0;          // max |score(base) - current score| over rounds (re-linearisation effect)
    double runtime_s = 0.0;
};

// Score-improvement tolerance in BIC units. Floating-point noise between two scorings of the same DAG stays far
// below 1e-6 for any realistic sample size, while a genuine change of one edge moves the score by multiples of
// 0.5 * log(n) * alpha; 1e-2 therefore rejects noise only. Deliberately not a user option.
constexpr double kJumpTolerance = 1e-2;

// start == nullptr: the initial order from boss_options (identity / seeded random).
AmoJumpResult amo_jump(BossOrderSearch& search,
                       const BossOrderOptions& boss_options,
                       const std::vector<int>* start,
                       const AmoJumpOptions& opts);
