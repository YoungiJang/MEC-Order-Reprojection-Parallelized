# MEC-Order-Reprojection-Parallelized

Course project (Computing for Data Science 2, Fall 2026): a CUDA batch scorer for orderings in score-based
causal discovery, plugged into the AMO-jump search of the MEC-Order Reprojection C++ core.

Layout
- `core/`        snapshot of the MEC-Order Reprojection C++ core restricted to what the project needs: serial BOSS,
                 BOSS + AMO-jump and AMO-jump alone, with all four AMO-jump modes (--jump_space sum|product x
                 --jump_mode first|best). The FLOP_ILS algorithm of the research repository is deliberately left out.
                 Snapshot of github.com/YoungiJang/MEC-Order-Reprojection (commit 243ad03, 2026-11-06).
- `gpu/`         CUDA implementation of the batch ordering scorer (to be written)
- `prototype/`   CuPy prototype kernel and the feasibility numbers it produced (kept local for now, not in this repository)
- `bench/`       workloads, baselines (single-thread and OpenMP CPU), timing and equivalence scripts
- `docs/`        proposal, slides, report (kept local for now, not in this repository)
