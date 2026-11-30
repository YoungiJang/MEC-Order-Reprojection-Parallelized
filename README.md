# MEC-Order-Reprojection-Parallelized

Course project (Computing for Data Science 2, Fall 2026): parallel scoring of the candidate orderings of AMO-jump,
the MEC-order reprojection search of our causal-discovery paper, on CPU threads (OpenMP) and on the GPU (CUDA).

## The search

AMO-jump learns a DAG from observational data by moving between Markov equivalence classes (MECs):

1. **Start.** A uniformly random ordering of the variables (`--seed`, default 42) is projected to a DAG.
2. **Projection.** Every variable selects its parents among its predecessors in the ordering by a greedy
   grow-shrink search on the BIC score: grow adds the predecessor that raises the local score most while the score
   strictly increases, shrink then removes the parent whose removal raises it most while the score strictly
   increases (ties: the smaller variable index). The score of the DAG is the sum of the local scores.
3. **Round.** The current DAG is turned into its CPDAG and split into chain components, laid out as blocks in
   topological order (the base ordering). MCS-ENUM enumerates the AMO orderings of every component; one AMO
   ordering per component, i.e. every element of their product, gives one candidate ordering, and the candidates
   are exactly one per DAG of the current MEC. Every candidate is projected and scored.
4. **Move.** If the best candidate's score exceeds the current score (by more than 1e-2), the search moves to its
   DAG and starts the next round; otherwise it stops and writes the CPDAG of the current DAG.

Projections reproduce the research implementation exactly: every projected ordering gets freshly built
grow-shrink trees, and every BIC local score is computed on demand (no score cache). The final graph and even the
number of BIC evaluations are identical to the research repository's
`--algorithm amojump --jump_space product --jump_mode best`.

## What is parallel

The projections of a round are independent. The search (CPDAG, components, enumeration, acceptance) runs on one CPU
thread; the candidates are collected into chunks and handed to a batch scorer, `--batch_scorer`:

| scorer | how a chunk is scored |
|---|---|
| `cpu` (default) | one thread, candidate after candidate: the research implementation's speed |
| `omp` | the same projection, the candidates of a chunk spread over OpenMP threads |
| `gpu` | CUDA kernel (`gpu/gs_batch.cu`): one warp per (candidate, variable); the 32 lanes evaluate the candidate parents of a grow step (or the removals of a shrink step) in parallel and a shuffle reduction picks the best; the Cholesky factor of the current parent set is built once per step in shared memory and shared by all lanes |

The result does not depend on the scorer, only the time does. With `gpu`, chunks are copied to pinned memory and
scored on separate CUDA streams, so the CPU enumerates the next chunk while the previous one is scored.

## Layout

| path | content |
|---|---|
| `core/src/main.cpp` | command line, data loading, output |
| `core/src/AmoJump.*` | the rounds: CPDAG, chain components, product of AMO orderings, chunked scoring, move |
| `core/src/AmoEnum.*` | MCS-ENUM: enumeration of the AMO orderings of a chordal component |
| `core/src/ChainComponents.*`, `core/src/cpdag.*` | chain components and block order; DAG to CPDAG |
| `core/src/GrowShrinkTree.*` | the grow-shrink projection of an ordering; the random initial ordering |
| `core/src/BICScorer.*`, `core/src/Scorer.h` | the BIC local score |
| `core/src/OrderBatchScorer.*` | the `cpu`, `omp` and `gpu` batch scorers |
| `gpu/gs_batch.*` | the CUDA batch scorer |
| `core/third_party/` | cnpy (`.npy` reader), cxxopts (command line) |
| `environment.yml` | toolchain (CMake, Eigen 3.4, BLAS, CUDA 12.6 nvcc, numpy) |

## Build

Requirements: CMake >= 3.20, a C++23 compiler, Eigen 3.4 (header only), zlib, a BLAS; for the GPU scorer CUDA 12.x
and an NVIDIA GPU (developed on an RTX 6000 Ada). `environment.yml` provides all of it:

```bash
PYTHONNOUSERSITE=1 conda env create -f environment.yml && conda activate mec-order-reprojection-gpu

# with the GPU scorer (CMAKE_CUDA_ARCHITECTURES defaults to 89, RTX 6000 Ada)
cmake -S core -B core/build_gpu -DCMAKE_BUILD_TYPE=Release -DEIGEN3_INCLUDE_DIR=$CONDA_PREFIX/include/eigen3 \
      -DMEC_GPU=ON -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc
cmake --build core/build_gpu -j

# CPU only (cpu and omp scorers)
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release -DEIGEN3_INCLUDE_DIR=$CONDA_PREFIX/include/eigen3
cmake --build core/build -j
```

`-DMEC_OPENMP=OFF` drops the `omp` scorer. nvcc 12.6 accepts GCC up to 13 as host compiler, and its headers clash
with the math declarations of glibc 2.41 or newer; on such a system compile the `.cu` file with the conda
environment's GCC (it brings its own sysroot) and keep a GCC 13 for the C++ sources:

```bash
cmake -S core -B core/build_gpu ... -DCMAKE_CXX_COMPILER=g++-13 \
      -DCMAKE_CUDA_HOST_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
```

## Run

The input is an `n x p` float64 `.npy` matrix (samples in rows, C-contiguous).

```bash
./core/build_gpu/amojump --input data.npy --output graph.csv --stats stats.txt                       # one CPU thread
./core/build_gpu/amojump --input data.npy --batch_scorer omp --omp_threads 32 --output graph.csv --stats stats.txt
./core/build_gpu/amojump --input data.npy --batch_scorer gpu --output graph.csv --stats stats.txt
./core/build_gpu/amojump --input data.npy --seed 7 --batch_scorer gpu --output graph.csv --stats stats.txt   # another start
```

Options that change the result:

| option | default | meaning |
|---|---|---|
| `--seed` | 42 | seed of the random initial ordering (`std::mt19937` + `std::shuffle`) |
| `--initial_order` | random | `identity` starts from the data's column order |
| `--initial_order_file` | none | start from a given 0-based ordering (comma or space separated) |
| `--jump_cap` | 2000000 | at most this many AMO orderings per component and candidates per round; a truncated round is reported as `pj_capped` |
| `--max_jumps` | 100000 | maximum number of moves |
| `--block_ties` | current | order of components that are ready at the same time in the base ordering: `current` (the one whose earliest variable comes first in the current ordering) or `index` (the smallest component index) |
| `--alpha` | 2.0 | BIC penalty multiplier |

Options that change only the time:

| option | default | meaning |
|---|---|---|
| `--batch_scorer` | cpu | `cpu`, `omp` or `gpu` (see above) |
| `--batch_size` | 0 = automatic | candidates per chunk: 1 for `cpu`, 16 x threads for `omp`, 8192 for `gpu` (larger chunks amortize the fixed cost of a GPU launch and copy) |
| `--omp_threads` | 0 = OpenMP default | threads of the `omp` scorer |
| `--gpu_slots` | 2 | chunks in flight on separate CUDA streams |
| `--gpu_smem_cov` | auto | keep the covariance matrix in the GPU's shared memory: `auto` (when it still leaves room for enough warps per block), `on`, `off` |

Output: `--output` is the adjacency matrix of the final CPDAG (`--graph_type dag` for the DAG), one row per parent,
with a header row of variable indices; an undirected edge appears in both directions. `--stats` is a
`key, value` file: `score`, `edges`, `time`, `jump_time` (search time), `initial_order`, `final_order`, `pj_jumps`
(moves), `pj_rounds`, `pj_candidates` (candidate orderings scored), `pj_orders` (all projections), `pj_enum` (AMO
orderings enumerated), `pj_capped`, `bic_calls` (BIC evaluations on the CPU) and, for the GPU scorer, its timings
(`gpu_kernel_seconds`, `gpu_submit_seconds`, `gpu_wait_seconds`, ...).
