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
| `gpu` | CUDA kernels (`gpu/gs_batch.cu`), one task per (candidate, variable), two kernels chosen per chunk: the thread kernel (one thread runs the grow-shrink search of its task) when the chunk has enough tasks to fill the GPU, the warp kernel (one warp per task, the 32 lanes share the candidates of a step) otherwise. Tasks are listed heaviest position first, the kernel is instantiated for the smallest parent-set bound that holds (8 to 64), and the covariance matrix sits in shared memory |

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
| `data_generation/` | ground-truth DAGs (ER, scale-free) and linear-Gaussian samples |
| `environment.yml` | toolchain (pinned Python packages of the generator, CMake, Eigen 3.4, BLAS, CUDA 12.6 nvcc) |
| `slurm/` | SLURM scripts of the experiments (see [Experiments](#experiments)); logs go to `slurm/logs/` |

## Build

Requirements: CMake >= 3.20, a C++23 compiler, Eigen 3.4 (header only), zlib, a BLAS; for the GPU scorer CUDA 12.x
and an NVIDIA GPU (developed on an RTX 6000 Ada); for the data generator Python 3.10 with the pinned numpy, scipy,
networkx and sempler wheels. `environment.yml` provides all of it:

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

## Data

`data_generation/` creates the ground-truth DAGs and samples from them, in the layout and with the generator of the
MEC-Order-Reprojection research repository (a seed reproduces its datasets byte for byte with the pinned wheels of
`environment.yml`):

- `generate_graph.py`: ER DAGs (edge probability `avg_deg / (p - 1)`, random topological order, via `sempler`) and
  scale-free DAGs (Barabasi-Albert with attachment `m`, random topological order), one per seed 1..`n_graphs`.
- `generate_samples.py`: linear-Gaussian data from each DAG: weights `+-U(0.5, 2)`, noise means `N(0, 1)`, noise
  variances `U(0.1, 0.5)` (L1-row-normalized weights if sampling overflows); the global numpy RNG is reset to the
  graph's seed before every dataset. A missing DAG is generated first; existing files are skipped.
- `data_generation.sh`: the settings block (graph type, `P`, `DEG` or `M`, `N_GRAPHS`, `N_SAMPLES`) and the call.

```bash
PYTHONNOUSERSITE=1 bash data_generation/data_generation.sh        # p=50, deg 2/3/5, n 1e3/1e4/1e5, seeds 1..30
PYTHONNOUSERSITE=1 python data_generation/generate_samples.py --graph_type er --p 50 --avg_deg 3 \
      --n_graphs 30 --n_samples 10000                              # one cell directly
```

Layout: `data/graph/ER/var{p}/deg{deg}/ER_var{p}_deg{deg}_{seed}.npy` (and `.csv`) for the DAGs,
`data/samples/ER/var{p}/deg{deg}/n{n}/var{p}_deg{deg}_n{n}_{seed}.npy` for the samples (`n x p` float64);
`data/` is not tracked by git. A sample of `n = 1e7` at `p = 50` is 4 GB.

## Run

The input is an `n x p` float64 `.npy` matrix (samples in rows, C-contiguous), e.g. a file of `data/samples/`.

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
| `--gpu_smem_cov` | auto | keep the covariance matrix in the GPU's shared memory: `auto`, `on`, `off` |
| `--gpu_ablation` | none | experiments only: switch optimizations off, comma separated: `warp_kernel` / `thread_kernel` (always that kernel instead of the per-chunk choice), `natural_order` (tasks ordering by ordering), `fixed_kmax` (parent-set bound 64 for every chunk), `sync` (wait for every chunk, no overlap) |

Long runs: `--checkpoint FILE` saves the search state every `--checkpoint_interval` seconds of search time (default
1800); running the same command again resumes from the file, scoring continues at the next candidate of the
interrupted round, and the result is that of an uninterrupted run. `time` and `jump_time` then add up the search time
of the segments (`segments` in the stats). The file is removed when the run finishes.

Output: `--output` is the adjacency matrix of the final CPDAG (`--graph_type dag` for the DAG), one row per parent,
with a header row of variable indices; an undirected edge appears in both directions. `--stats` is a
`key, value` file: `score`, `edges`, `time`, `jump_time` (search time), `initial_order`, `final_order`, `pj_jumps`
(moves), `pj_rounds`, `pj_candidates` (candidate orderings scored), `pj_orders` (all projections), `pj_enum` (AMO
orderings enumerated), `pj_capped`, `bic_calls` (BIC evaluations on the CPU) and, for the GPU scorer, its timings
(`gpu_kernel_seconds`, `gpu_submit_seconds`, `gpu_wait_seconds`, ...).

## Experiments

The scripts in `slurm/` produce every number of the final report. They use paths relative to the repository root,
so submit them from it (`sbatch slurm/<script>.sh`). The samples are read from `data/samples/ER` (override with
`DATA=...`), the toolchain is taken from the active conda environment (override with `CUDA=...`, `EIGEN=...`,
`CXX=...`), and the `#SBATCH` partition, node and GPU lines must be adapted to the cluster. Results are written to
`outputs/` (not tracked). All runs use p = 50 ER graphs with average degree 2, 3, 5, n = 1e3, 1e4, 1e5 samples,
30 graphs per setting, `--alpha 2.0` and the random seed-42 start.

Order, from a fresh clone (each step needs the outputs of the previous ones; the later scripts compare their final
graphs with the sweep's):

1. `conda env create -f environment.yml && conda activate mec-order-reprojection-gpu`
2. build `core/build_gpu/amojump` as in [Build](#build) (used by step 4 unless the frozen `06a4d3c` binary is present)
3. `bash data_generation/data_generation.sh` (the 270 datasets)
4. `sbatch slurm/p50_sweep.sh`, then the runs that hit the default cap again without it:
   ```bash
   sbatch --array=0-23 --export=ALL,LIST=slurm/lists/nocap_all.txt,SCORER=gpu slurm/p50_nocap.sh
   sbatch --array=0-21 --export=ALL,LIST=slurm/lists/nocap_omp22.txt,SCORER=omp slurm/p50_nocap.sh
   BIN=$PWD/core/build_gpu/amojump sbatch --array=0-1 --export=ALL,LIST=slurm/lists/nocap_omp_long.txt,SCORER=omp,CKPT=1 slurm/p50_nocap.sh
   ```
   (the last two take over two days; with `CKPT=1` a resubmission of the same command resumes them)
5. `sbatch slurm/bench_build.sh`, then `sbatch slurm/bench_omp.sh` and `sbatch slurm/bench_gpu.sh`
6. `sbatch slurm/p50_auto.sh` and `sbatch slurm/p50_thread.sh`

| script | what it runs | binary |
|---|---|---|
| `bench_build.sh` | builds `core/build_bench` and freezes it as `outputs/bench/amojump_bench`; checks that every `--gpu_ablation` switch leaves the result unchanged | builds it |
| `bench_omp.sh` | six heavy instances (0.07-1.4 M candidates each) with 28, 14, 7, 4 OpenMP threads | `amojump_bench` |
| `bench_gpu.sh` | GPU optimization ladder for both kernels (3 repetitions) and the chunk-size sweep | `amojump_bench` |
| `p50_sweep.sh` | the grid with the `gpu` and `omp` (28 threads) scorers, one array task per cell | `amojump_06a4d3c` if present, else `core/build_gpu/amojump` |
| `p50_nocap.sh` | reruns, without an effective cap (`--jump_cap 1e12`), the runs of the sweep that hit the default cap; `LIST=slurm/lists/<file>.txt SCORER=gpu\|omp` | `amojump_06a4d3c` if present, else `core/build_gpu/amojump` |
| `p50_auto.sh` | the grid with the per-chunk kernel choice; builds the current source into `core/build_gpu` | builds it |
| `p50_thread.sh` | the grid with the thread kernel forced on every chunk | `amojump_bench` |

`p50_sweep.sh` and `p50_nocap.sh` use a build of commit `06a4d3c` copied to `outputs/p50_sweep/amojump_06a4d3c` if
it exists (it is not tracked), and otherwise the current build `core/build_gpu/amojump`, which returns the same graphs;
`BIN=...` overrides both. Every script compares
the final CPDAG with a reference and records `same=yes|no` next to the search time in its `results.tsv` / `.tsv`
file under `outputs/`.

Main results (RTX 6000 Ada vs. Xeon Gold 6430): on the six heavy instances the GPU takes 6.9 s against 1,023 s with
28 OpenMP threads; on the 270 grid runs it returns the same graph as the CPU every time and
is on average 3-87x faster than 28 OpenMP threads, depending on the setting (median per run 12x).

