#!/usr/bin/env python3
"""
Sample linear-Gaussian data for the MEC-Order Reprojection experiments (generation + CLI, one file).

For each (graph, sample size): the ground-truth DAG is loaded from --graph_dir if it exists,
otherwise it is generated (via generate_graph) and saved there first; then a dataset is
sampled and saved under --out, mirroring the graph layout. Existing datasets are skipped
(use --overwrite to regenerate).

Reproducibility (complete + order-independent): sempler's sampler routes through the GLOBAL
numpy RNG (NormalDistribution.sample does `np.random.seed(...)` then `np.random.multivariate_normal`),
so a local RNG cannot isolate it. Instead each dataset is fixed by resetting
`np.random.seed(graph_seed)` before drawing weights/noise AND sampling. This fixes everything
from that seed regardless of global state or processing order, and reproduces the paper's /
best-of-2 motivation data (which used the same per-seed reset).

Model (linear-Gaussian, the paper's setting):
    weights w ~ (+/-1)*U(0.5, 2)  [strong],  noise means ~ N(0, 1),  noise var ~ U(0.1, 0.5)  [small]
    -> near-singular covariance (the "hard" regime). On overflow, falls back to an
    L1-row-normalized weight matrix (per-node outgoing |weights| sum to 0.9).

Layout:
    graphs:  <graph_dir>/<TYPE>/var{p}/<density>/{graph_stem}.npy  (and .csv)
    data:    <out>/<TYPE>/var{p}/<density>/n{n}/var{p}_<density>_n{n}_{seed}.npy
             (shape n x p, float64, C-contiguous), e.g.
             data/samples/Scale-Free/var50/m4/n10000/var50_m4_n10000_3.npy

Run (env active):
    python data_generation/generate_samples.py --graph_type er \
        --p 100 --avg_deg 5 --n_graphs 30 --n_samples 10000

Derived from the paper authors' code, which builds on
`sempler` (Juan L. Gamella, https://github.com/juangamella/sempler).
"""
import argparse
import os
import warnings

import numpy as np
import sempler

from generate_graph import make_er_dag, make_scale_free_dag, save_graph


def make_l1_row_normalized_W(G, row_sum_target=0.9):
    """Fallback weights when the strong-weight sampling overflows: L1-normalize each
    row so a node's outgoing |weights| sum to `row_sum_target`."""
    W = G * np.random.choice([-1, 1], size=G.shape) * np.random.uniform(0.5, 2.0, size=G.shape)
    np.fill_diagonal(W, 0)
    row_sums = np.maximum(np.sum(np.abs(W), axis=1, keepdims=True), 1e-8)
    return W / row_sums * row_sum_target


def sample_linear_gaussian(G, n, seed):
    """Return an (n, p) float64 dataset sampled from DAG adjacency `G` (G[i,j]!=0 => i->j).

    Fully reproducible from `seed`: np.random.seed(seed) fixes the global RNG, which drives
    both the weight/noise draws and sempler's Gaussian sampling.
    """
    np.random.seed(seed)
    try:
        # Convert warnings to exceptions to catch overflow from the strong weights.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=RuntimeWarning)
            W = G * np.random.choice([-1, 1], size=G.shape) * np.random.uniform(0.5, 2, G.shape)
            nm = np.random.normal(0, 1, size=G.shape[0])
            nv = np.random.uniform(0.1, 0.5, size=G.shape[0])
            data = sempler.LGANM(W, nm, nv).sample(n=n, do_interventions={})
    except Exception as e:
        print(f"    [overflow -> L1-normalized W: {e}]", flush=True)
        W = make_l1_row_normalized_W(G)
        nm = np.random.normal(0, 1, size=G.shape[0])
        nv = np.random.uniform(0.1, 0.5, size=G.shape[0])
        data = sempler.LGANM(W, nm, nv).sample(n=n, do_interventions={})
    return np.ascontiguousarray(np.asarray(data, dtype=np.float64))


def parse_args():
    ap = argparse.ArgumentParser(description="Sample linear-Gaussian data from (or into) saved DAGs.")
    ap.add_argument("--graph_type", choices=["er", "scale-free"], default="er",
                    help="graph family")
    ap.add_argument("--p", type=int, nargs="+", default=[100],
                    help="number(s) of variables")
    ap.add_argument("--avg_deg", type=float, nargs="+", default=[5.0],
                    help="[er] expected degree(s)")
    ap.add_argument("--m", type=int, nargs="+", default=[4],
                    help="[scale-free] BA attachment parameter(s)")
    ap.add_argument("--n_graphs", type=int, default=30,
                    help="number of graph seeds (seed = 1..n_graphs)")
    ap.add_argument("--n_samples", type=int, nargs="+", default=[10000],
                    help="sample size(s) to draw per graph")
    ap.add_argument("--graph_dir", default="data/graph",
                    help="base directory of the ground-truth graphs (read, or created if missing)")
    ap.add_argument("--out", default="data/samples",
                    help="base output dir for datasets (type/var/density subfolders created under it)")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate datasets even if their files already exist (default: skip)")
    return ap.parse_args()


def _iter_cells(args):
    """Yield (graph_subdir, data_subdir_base, graph_stem, sample_prefix, seed, maker) per cell.

    - graph_subdir / graph_stem: where the ground-truth DAG lives, e.g.
      data/graph/ER/var100/deg5.0 + ER_var100_deg5.0_3
    - data_subdir_base + sample_prefix: the dataset goes to <base>/n{n}/{prefix}_n{n}_{seed}, e.g.
      data/samples/ER/var100/deg5.0/n10000/var100_deg5.0_n10000_3
    - maker() builds the 0/1 adjacency for that cell (used only if the graph is missing).
    """
    if args.graph_type == "er":
        for p in args.p:
            for deg in args.avg_deg:
                rel = os.path.join("ER", f"var{p}", f"deg{deg}")
                for g in range(1, args.n_graphs + 1):
                    yield (os.path.join(args.graph_dir, rel), os.path.join(args.out, rel),
                           f"ER_var{p}_deg{deg}_{g}", f"var{p}_deg{deg}", g,
                           (lambda p=p, deg=deg, g=g: make_er_dag(p, deg, g)))
    else:  # scale-free
        for p in args.p:
            for m in args.m:
                rel = os.path.join("Scale-Free", f"var{p}", f"m{m}")
                for g in range(1, args.n_graphs + 1):
                    yield (os.path.join(args.graph_dir, rel), os.path.join(args.out, rel),
                           f"Scale-Free_var{p}_m{m}_{g}", f"var{p}_m{m}", g,
                           (lambda p=p, m=m, g=g: make_scale_free_dag(p, m, g)))


def load_or_make_graph(gsub, stem, maker):
    """Return (adjacency, made): load the graph if present, else generate + save it."""
    gpath = os.path.join(gsub, stem + ".npy")
    if os.path.exists(gpath):
        return np.load(gpath), False
    A = maker()
    save_graph(A, gsub, stem)   # writes {stem}.npy and {stem}.csv
    return A, True


def main():
    args = parse_args()
    print(f"Sampling {args.graph_type} data: p={args.p}, "
          f"{'deg=' + str(args.avg_deg) if args.graph_type == 'er' else 'm=' + str(args.m)}, "
          f"seeds=1..{args.n_graphs}, n_samples={args.n_samples}\n"
          f"  graphs <- {args.graph_dir}   data -> {args.out}", flush=True)

    wrote = skipped = graphs_made = 0
    for gsub, dsub_base, graph_stem, sample_prefix, seed, maker in _iter_cells(args):
        G, made = load_or_make_graph(gsub, graph_stem, maker)
        graphs_made += int(made)
        for n in args.n_samples:
            dsub = os.path.join(dsub_base, f"n{n}")
            dstem = f"{sample_prefix}_n{n}_{seed}"
            dpath = os.path.join(dsub, dstem + ".npy")
            if not args.overwrite and os.path.exists(dpath):
                skipped += 1
                print(f"[skip] {dstem} (exists)", flush=True)
                continue
            data = sample_linear_gaussian(G, n, seed=seed)
            os.makedirs(dsub, exist_ok=True)
            np.save(dpath, data)
            wrote += 1
            tag = " (graph created)" if made else ""
            print(f"[{graph_stem}  n={n}]{tag} {data.shape} -> {dstem}", flush=True)

    extra = f", graphs created {graphs_made}" if graphs_made else ""
    print(f"Done: wrote {wrote}, skipped {skipped}{extra}.", flush=True)


if __name__ == "__main__":
    main()
