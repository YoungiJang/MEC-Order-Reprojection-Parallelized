#!/usr/bin/env python3
"""
Random graph structures for the MEC-Order Reprojection experiments (generation + CLI, one file).

Two graph types are supported, each returning a 0/1 adjacency `G` with
`G[i, j] = 1` meaning `i -> j`. Weights are assigned later, at data-generation time.

  - Erdős–Rényi (ER):        make_er_dag(p, avg_deg, seed)
      Fully determined by (p, avg_deg, seed). Edge prob avg_deg/(p-1), oriented by a
      random topological order (both handled by sempler's dag_avg_deg).

  - Scale-free (Barabási–Albert):  make_scale_free_dag(p, m, seed)
      A BA undirected graph (each new node attaches to m existing nodes) oriented by a
      random topological order. Larger m => denser. This matches the paper's scale-free
      setting (m=4 main; m in {2,6} for other densities).

Output layout (under --out, default data/graph), classified type -> #variables -> density:
    ER/var{p}/deg{deg}/ER_var{p}_deg{deg}_{seed}.npy   (and .csv)
    Scale-Free/var{p}/m{m}/Scale-Free_var{p}_m{m}_{seed}.npy   (and .csv)

Graphs whose files already exist are skipped (use --overwrite to regenerate).
Data generation is a separate file; this one only builds/saves ground-truth structures.

Run (env active):
    python data_generation/generate_graph.py --graph_type er         --p 100 --avg_deg 5 --n_graphs 30
    python data_generation/generate_graph.py --graph_type scale-free --p 50  --m 4       --n_graphs 30

Derived from the paper authors' setup, built on
`sempler` (Juan L. Gamella, https://github.com/juangamella/sempler) and networkx.
"""
import argparse
import os

import numpy as np
import networkx as nx
from sempler.generators import dag_avg_deg


def make_er_dag(p, avg_deg, seed):
    """Return a random ER DAG as a 0/1 adjacency matrix (G[i, j] = 1 => i -> j).

    The expected degree is ~ `avg_deg`; the structure is deterministic given `seed`.
    """
    G = dag_avg_deg(p, avg_deg, 1, 1, random_state=seed)
    return (np.asarray(G) != 0).astype(int)


def make_scale_free_dag(p, m, seed):
    """Return a random scale-free (Barabási–Albert) DAG as a 0/1 adjacency.

    An undirected BA graph (attachment parameter `m`) is oriented by a random topological
    order so the result is acyclic. Deterministic given (p, m, seed).

    Note: the orientation order is seeded by `seed` (the reference `create_scale_free.py`
    used the unseeded global RNG for this shuffle); seeding makes each graph reproducible
    from (p, m, seed) alone, consistent with make_er_dag.
    """
    g_und = nx.barabasi_albert_graph(p, m, seed=seed)
    order = np.random.default_rng(seed).permutation(p)   # random topological order
    pos = {node: i for i, node in enumerate(order)}
    A = np.zeros((p, p), dtype=int)
    for u, v in g_und.edges():
        if pos[u] < pos[v]:
            A[u, v] = 1
        else:
            A[v, u] = 1
    return A


def _exists(out_dir, stem):
    """True if both {stem}.npy and {stem}.csv already exist under out_dir."""
    return (os.path.exists(os.path.join(out_dir, stem + ".npy")) and
            os.path.exists(os.path.join(out_dir, stem + ".csv")))


def save_graph(A, out_dir, stem):
    """Save adjacency `A` as {stem}.npy and {stem}.csv under `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, stem + ".npy"), A)
    header = ",".join(f"X{i}" for i in range(A.shape[0]))
    np.savetxt(os.path.join(out_dir, stem + ".csv"), A,
               delimiter=",", fmt="%d", header=header, comments="")


def parse_args():
    ap = argparse.ArgumentParser(description="Generate ground-truth DAG structures.")
    ap.add_argument("--graph_type", choices=["er", "scale-free"], default="er",
                    help="graph family to generate")
    ap.add_argument("--p", type=int, nargs="+", default=[20],
                    help="number(s) of variables")
    ap.add_argument("--avg_deg", type=float, nargs="+", default=[2.0],
                    help="[er] expected degree(s)")
    ap.add_argument("--m", type=int, nargs="+", default=[4],
                    help="[scale-free] BA attachment parameter(s)")
    ap.add_argument("--n_graphs", type=int, default=30,
                    help="number of graph seeds (seed = 1..n_graphs)")
    ap.add_argument("--out", default="data/graph",
                    help="base output dir (type/var/density subfolders are created under it)")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate graphs even if their files already exist (default: skip)")
    return ap.parse_args()


def main():
    args = parse_args()
    wrote = skipped = 0

    if args.graph_type == "er":
        print(f"Generating ER DAGs: p={args.p}, avg_deg={args.avg_deg}, "
              f"graphs=1..{args.n_graphs} -> {args.out}/ER", flush=True)
        for p in args.p:
            for avg_deg in args.avg_deg:
                sub = os.path.join(args.out, "ER", f"var{p}", f"deg{avg_deg}")
                for g in range(1, args.n_graphs + 1):
                    stem = f"ER_var{p}_deg{avg_deg}_{g}"
                    if not args.overwrite and _exists(sub, stem):
                        skipped += 1
                        print(f"[skip] {stem} (exists)", flush=True)
                        continue
                    A = make_er_dag(p, avg_deg, seed=g)
                    save_graph(A, sub, stem)
                    wrote += 1
                    print(f"[p={p}, deg={avg_deg}, seed {g}] {int(A.sum())} edges -> {stem}",
                          flush=True)
    else:  # scale-free
        print(f"Generating scale-free (BA) DAGs: p={args.p}, m={args.m}, "
              f"graphs=1..{args.n_graphs} -> {args.out}/Scale-Free", flush=True)
        for p in args.p:
            for m in args.m:
                sub = os.path.join(args.out, "Scale-Free", f"var{p}", f"m{m}")
                for g in range(1, args.n_graphs + 1):
                    stem = f"Scale-Free_var{p}_m{m}_{g}"
                    if not args.overwrite and _exists(sub, stem):
                        skipped += 1
                        print(f"[skip] {stem} (exists)", flush=True)
                        continue
                    A = make_scale_free_dag(p, m, seed=g)
                    save_graph(A, sub, stem)
                    wrote += 1
                    print(f"[p={p}, m={m}, seed {g}] {int(A.sum())} edges -> {stem}",
                          flush=True)

    print(f"Done: wrote {wrote}, skipped {skipped}.", flush=True)


if __name__ == "__main__":
    main()
