#!/usr/bin/env bash
# Generate datasets for the MEC-Order Reprojection experiments: reads a ground-truth DAG if it exists,
# otherwise creates it, then samples linear-Gaussian data from it.
#
# Prerequisite:  conda activate mec-order-reprojection-gpu
# Run:           bash data_generation/data_generation.sh
# (If the env is not activated: PY=/path/to/python bash .../data_generation.sh)
set -euo pipefail
export PYTHONNOUSERSITE=1                     # ignore ~/.local packages

# =============================  settings  =============================
# 1. locations
GRAPH_DIR="data/graph"                        # ground-truth graphs (read, or created if missing)
OUT="data/samples"                            # where to write the datasets

# 2. graph type  ->  choose one:  ER  |  Scale-Free
GRAPH_TYPE="ER"

# 3. number of variables
P=(50)

# 4. density   (ER uses DEG, Scale-Free uses M)
DEG=(2 3 5)                                  # used when GRAPH_TYPE=ER
M=(2 4 6)                                     # used when GRAPH_TYPE=Scale-Free

# 5. number of seeds   ->  seeds 1..N_GRAPHS
N_GRAPHS=30

# 6. sample sizes   ->  one dataset per (graph, sample size)
N_SAMPLES=(1000 10000 100000)          # the sample sizes of the experiments
# =====================================================================

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"

if [[ "$GRAPH_TYPE" == "ER" ]]; then
    "$PY" "$HERE/generate_samples.py" --graph_type er \
        --p "${P[@]}" --avg_deg "${DEG[@]}" --n_graphs "$N_GRAPHS" \
        --n_samples "${N_SAMPLES[@]}" --graph_dir "$GRAPH_DIR" --out "$OUT"
elif [[ "$GRAPH_TYPE" == "Scale-Free" ]]; then
    "$PY" "$HERE/generate_samples.py" --graph_type scale-free \
        --p "${P[@]}" --m "${M[@]}" --n_graphs "$N_GRAPHS" \
        --n_samples "${N_SAMPLES[@]}" --graph_dir "$GRAPH_DIR" --out "$OUT"
else
    echo "GRAPH_TYPE must be 'ER' or 'Scale-Free' (got '$GRAPH_TYPE')" >&2
    exit 1
fi

echo "Done -> $OUT"
