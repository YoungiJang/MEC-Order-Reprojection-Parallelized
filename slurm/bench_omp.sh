#!/usr/bin/env bash
#SBATCH --job-name=benchomp
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --cpus-per-task=28
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm/logs/benchomp_%j.out
# OpenMP thread scaling on the six instances.
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/slurm/bench_common.sh"
for t in 28 14 7 4; do
  for inst in "${INSTANCES[@]}"; do run omp$t $inst 1 --batch_scorer omp --omp_threads $t; done
done
echo done
