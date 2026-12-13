#!/usr/bin/env bash
#SBATCH --job-name=benchcpu
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm/logs/benchcpu_%j.out
# Single-thread CPU baseline (the research implementation's speed) on the six instances, two runs at a time.
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/slurm/bench_common.sh"
i=0
for inst in "${INSTANCES[@]}"; do
  run cpu1 $inst 1 --batch_scorer cpu &
  i=$((i + 1)); [ $((i % 2)) -eq 0 ] && wait
done
wait; echo done
