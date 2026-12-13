#!/usr/bin/env bash
#SBATCH --job-name=p50sweep
#SBATCH --partition=all
#SBATCH --nodelist=colossal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-8%2
#SBATCH --output=slurm/logs/p50sweep_%A_%a.out
# AMO-jump (product/best; fresh grow-shrink trees per projection, no BIC cache) on p=50 ER graphs,
# deg {2,3,5} x n {1e3,1e4,1e5} (one array task per cell), 30 graphs each, random seed-42 start, default cap,
# candidates scored by gpu and by omp (28 threads); no single-thread cpu runs.
# A (seed, scorer) run whose stats already exist is not run again (a resubmission resumes the cell). With
# GPU_ONLY_WHEN_CAPPED=1 the omp run is skipped on graphs whose gpu run hit the cap (the expensive ones).
set -uo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"   # repository root (submit from it)
DATA="${DATA:-$ROOT/data/samples/ER}"   # samples of data_generation/ (override with DATA=...)
A=$ROOT/outputs/p50_sweep/amojump_06a4d3c; [ -x "$A" ] || A=$ROOT/core/build_gpu/amojump
A=${BIN:-$A}   # frozen copy of the binary of commit 06a4d3c if present, else the current build (BIN=... overrides)
DEGS=(2.0 3.0 5.0); NS=(${NS_LIST:-1000 10000 100000})   # NS_LIST overrides the sample sizes
DEG=${DEGS[$((SLURM_ARRAY_TASK_ID / ${#NS[@]}))]}; N=${NS[$((SLURM_ARRAY_TASK_ID % ${#NS[@]}))]}
P=50; T=$SLURM_CPUS_PER_TASK; RUN_TIMEOUT=${RUN_TIMEOUT:-14400}
GPU_ONLY_WHEN_CAPPED=${GPU_ONLY_WHEN_CAPPED:-0}   # 1: omp is skipped on graphs whose gpu run hit the cap
OUT=$ROOT/outputs/p50_sweep/var${P}_deg${DEG}_n${N}; mkdir -p $OUT
RES=$OUT/results.tsv
[ -f $RES ] || printf "p\tdeg\tn\tseed\tscorer\tstatus\tjump_time\ttime\tjumps\trounds\tcandidates\tcapped\tscore\tedges\n" > $RES
echo "node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES cpus=$T cell=var$P/deg$DEG/n$N binary=$A"
for seed in $(seq 1 30); do
  ds=$DATA/var$P/deg$DEG/n$N/var${P}_deg${DEG}_n${N}_$seed.npy
  [ -f $ds ] || { echo "missing $ds"; continue; }
  line="seed $seed:"
  for sc in gpu omp; do
    st=$OUT/st_s${seed}_$sc.csv
    if [ -f $st ] && grep -q '^jump_time, ' $st; then
      line="$line $sc=skip(done)"; continue                   # finished earlier (resubmission resumes)
    fi
    if [ $sc = omp ] && [ "$GPU_ONLY_WHEN_CAPPED" = 1 ] && grep -q '^pj_capped, 1' $OUT/st_s${seed}_gpu.csv 2>/dev/null; then
      printf "%s\t%s\t%s\t%s\tomp\tskipped(gpu run capped)\t\t\t\t\t\t\t\t\n" $P $DEG $N $seed >> $RES
      line="$line omp=skipped(capped: gpu only)"; continue      # heavy graph: gpu only
    fi
    extra="--batch_size 8192"; [ $sc = omp ] && extra="--omp_threads $T"
    timeout $RUN_TIMEOUT $A --input $ds --alpha 2.0 --initial_order random --seed 42 --batch_scorer $sc $extra \
            --output $OUT/g_s${seed}_$sc.csv --stats $st > $OUT/log_s${seed}_$sc.txt 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      printf "%s\t%s\t%s\t%s\t%s\tfail(rc=%s)\t\t\t\t\t\t\t\t\n" $P $DEG $N $seed $sc $rc >> $RES
      line="$line $sc=FAIL(rc=$rc)"; continue
    fi
    g() { grep "^$1, " $st | cut -d' ' -f2; }
    printf "%s\t%s\t%s\t%s\t%s\tok\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $P $DEG $N $seed $sc "$(g jump_time)" "$(g time)" "$(g pj_jumps)" "$(g pj_rounds)" "$(g pj_candidates)" "$(g pj_capped)" "$(g score)" "$(g edges)" >> $RES
    line="$line $sc=$(printf '%.3f' $(g jump_time))s"
  done
  same=$( [ -f $OUT/g_s${seed}_gpu.csv ] && [ -f $OUT/g_s${seed}_omp.csv ] && cmp -s $OUT/g_s${seed}_gpu.csv $OUT/g_s${seed}_omp.csv && echo yes || echo NO )
  echo "$line | gpu==omp:$same candidates=$(grep '^pj_candidates, ' $OUT/st_s${seed}_gpu.csv 2>/dev/null | cut -d' ' -f2) capped=$(grep '^pj_capped, ' $OUT/st_s${seed}_gpu.csv 2>/dev/null | cut -d' ' -f2)"
done
echo done
