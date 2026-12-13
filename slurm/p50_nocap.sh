#!/usr/bin/env bash
#SBATCH --job-name=p50nocap
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm/logs/p50nocap_%A_%a.out
# Re-run, without an effective cap (--jump_cap 1e12), the (cell, seed) runs of slurm/p50_sweep.sh whose gpu run hit
# the default cap 2e6. One array task per line of $LIST ("deg n seed"); SCORER=gpu|omp (omp with 28 threads, as in the
# sweep). Same frozen binary, start (random seed 42) and data. Output: <cell>/nocap/; one result row per run in
# <cell>/nocap/row_s<seed>_<scorer>.tsv (columns as in the sweep's results.tsv plus cap and same_as_cap2e6).
set -uo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"   # repository root (submit from it)
DATA="${DATA:-$ROOT/data/samples/ER}"   # samples of data_generation/ (override with DATA=...)
A=$ROOT/outputs/p50_sweep/amojump_06a4d3c; [ -x "$A" ] || A=$ROOT/core/build_gpu/amojump
A=${BIN:-$A}   # same choice as p50_sweep.sh; BIN: amojump_ckpt (same search, plus --checkpoint)
SC=${SCORER:?}; CAP=1000000000000; T=28
read DEG N SEED < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${LIST:?})
P=50; CELL=$ROOT/outputs/p50_sweep/var${P}_deg${DEG}_n${N}; OUT=$CELL/nocap; mkdir -p $OUT
st=$OUT/st_s${SEED}_$SC.csv; row=$OUT/row_s${SEED}_$SC.tsv
echo "node=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} cell=var$P/deg$DEG/n$N seed=$SEED scorer=$SC cap=$CAP"
if [ -f $st ] && grep -q '^jump_time, ' $st; then echo "already done"; exit 0; fi
extra="--batch_size 8192"; [ $SC = omp ] && extra="--omp_threads $T"
# CKPT=1: checkpoint every 30 min of search time; a later task of the chain (afterany) resumes the run
[ "${CKPT:-0}" = 1 ] && extra="$extra --checkpoint $OUT/ckpt_s${SEED}_$SC.txt --checkpoint_interval 1800"
ds=$DATA/var$P/deg$DEG/n$N/var${P}_deg${DEG}_n${N}_$SEED.npy
/usr/bin/time -v $A --input $ds --alpha 2.0 --initial_order random --seed 42 --jump_cap $CAP --batch_scorer $SC $extra \
   --output $OUT/g_s${SEED}_$SC.csv --stats $st >> $OUT/log_s${SEED}_$SC.txt 2>&1
rc=$?
if [ $rc -ne 0 ]; then printf "%s\t%s\t%s\t%s\t%s\t%s\tfail(rc=%s)\n" $P $DEG $N $SEED $SC $CAP $rc > $row; echo "FAIL rc=$rc"; exit 1; fi
g() { grep "^$1, " $st | cut -d' ' -f2; }
same=$(cmp -s $OUT/g_s${SEED}_$SC.csv $CELL/g_s${SEED}_$SC.csv && echo yes || echo no)
printf "%s\t%s\t%s\t%s\t%s\t%s\tok\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $P $DEG $N $SEED $SC $CAP "$(g jump_time)" "$(g time)" \
   "$(g pj_jumps)" "$(g pj_rounds)" "$(g pj_candidates)" "$(g pj_capped)" "$(g score)" "$(g edges)" $same > $row
cat $row; grep "Maximum resident" $OUT/log_s${SEED}_$SC.txt
