#!/usr/bin/env bash
#SBATCH --job-name=p50thread
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/nfs/colossal/youngin/MEC-Order-Reprojection-Parallelized/slurm/logs/p50thread_%j.out
# The p = 50 grid (deg 2/3/5 x n 1e3/1e4/1e5 x seeds 1..30) on the GPU with the one-thread-per-task kernel
# (--gpu_ablation thread_kernel), no effective cap. Rows in outputs/p50_thread/results.tsv; same = final CPDAG equal to
# the warp-kernel result (the sweep's, or its uncapped re-run where the sweep hit the cap).
set -uo pipefail
source /mnt/nfs/colossal/youngin/MEC-Order-Reprojection-Parallelized/slurm/bench_common.sh
OUT=$ROOT/outputs/p50_thread; mkdir -p $OUT; RES=$OUT/results.tsv
[ -f $RES ] || printf "deg\tn\tseed\trc\tsame\tjump_time\tcandidates\tcapped\tgpu_kernel_s\n" > $RES
for d in 2.0 3.0 5.0; do for n in 1000 10000 100000; do for s in $(seq 1 30); do
  o=$OUT/d${d}_n${n}_s$s
  [ -f $o.stats ] && grep -q '^jump_time, ' $o.stats && continue
  $A --input $(ds $d $n $s) --alpha 2.0 --initial_order random --seed 42 --jump_cap 1000000000000 --batch_scorer gpu \
     --gpu_ablation thread_kernel --output $o.csv --stats $o.stats > $o.log 2>&1
  rc=$?
  r=$SW/var50_deg${d}_n$n/g_s${s}_gpu.csv; [ -f $SW/var50_deg${d}_n$n/nocap/g_s${s}_gpu.csv ] && r=$SW/var50_deg${d}_n$n/nocap/g_s${s}_gpu.csv
  same=no; cmp -s $o.csv $r && same=yes
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $d $n $s $rc $same "$(st jump_time $o.stats)" "$(st pj_candidates $o.stats)" \
     "$(st pj_capped $o.stats)" "$(st gpu_kernel_seconds $o.stats)" >> $RES
done; done; done
echo done
