#!/usr/bin/env bash
#SBATCH --job-name=p50auto
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/nfs/colossal/youngin/MEC-Order-Reprojection-Parallelized/slurm/logs/p50auto_%j.out
# Builds the current source (kernel chosen per chunk, KernelChoice::Auto) into core/build_gpu, freezes the binary as
# outputs/p50_auto/amojump_auto and runs the p = 50 grid (deg 2/3/5 x n 1e3/1e4/1e5 x seeds 1..30) with the default
# GPU scorer, no effective cap (rule: thread kernel iff the chunk fills the device; the first version with an extra
# parent-set bound <= 24 condition is kept in outputs/p50_auto_kmax24). The instances on which the thread kernel lost to the warp kernel go first.
# Rows in outputs/p50_auto/results.tsv; same = final CPDAG equal to the warp-kernel result (the sweep's, or its uncapped
# re-run where the sweep hit the cap); thread/warp = kernel launches of each kind.
set -uo pipefail
source /mnt/nfs/colossal/youngin/MEC-Order-Reprojection-Parallelized/slurm/bench_common.sh
CUDA=/opt/anaconda3/envs/cuda-proj; EIGEN=/mnt/nfs/colossal/youngin/eigen-3.4.0/include/eigen3
export PATH=$CUDA/bin:$PATH
OUT=$ROOT/outputs/p50_auto; mkdir -p $OUT; RES=$OUT/results.tsv
if [ ! -x $OUT/amojump_auto ]; then
  cd $ROOT; BUILD=core/build_gpu; rm -rf $BUILD
  cmake -S core -B $BUILD -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
        -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$CUDA/bin/x86_64-conda-linux-gnu-g++ \
        -DEIGEN3_INCLUDE_DIR=$EIGEN -DMEC_GPU=ON -DMEC_OPENMP=ON > /dev/null 2>&1
  cmake --build $BUILD -j 1 2>&1 | grep -E "error|warning" | head -30
  [ -x $BUILD/amojump ] || { echo "BUILD FAILED"; exit 1; }
  cp $BUILD/amojump $OUT/amojump_auto
fi
A=$OUT/amojump_auto
[ -f $RES ] || printf "deg\tn\tseed\trc\tsame\tjump_time\tcandidates\tcapped\tgpu_kernel_s\tthread\twarp\n" > $RES
one() {
  local d=$1 n=$2 s=$3 o=$OUT/d$1_n$2_s$3
  [ -f $o.stats ] && grep -q '^jump_time, ' $o.stats && return
  $A --input $(ds $d $n $s) --alpha 2.0 --initial_order random --seed 42 --jump_cap 1000000000000 --batch_scorer gpu \
     --output $o.csv --stats $o.stats > $o.log 2>&1
  local rc=$?
  local r=$SW/var50_deg${d}_n$n/g_s${s}_gpu.csv
  [ -f $SW/var50_deg${d}_n$n/nocap/g_s${s}_gpu.csv ] && r=$SW/var50_deg${d}_n$n/nocap/g_s${s}_gpu.csv
  local same=no; cmp -s $o.csv $r && same=yes
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $d $n $s $rc $same "$(st jump_time $o.stats)" \
     "$(st pj_candidates $o.stats)" "$(st pj_capped $o.stats)" "$(st gpu_kernel_seconds $o.stats)" \
     "$(st gpu_thread_launches $o.stats)" "$(st gpu_warp_launches $o.stats)" >> $RES
  echo "d$d n$n s$s rc=$rc same=$same t=$(st jump_time $o.stats) thread=$(st gpu_thread_launches $o.stats) warp=$(st gpu_warp_launches $o.stats)"
}
# first: instances where the thread kernel was slower than the warp kernel, and the six benchmark instances
for inst in "5.0 1000 2" "5.0 1000 13" "3.0 10000 22" "3.0 100000 26" "5.0 10000 7" "5.0 10000 25" "5.0 100000 2" \
            "5.0 1000 1" "${INSTANCES[@]}"; do one $inst; done
for d in 2.0 3.0 5.0; do for n in 1000 10000 100000; do for s in $(seq 1 30); do one $d $n $s; done; done; done
echo done
