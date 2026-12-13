#!/usr/bin/env bash
#SBATCH --job-name=benchbuild
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/benchbuild_%j.out
# Build amojump with the ablation switches (--gpu_ablation) into core/build_bench, freeze it as outputs/bench/amojump_bench,
# and check on one instance that every switch leaves the result unchanged.
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/slurm/bench_common.sh"
CUDA="${CUDA:-$CONDA_PREFIX}"; EIGEN="${EIGEN:-$CONDA_PREFIX/include/eigen3}"   # toolchain of environment.yml
export PATH=$CUDA/bin:$PATH
cd $ROOT; BUILD=core/build_bench; rm -rf $BUILD
cmake -S core -B $BUILD -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=${CXX:-g++-13} \
      -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$CUDA/bin/x86_64-conda-linux-gnu-g++ \
      -DEIGEN3_INCLUDE_DIR=$EIGEN -DMEC_GPU=ON -DMEC_OPENMP=ON > /dev/null 2>&1
cmake --build $BUILD -j 4 2>&1 | grep -E "error|warning" | head -30
[ -x $BUILD/amojump ] || { echo "BUILD FAILED"; exit 1; }
mkdir -p $B; cp $BUILD/amojump $A
for cfg in "" "thread_kernel" "natural_order" "fixed_kmax" "sync" "thread_kernel,natural_order,fixed_kmax,sync"; do
  run check 2.0 1000 1 0 --batch_scorer gpu --gpu_ablation "$cfg"
done
run check 2.0 1000 1 0 --batch_scorer gpu --gpu_smem_cov off
echo done
