#!/usr/bin/env bash
#SBATCH --job-name=benchgpu
#SBATCH --partition=colossal
#SBATCH --nodelist=colossal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/nfs/colossal/youngin/MEC-Order-Reprojection-Parallelized/slurm/logs/benchgpu_%j.out
# GPU optimization ladder (each step adds one optimization to the previous one) and chunk-size sweep on the six instances.
set -uo pipefail
source /mnt/nfs/colossal/youngin/MEC-Order-Reprojection-Parallelized/slurm/bench_common.sh
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
# two kernels (one warp per task, one thread per task), each from all optimizations off to all on
LADDER=()
for K in warp thread; do
  kt=""; [ $K = thread ] && kt="thread_kernel,"
  LADDER+=("${K}_0_naive|--gpu_ablation ${kt}natural_order,fixed_kmax,sync --gpu_smem_cov off")
  LADDER+=("${K}_1_heavy_first|--gpu_ablation ${kt}fixed_kmax,sync --gpu_smem_cov off")
  LADDER+=("${K}_2_smem_cov|--gpu_ablation ${kt}fixed_kmax,sync --gpu_smem_cov auto")
  LADDER+=("${K}_3_adaptive_kmax|--gpu_ablation ${kt}sync --gpu_smem_cov auto")
  if [ $K = thread ]; then LADDER+=("${K}_4_streams|--gpu_ablation thread_kernel --gpu_smem_cov auto")
  else LADDER+=("${K}_4_streams|--gpu_smem_cov auto"); fi
done
for r in 1 2 3; do
  for step in "${LADDER[@]}"; do
    tag=${step%%|*}; args=${step#*|}
    for inst in "${INSTANCES[@]}"; do run $tag $inst $r --batch_scorer gpu $args; done
  done
done
for bs in 256 1024 4096 8192 16384 65536; do
  for inst in "${INSTANCES[@]}"; do
    run chunk_warp_$bs $inst 1 --batch_scorer gpu --batch_size $bs
    run chunk_thread_$bs $inst 1 --batch_scorer gpu --batch_size $bs --gpu_ablation thread_kernel
  done
done
echo done
