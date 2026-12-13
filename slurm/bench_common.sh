# Shared settings of the benchmark scripts (sourced).
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"   # repository root (submit from it)
DATA="${DATA:-$ROOT/data/samples/ER}"   # samples of data_generation/ (override with DATA=...)
SW=$ROOT/outputs/p50_sweep
B=$ROOT/outputs/bench
A=$B/amojump_bench
# six instances of the p = 50 sweep (deg n seed): 0.07-1.4 M candidates, gpu 2-5 s, omp-28 2-4 min, never capped
INSTANCES=("2.0 1000 1" "2.0 100000 7" "3.0 100000 12" "3.0 100000 3" "5.0 100000 26" "5.0 100000 11")
ds() { echo "$DATA/var50/deg$1/n$2/var50_deg$1_n$2_$3.npy"; }
ref() { echo "$SW/var50_deg$1_n$2/g_s$3_gpu.csv"; }   # the sweep's final CPDAG (gpu == omp)
st() { grep "^$1, " $2 | cut -d' ' -f2-; }
# run <tag> <deg> <n> <seed> <rep> <args...>: one run, one result row in $B/<tag>.tsv
run() {
  local tag=$1 d=$2 n=$3 s=$4 r=$5; shift 5
  local o=$B/runs/${tag}_d${d}_n${n}_s${s}_r$r; mkdir -p $B/runs
  $A --input $(ds $d $n $s) --alpha 2.0 --initial_order random --seed 42 --output $o.csv --stats $o.stats "$@" > $o.log 2>&1
  local rc=$? same=no
  cmp -s $o.csv $(ref $d $n $s) && same=yes
  [ -f $B/$tag.tsv ] || printf "tag\tdeg\tn\tseed\trep\trc\tsame\tjump_time\tcandidates\tgpu_kernel_s\tgpu_wait_s\tgpu_kmax\twarps_per_block\tsmem_cov\targs\n" > $B/$tag.tsv
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $tag $d $n $s $r $rc $same "$(st jump_time $o.stats)" \
     "$(st pj_candidates $o.stats)" "$(st gpu_kernel_seconds $o.stats)" "$(st gpu_wait_seconds $o.stats)" "$(st gpu_last_kmax $o.stats)" \
     "$(st gpu_warps_per_block $o.stats)" "$(st gpu_smem_cov $o.stats)" "$*" >> $B/$tag.tsv
  echo "$tag d$d n$n s$s r$r rc=$rc same=$same t=$(st jump_time $o.stats)"
}
