"""Summarizes outputs/bench (six p = 50 instances) for the report: single thread, OpenMP scaling,
GPU optimization ladder (median of 3 repetitions per instance) and chunk-size sweep."""
import csv, os, statistics as st
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "bench")
INST = [("2.0","1000","1"),("2.0","100000","7"),("3.0","100000","12"),("3.0","100000","3"),("5.0","100000","26"),("5.0","100000","11")]
def load(tag):
    d = {}
    for r in csv.DictReader(open(f"{B}/{tag}.tsv"), delimiter="\t"):
        assert r["same"] == "yes" and r["rc"] == "0", (tag, r)
        d.setdefault((r["deg"], r["n"], r["seed"]), []).append(float(r["jump_time"]))
    return {k: st.median(v) for k, v in d.items()}
cand = {}
for r in csv.DictReader(open(f"{B}/cpu1.tsv"), delimiter="\t"): cand[(r["deg"], r["n"], r["seed"])] = int(r["candidates"])
def row(tag):
    t = load(tag); return [t[i] for i in INST], sum(t[i] for i in INST)
cpu = row("cpu1")
print("instance", *[f"d{d[0]}n{int(d[1])//1000}k s{d[2]}" for d in INST], "total", sep="\t")
print("cands", *[cand[i] for i in INST], sum(cand.values()), sep="\t")
tags = ["cpu1","omp4","omp7","omp14","omp28"] + [f"{k}_{s}" for k in ("thread","warp") for s in ("0_naive","1_heavy_first","2_smem_cov","3_adaptive_kmax","4_streams")]
tags += [f"chunk_{k}_{b}" for k in ("thread","warp") for b in (256,1024,4096,8192,16384,65536)]
for tag in tags:
    v, tot = row(tag)
    print(tag, *[f"{x:.2f}" for x in v], f"{tot:.2f}", f"x1={cpu[1]/tot:.0f}", sep="\t")
