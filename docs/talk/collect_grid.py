"""Pairs the OpenMP (28 cores) and GPU (per-chunk kernel choice) AMO-jump times of the p=50 grid (n <= 1e5) for slide 6.

OpenMP: outputs/p50_sweep/<cell>/results.tsv, replaced by <cell>/nocap/row_*.tsv where the sweep run hit the cap.
GPU: outputs/p50_auto/results.tsv, kernel chosen per chunk (only runs whose graph matches). Uncapped runs only. Writes JSON to stdout.
"""
import csv
import json
import os
import statistics as st
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs")
omp = {}
for d in ("2.0", "3.0", "5.0"):
    for n in ("1000", "10000", "100000"):
        cell = f"{OUT}/p50_sweep/var50_deg{d}_n{n}"
        for r in csv.DictReader(open(cell + "/results.tsv"), delimiter="\t"):
            if r["scorer"] == "omp" and r["capped"] == "0" and r["status"] == "ok":
                omp[(d, n, r["seed"])] = float(r["jump_time"])
        nocap = cell + "/nocap"
        if os.path.isdir(nocap):
            for f in os.listdir(nocap):
                if f.startswith("row_") and f.endswith("_omp.tsv"):
                    c = open(f"{nocap}/{f}").read().split("\t")
                    if len(c) > 12 and c[6] == "ok" and c[12] == "0":
                        omp[(d, n, c[3])] = float(c[7])
gpu = {}
for r in csv.DictReader(open(f"{OUT}/p50_auto/results.tsv"), delimiter="\t"):
    if r["same"] == "yes" and r["capped"] == "0":
        gpu[(r["deg"], str(int(r["n"])), r["seed"])] = float(r["jump_time"])
pts = [dict(d=k[0], n=k[1], s=k[2], omp=omp[k], gpu=gpu[k]) for k in gpu if k in omp]
ratio = [p["omp"] / p["gpu"] for p in pts]
json.dump(dict(points=pts, n_omp=len(omp), n_gpu=len(gpu), n_pts=len(pts), med=st.median(ratio), mn=min(ratio),
               mx=max(ratio), omp_tot=sum(p["omp"] for p in pts), gpu_tot=sum(p["gpu"] for p in pts)), sys.stdout)
print(f"slide 6: {len(pts)} paired instances, median speed-up {st.median(ratio):.1f}x", file=sys.stderr)
