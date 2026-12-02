#!/usr/bin/env python3
"""Auto-tuning driver for Part 3.  Usage:  python3 tune.py [--cxx g++] [--n 4096] [--quick]
Stages: (1) baseline  (2) 1-level block search  (3) 2-level block search
        (4) unroll-factor search  (5) OpenMP thread search  (6) final sweep over N.
Writes ../tuning_log.csv, ../best_params.json, ../results_part3.csv"""
import argparse, itertools, json, os, subprocess, tempfile, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
ap.add_argument("--n", type=int, default=4096, help="matrix size used for tuning")
ap.add_argument("--quick", action="store_true", help="fewer candidates")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "transpose_tuned.cpp")
tmp = tempfile.mkdtemp()
ncpu = os.cpu_count() or 1
if "icpx" in a.cxx or "icpc" in a.cxx:
    BASEFLAGS = ["-O3", "-xHost", "-qopenmp"]
else:
    BASEFLAGS = ["-O3", "-march=native", "-fopenmp"]   # -fopenmp only activates #pragma omp when -DPAR
log = []

def build_run(tag, defs, sizes, threads=1):
    exe = os.path.join(tmp, tag + (".exe" if os.name == "nt" else ""))
    cmd = [a.cxx] + BASEFLAGS + [f"-D{d}" for d in defs] + [src, "-o", exe]
    subprocess.run(cmd, check=True, capture_output=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="close", OMP_PLACES="cores")
    out = subprocess.run([exe] + [str(s) for s in sizes], capture_output=True, text=True, env=env, check=True).stdout
    res = []
    for line in out.strip().splitlines():
        m, b1, b2, u, t, n, sec, gbs, ok = line.split(",")
        assert ok == "OK", f"wrong result for {defs}"
        res.append(dict(mode=int(m), b1=int(b1), b2=int(b2), unroll=int(u), threads=int(t),
                        N=int(n), gbs=float(gbs)))
    return res

def record(stage, r):
    for x in r:
        log.append(dict(stage=stage, **x)); 
    print(stage, r[0]["mode"], "B1", r[0]["b1"], "B2", r[0]["b2"], "U", r[0]["unroll"],
          "T", r[0]["threads"], "N", r[0]["N"], "->", r[0]["gbs"], "GB/s", flush=True)
    return r[0]["gbs"]

N = a.n
pows = lambda lo, hi: [2 ** k for k in range(lo, hi + 1)]
# (1) baseline
base = record("baseline", build_run("base", ["MODE=0"], [N]))
# (2) one blocking level
best1 = (0, None)
for b in (pows(3, 9) if not a.quick else [8, 32, 128]):
    if N % b: continue
    g = record("block1", build_run(f"m1_{b}", ["MODE=1", f"B1={b}"], [N]))
    best1 = max(best1, (g, b))
# (3) two blocking levels (B1 < B2)
best2 = (0, None)
B2s = pows(5, 10) if not a.quick else [128, 512]
for b2, b1 in itertools.product(B2s, pows(3, 9) if not a.quick else [8, 32]):
    if b1 >= b2 or N % b2 or N % b1: continue
    g = record("block2", build_run(f"m2_{b2}_{b1}", ["MODE=2", f"B2={b2}", f"B1={b1}"], [N]))
    best2 = max(best2, (g, (b2, b1)))
# (4) unroll factor of the innermost loop, for the best 1- and 2-level configs
def unroll_search(mode, defs, inner):
    best = (0, 1)
    for u in [1, 2, 4, 8, 16, 32, 64]:
        if u > inner: continue
        g = record("unroll", build_run(f"u{mode}_{u}", [f"MODE={mode}", f"UNROLL={u}"] + defs, [N]))
        best = max(best, (g, u))
    return best
u1 = unroll_search(1, [f"B1={best1[1]}"], best1[1])
u2 = unroll_search(2, [f"B2={best2[1][0]}", f"B1={best2[1][1]}"], best2[1][1])
# choose overall best structure
use2 = u2[0] > u1[0]
mode = 2 if use2 else 1
bdefs = ([f"B2={best2[1][0]}", f"B1={best2[1][1]}"] if use2 else [f"B1={best1[1]}"])
ubest = u2[1] if use2 else u1[1]
# (5) OpenMP threads
bestp = (0, 1)
ths = sorted({1, 2, 4, 6, 8, 12, 16, 32, 64, ncpu // 2, ncpu} & set(range(1, ncpu + 1)))
for t in ths:
    g = record("omp", build_run(f"p{t}", [f"MODE={mode}", f"UNROLL={ubest}", "PAR"] + bdefs, [N], threads=t))
    bestp = max(bestp, (g, t))
params = dict(tune_N=N, cxx=a.cxx, cpus=ncpu, baseline_gbs=base,
              block1=dict(B1=best1[1], gbs=best1[0]),
              block2=dict(B2=best2[1][0], B1=best2[1][1], gbs=best2[0]),
              unroll_block1=dict(U=u1[1], gbs=u1[0]), unroll_block2=dict(U=u2[1], gbs=u2[0]),
              omp=dict(threads=bestp[1], gbs=bestp[0], mode=mode))
json.dump(params, open(os.path.join(here, "..", "best_params.json"), "w"), indent=2)
# (6) final sweep: the five approaches over several N
sizes = [256, 512, 1024, 2048, 4096, 8192]
cfgs = {
 "baseline_O3": (["MODE=0"], 1),
 "tiled_1level": ([f"MODE=1", f"B1={best1[1]}"], 1),
 "tiled_2level": ([f"MODE=2", f"B2={best2[1][0]}", f"B1={best2[1][1]}"], 1),
 "tiled+unroll": ([f"MODE={mode}", f"UNROLL={ubest}"] + bdefs, 1),
 "tiled+unroll+OpenMP": ([f"MODE={mode}", f"UNROLL={ubest}", "PAR"] + bdefs, bestp[1]),
}
with open(os.path.join(here, "..", "results_part3.csv"), "w") as f:
    f.write("variant,N,GB_per_s\n")
    for name, (defs, t) in cfgs.items():
        for r in build_run("fin_" + name.replace("+", "_"), defs, sizes, threads=t):
            f.write(f"{name},{r['N']},{r['gbs']}\n")
        print("final", name, flush=True)
with open(os.path.join(here, "..", "tuning_log.csv"), "w") as f:
    f.write("stage,mode,B1,B2,unroll,threads,N,GB_per_s\n")
    for x in log:
        f.write(f"{x['stage']},{x['mode']},{x['b1']},{x['b2']},{x['unroll']},{x['threads']},{x['N']},{x['gbs']}\n")
shutil.rmtree(tmp)
print(json.dumps(params, indent=2))
