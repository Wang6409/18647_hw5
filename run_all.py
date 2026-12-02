#!/usr/bin/env python3
"""Cross-platform driver (works in Windows cmd / PowerShell, no make or bash needed).
    python run_all.py            full run (Part 3 search ~10-20 min)
    python run_all.py quick      short Part 3 search
Requires: g++ on PATH (MSYS2 UCRT64: C:\\msys64\\ucrt64\\bin), OpenBLAS (pacman package), and
python packages numpy scipy matplotlib openpyxl."""
import os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
NT = os.name == "nt"
EXE = ".exe" if NT else ""
if NT:   # make the MSYS2 toolchain visible even if the user forgot to set PATH
    for d in (r"C:\msys64\ucrt64\bin",):
        if os.path.isdir(d) and d.lower() not in os.environ["PATH"].lower():
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
CXX = os.environ.get("CXX", "g++")
if not shutil.which(CXX):
    sys.exit(f"{CXX} not found on PATH. Install MSYS2 g++ and add C:\\msys64\\ucrt64\\bin to PATH (see README).")
NCPU = os.cpu_count() or 1
OPT = ["-O3", "-march=native", "-ffast-math", "-funroll-loops", "-floop-interchange", "-floop-block",
       "-floop-strip-mine", "-ftree-loop-distribution", f"-ftree-parallelize-loops={NCPU}", "-fopenmp"]

def build(src, out, flags, libs=()):
    cmd = [CXX] + flags + [src, "-o", out] + list(libs)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(f"  [build failed] {' '.join(cmd)}\n{r.stderr[-800:]}"); return False
    return True

def run(exe, cwd):
    r = subprocess.run([exe], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        print(f"  [run failed] {exe}\n{r.stderr[-500:]}"); return []
    print(r.stdout.strip().split("\n", 1)[1]); return r.stdout.strip().splitlines()[1:]

# ---------------- Part 1 ----------------
print("== Part 1 ==")
d = os.path.join(ROOT, "part1", "src"); b = os.path.join(d, "build"); os.makedirs(b, exist_ok=True)
rows = ["variant,N,seconds,GB_per_s,check"]
for name, flags, libs in [
    ("transpose_base", ["-O1", "-DVARIANT_BASE"], []),
    ("transpose_opt", OPT + ["-DVARIANT_OPT"], []),
    ("transpose_openblas", ["-O3", "-march=native", "-DVARIANT_LIB", "-DUSE_OPENBLAS"], ["-lopenblas"])]:
    out = os.path.join(b, name + EXE)
    if build(os.path.join(d, "transpose.cpp"), out, flags, libs): rows += run(out, d)
open(os.path.join(ROOT, "part1", "results_part1.csv"), "w").write("\n".join(rows) + "\n")

# ---------------- Part 2 ----------------
print("== Part 2 ==")
d = os.path.join(ROOT, "part2", "src"); b = os.path.join(d, "build"); os.makedirs(b, exist_ok=True)
rows = ["variant,N,nnz,seconds,GB_per_s,check"]
for name, flags in [("sptranspose_base", ["-O1", "-DVARIANT_BASE"]),
                    ("sptranspose_opt", OPT + ["-DVARIANT_OPT"]),
                    ("sptranspose_algo", OPT + ["-DVARIANT_ALGO"])]:
    out = os.path.join(b, name + EXE)
    if build(os.path.join(d, "sptranspose.cpp"), out, flags): rows += run(out, d)
open(os.path.join(ROOT, "part2", "results_part2.csv"), "w").write("\n".join(rows) + "\n")
subprocess.run([sys.executable, "scipy_transpose.py"], cwd=d)      # SciPy library variant, appends rows

# ---------------- Part 3 ----------------
print("== Part 3 ==")
cmd = [sys.executable, os.path.join(ROOT, "part3", "src", "tune.py"), "--cxx", CXX]
if "quick" in sys.argv[1:]: cmd.append("--quick")
subprocess.run(cmd, cwd=os.path.join(ROOT, "part3"), check=True)

# ---------------- plots ----------------
print("== Plots ==")
subprocess.run([sys.executable, os.path.join(ROOT, "plots", "make_plots.py")], check=True)
print("done: see plots/ and part*/results_*.csv")
