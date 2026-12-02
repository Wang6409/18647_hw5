#!/bin/bash
# ./run.sh            (GCC + SciPy library)   |   ./run.sh CXX=icpx MKL=1   (adds MKL)
cd "$(dirname "$0")"
make clean >/dev/null; make "$@" || exit 1
echo "variant,N,nnz,seconds,GB_per_s,check" > ../results_part2.csv
for exe in sptranspose_base sptranspose_opt sptranspose_algo sptranspose_mkl; do
  { [ -x ./$exe ] || [ -x ./$exe.exe ]; } && ./$exe | tail -n +2 | tee -a ../results_part2.csv
done
python3 scipy_transpose.py          # SciPy sparse library variant (appends to the CSV)
