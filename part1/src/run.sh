#!/bin/bash
# Builds and runs every available variant, writes ../results_part1.csv
# e.g.  ./run.sh            |  ./run.sh MKL=1 CXX=icpx  |  ./run.sh OPENBLAS=1
cd "$(dirname "$0")"
make clean >/dev/null; make "$@" || exit 1
echo "variant,N,seconds,GB_per_s,check" > ../results_part1.csv
for exe in transpose_base transpose_opt transpose_mkl transpose_openblas; do
  { [ -x ./$exe ] || [ -x ./$exe.exe ]; } && ./$exe | tail -n +2 | tee -a ../results_part1.csv
done
