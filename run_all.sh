#!/bin/bash
# Runs Parts 1-3 and produces all plots.  Run from an MSYS2 *UCRT64* shell (or any Linux shell):
#     cd Lastname-hw5 && ./run_all.sh            (add "quick" to shorten the Part 3 search)
# Tip: plug in the charger and select the "best performance" power mode before benchmarking.
set -e
cd "$(dirname "$0")"
echo "== Part 1 =="; (cd part1/src && ./run.sh OPENBLAS=1)
echo "== Part 2 =="; (cd part2/src && ./run.sh)
echo "== Part 3 =="; (cd part3 && python3 src/tune.py $( [ "$1" = quick ] && echo --quick ))
echo "== Plots ==";  python3 plots/make_plots.py
echo "done: see plots/ and part*/results_*.csv"
