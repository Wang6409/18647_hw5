#!/usr/bin/env python3
"""Part 2 library variant: SciPy sparse (compiled C++ csc_tocsr routine).
CSR(A^T) is obtained with  A.T.tocsr()  (A.T is a free CSC view of the transposed matrix,
tocsr() performs the O(N+nnz) conversion).  Appends rows to ../results_part2.csv."""
import sys, time, numpy as np, scipy.sparse as sp
density = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
sizes = [int(x) for x in sys.argv[2:]] or [500, 1000, 2000, 4000, 8000]
rows = []
for n in sizes:
    A = sp.random(n, n, density=density, format="csr", random_state=12345, dtype=np.float64)
    A.sort_indices()
    best = 1e30
    for r in range(21):                       # r=0 warm-up
        t0 = time.perf_counter(); T = A.T.tocsr(); t1 = time.perf_counter()
        if r: best = min(best, t1 - t0)
    ok = (T != A.T).nnz == 0 and T.has_sorted_indices
    bytes_ = 2.0 * (12.0 * A.nnz + 4.0 * (n + 1))
    rows.append(f"library_SciPy,{n},{A.nnz},{best:.6e},{bytes_/best/1e9:.4f},{'OK' if ok else 'FAIL'}")
    print(rows[-1])

open("../results_part2.csv", "a").write("\n".join(rows) + "\n")
