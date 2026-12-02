// Part 2: sparse matrix transpose in CSR format.  Input: CSR(A).  Output: CSR(A^T)  (== CSC(A)).
// Variants (compile-time):
//   -DVARIANT_BASE : trivial algorithm -- for every column j scan every row for entries in col j
//                    (O(N * nnz)); build with -O1 (true baseline)
//   -DVARIANT_OPT  : the SAME trivial algorithm, best compiler flags (see Makefile)
//   -DVARIANT_ALGO : (extra) linear-time counting-sort transpose, O(N + nnz), best flags
//   -DVARIANT_LIB  : -DUSE_MKL -> mkl_sparse_convert_csr(..., SPARSE_OPERATION_TRANSPOSE)
// Output CSV: variant,N,nnz,seconds,GB_per_s,check
// GB/s = bytes moved / time; bytes = read CSR(A) + write CSR(A^T) = 2*(12*nnz + 4*(N+1)).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

#ifdef USE_MKL
  #include <mkl.h>
  #include <mkl_spblas.h>
#endif

#if defined(VARIANT_BASE)
  #define VNAME "base_O1"
#elif defined(VARIANT_OPT)
  #define VNAME "best_compiler"
#elif defined(VARIANT_ALGO)
  #define VNAME "best_compiler_countingsort"
#elif defined(VARIANT_LIB)
  #define VNAME "library_MKL"
#else
  #error "define VARIANT_BASE / OPT / ALGO / LIB"
#endif

#if defined(__GNUC__)
  #define RESTRICT __restrict__
  #define NOINLINE __attribute__((noinline))
#else
  #define RESTRICT
  #define NOINLINE
#endif

struct CSR {
  int n = 0, nnz = 0;
  std::vector<int> rowptr, col;
  std::vector<double> val;
};

// Random sparse matrix, ~density*N^2 entries, sorted unique columns per row, fixed seed.
static CSR make_random(int n, double density, unsigned seed = 12345) {
  CSR A; A.n = n; A.rowptr.assign(n + 1, 0);
  std::mt19937_64 rng(seed ^ (unsigned)n);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int per = std::max(1, (int)(density * n));
  std::vector<char> mark(n);
  for (int i = 0; i < n; ++i) {
    std::fill(mark.begin(), mark.end(), 0);
    int cnt = 0;
    std::uniform_int_distribution<int> C(0, n - 1);
    while (cnt < per) { int c = C(rng); if (!mark[c]) { mark[c] = 1; ++cnt; } }
    for (int c = 0; c < n; ++c) if (mark[c]) { A.col.push_back(c); A.val.push_back(U(rng) + 0.5); }
    A.rowptr[i + 1] = (int)A.col.size();
  }
  A.nnz = (int)A.col.size();
  return A;
}

// ---- the kernels under test --------------------------------------------------
// Trivial transpose: for each column, scan all rows.  Output rows (= input columns) come out
// sorted automatically since we visit rows in increasing order.
static NOINLINE void transpose_naive(int n, const int* RESTRICT rp, const int* RESTRICT ci,
                                     const double* RESTRICT v, int* RESTRICT trp,
                                     int* RESTRICT tci, double* RESTRICT tv) {
  int out = 0;
  for (int j = 0; j < n; ++j) {
    trp[j] = out;
    for (int i = 0; i < n; ++i)
      for (int k = rp[i]; k < rp[i + 1]; ++k)
        if (ci[k] == j) { tci[out] = i; tv[out] = v[k]; ++out; }
  }
  trp[n] = out;
}

// Counting-sort transpose (histogram of columns -> prefix sum -> scatter).  O(N + nnz).
static NOINLINE void transpose_counting(int n, const int* RESTRICT rp, const int* RESTRICT ci,
                                        const double* RESTRICT v, int* RESTRICT trp,
                                        int* RESTRICT tci, double* RESTRICT tv, int* RESTRICT next) {
  const int nnz = rp[n];
  for (int j = 0; j <= n; ++j) trp[j] = 0;
  for (int k = 0; k < nnz; ++k) trp[ci[k] + 1]++;            // column histogram
  for (int j = 0; j < n; ++j) trp[j + 1] += trp[j];          // prefix sum -> column starts
  for (int j = 0; j < n; ++j) next[j] = trp[j];
  for (int i = 0; i < n; ++i)                                // scatter (rows ascending => sorted)
    for (int k = rp[i]; k < rp[i + 1]; ++k) {
      int p = next[ci[k]]++;
      tci[p] = i; tv[p] = v[k];
    }
}

#ifdef VARIANT_LIB
// MKL: wrap CSR in a handle, convert with transpose op, export result (all inside timing,
// export is O(1) pointer retrieval).  Returns the handle so the caller can free it.
static sparse_matrix_t mkl_transpose(CSR& A) {
  sparse_matrix_t hA, hT;
  mkl_sparse_d_create_csr(&hA, SPARSE_INDEX_BASE_ZERO, A.n, A.n, A.rowptr.data(),
                          A.rowptr.data() + 1, A.col.data(), A.val.data());
  mkl_sparse_convert_csr(hA, SPARSE_OPERATION_TRANSPOSE, &hT);
  mkl_sparse_destroy(hA);
  return hT;
}
#endif

int main(int argc, char** argv) {
  double density = 0.01;
  std::vector<int> sizes = {500, 1000, 2000, 4000, 8000};
  if (argc > 1) density = atof(argv[1]);
  if (argc > 2) { sizes.clear(); for (int i = 2; i < argc; ++i) sizes.push_back(atoi(argv[i])); }
  printf("variant,N,nnz,seconds,GB_per_s,check\n");
  for (int n : sizes) {
    CSR A = make_random(n, density);
    // reference result (counting sort) for verification
    CSR R; R.n = n; R.nnz = A.nnz; R.rowptr.resize(n + 1); R.col.resize(A.nnz); R.val.resize(A.nnz);
    { std::vector<int> nx(n);
      transpose_counting(n, A.rowptr.data(), A.col.data(), A.val.data(), R.rowptr.data(),
                         R.col.data(), R.val.data(), nx.data()); }

    std::vector<int> trp(n + 1), tci(A.nnz), nx(n);
    std::vector<double> tv(A.nnz);
    auto run = [&]() {
#if defined(VARIANT_BASE) || defined(VARIANT_OPT)
      transpose_naive(n, A.rowptr.data(), A.col.data(), A.val.data(), trp.data(), tci.data(), tv.data());
#elif defined(VARIANT_ALGO)
      transpose_counting(n, A.rowptr.data(), A.col.data(), A.val.data(), trp.data(), tci.data(), tv.data(), nx.data());
#else
      sparse_matrix_t hT = mkl_transpose(A);
      sparse_index_base_t ib; MKL_INT r, c, *rs, *re, *ci; double* vv;
      mkl_sparse_d_export_csr(hT, &ib, &r, &c, &rs, &re, &ci, &vv);
      for (int j = 0; j <= n; ++j) trp[j] = (j < n) ? rs[j] : re[n - 1];   // copy out for the check
      for (int k = 0; k < A.nnz; ++k) { tci[k] = ci[k]; tv[k] = vv[k]; }
      mkl_sparse_destroy(hT);
#endif
    };
    double best = 1e30;
    long work = (long)n * A.nnz;                                // naive algorithm cost
    int reps = 
#if defined(VARIANT_BASE) || defined(VARIANT_OPT)
      work > 2000000000L ? 1 : 3;
#else
      20;
#endif
    for (int r = 0; r <= reps; ++r) {                            // r=0 is warm-up
      auto t0 = std::chrono::steady_clock::now();
      run();
      auto t1 = std::chrono::steady_clock::now();
      if (r > 0) best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    bool ok = (trp == R.rowptr) && (tci == R.col) && (tv == R.val);
    double bytes = 2.0 * (12.0 * A.nnz + 4.0 * (n + 1));
    printf("%s,%d,%d,%.6e,%.4f,%s\n", VNAME, n, A.nnz, best, bytes / best / 1e9, ok ? "OK" : "FAIL");
    fflush(stdout);
  }
  return 0;
}
