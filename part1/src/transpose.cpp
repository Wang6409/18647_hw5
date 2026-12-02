// Part 1: dense out-of-place matrix transpose, B = A^T  (double precision, square N x N)
// One source file, three build variants selected at compile time:
//   -DVARIANT_BASE : plain nested loops           (build with -O1)
//   -DVARIANT_OPT  : same loops, max compiler opt (vectorize, loop transforms, auto-parallel)
//   -DVARIANT_LIB  : vendor/BLAS library call     (-DUSE_MKL -> mkl_domatcopy,
//                                                   -DUSE_OPENBLAS -> cblas_domatcopy)
// Output (stdout, CSV):  variant,N,seconds,GB_per_s,check
// GB/s = 2*N*N*8 bytes (read A once + write B once) / best-of-reps time.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#ifdef _WIN32          // MinGW has no aligned_alloc
  #include <malloc.h>
  #define ALIGNED_ALLOC(sz) _aligned_malloc((sz), 64)
  #define ALIGNED_FREE(p)   _aligned_free(p)
#else
  #define ALIGNED_ALLOC(sz) aligned_alloc(64, (sz))
  #define ALIGNED_FREE(p)   free(p)
#endif

#if defined(VARIANT_LIB) && defined(USE_MKL)
  #include <mkl.h>
#elif defined(VARIANT_LIB) && defined(USE_OPENBLAS)
  #if __has_include(<cblas.h>)
    #include <cblas.h>
  #else   // header not installed: declare the OpenBLAS extension manually (LP64 build, blasint = int)
    extern "C" void cblas_domatcopy(int order, int trans, int rows, int cols, double alpha,
                                    const double* a, int lda, double* b, int ldb);
    enum { CblasRowMajor = 101, CblasTrans = 112 };
  #endif
#endif

#if defined(VARIANT_BASE)
  #define VNAME "base_O1"
#elif defined(VARIANT_OPT)
  #define VNAME "best_compiler"
#elif defined(VARIANT_LIB)
  #ifdef USE_MKL
    #define VNAME "library_MKL"
  #else
    #define VNAME "library_OpenBLAS"
  #endif
#else
  #error "define VARIANT_BASE, VARIANT_OPT or VARIANT_LIB"
#endif

#if defined(__GNUC__)
  #define RESTRICT __restrict__
  #define NOINLINE __attribute__((noinline))
#else
  #define RESTRICT
  #define NOINLINE
#endif

// ---- the kernel under test -------------------------------------------------
static NOINLINE void transpose(const double* RESTRICT A, double* RESTRICT B, long n) {
#if defined(VARIANT_LIB)
  #if defined(USE_MKL)
    mkl_domatcopy('R', 'T', n, n, 1.0, A, n, B, n);
  #else
    cblas_domatcopy(CblasRowMajor, CblasTrans, n, n, 1.0, A, n, B, n);
  #endif
#else
  // BASE and OPT share the identical source (no source "pollution");
  // only the compiler flags differ (see Makefile).
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j)
      B[j * n + i] = A[i * n + j];
#endif
}

int main(int argc, char** argv) {
  std::vector<long> sizes = {256, 512, 1024, 2048, 4096, 8192};
  if (argc > 1) { sizes.clear(); for (int i = 1; i < argc; ++i) sizes.push_back(atol(argv[i])); }
  printf("variant,N,seconds,GB_per_s,check\n");
  for (long n : sizes) {
    size_t elems = (size_t)n * n;
    double* A = (double*)ALIGNED_ALLOC(elems * sizeof(double));
    double* B = (double*)ALIGNED_ALLOC(elems * sizeof(double));
    for (size_t k = 0; k < elems; ++k) { A[k] = (double)(k % 9973) * 0.5; B[k] = 0.0; }

    transpose(A, B, n);                                   // warm-up (page faults, caches)
    int reps = std::max(3, (int)(2e8 / (double)elems));   // more reps for small matrices
    if (reps > 200) reps = 200;
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      transpose(A, B, n);
      auto t1 = std::chrono::steady_clock::now();
      best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    bool ok = true;                                       // full check (small) / strided check (large)
    long stride = (n <= 1024) ? 1 : 7;
    for (long i = 0; i < n && ok; i += stride)
      for (long j = 0; j < n; j += stride)
        if (B[j * n + i] != A[i * n + j]) { ok = false; break; }
    double gbs = 2.0 * elems * sizeof(double) / best / 1e9;
    printf("%s,%ld,%.6e,%.3f,%s\n", VNAME, n, best, gbs, ok ? "OK" : "FAIL");
    fflush(stdout);
    ALIGNED_FREE(A); ALIGNED_FREE(B);
  }
  return 0;
}
