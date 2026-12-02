// Part 3: tunable dense transpose  B = A^T  (double, N x N).   All knobs are compile-time -D macros
// so that a search script (tune.py) can generate and time every variant:
//   -DMODE=0  sequential double loop (baseline, no pragmas, no hand unrolling)
//   -DMODE=1  one blocking level  : 4 nested loops  (block size B1)
//   -DMODE=2  two blocking levels : 6 nested loops  (outer block B2, inner block B1, B1<B2)
//   -DUNROLL=u   unroll factor of the innermost loop (compiler directive, see UNROLL_PRAGMA)
//   -DPAR        OpenMP over the (outermost) block loops: collapse(2), schedule(static)
// Block sizes are powers of two, so they divide N evenly (square, evenly divisible blocks only).
// Output CSV line per N:  mode,B1,B2,unroll,threads,N,seconds,GB_per_s,check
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
#ifdef _OPENMP
  #include <omp.h>
#endif
#ifndef MODE
  #define MODE 0
#endif
#ifndef B1
  #define B1 32
#endif
#ifndef B2
  #define B2 256
#endif
#ifndef UNROLL
  #define UNROLL 1
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#if defined(__INTEL_LLVM_COMPILER) || defined(__INTEL_COMPILER)
  #define UNROLL_PRAGMA _Pragma(STR(unroll(UNROLL)))
#elif defined(__clang__)
  #define UNROLL_PRAGMA _Pragma(STR(clang loop unroll_count(UNROLL)))
#else
  #define UNROLL_PRAGMA _Pragma(STR(GCC unroll UNROLL))
#endif
#ifdef PAR
  // Blocks are handed out statically in contiguous chunks: thread t always gets the same
  // blocks, in the same order, for init (first touch) and for every timed call -> pages and
  // cache lines stay with the thread that uses them.
  #define PARFOR _Pragma("omp parallel for collapse(2) schedule(static)")
#else
  #define PARFOR
#endif
#define RESTRICT __restrict__
#define NOINLINE __attribute__((noinline))
static inline long mn(long a, long b) { return a < b ? a : b; }

static NOINLINE void transpose(const double* RESTRICT A, double* RESTRICT B, long n) {
#if MODE == 0
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j)
      B[j * n + i] = A[i * n + j];
#elif MODE == 1
  const long b = mn(B1, n);
  PARFOR
  for (long ii = 0; ii < n; ii += b)
    for (long jj = 0; jj < n; jj += b)
      for (long i = ii; i < ii + b; ++i) {
        UNROLL_PRAGMA
        for (long j = jj; j < jj + b; ++j) B[j * n + i] = A[i * n + j];
      }
#else
  const long b2 = mn(B2, n), b1 = mn(B1, b2);
  PARFOR
  for (long II = 0; II < n; II += b2)
    for (long JJ = 0; JJ < n; JJ += b2)
      for (long ii = II; ii < II + b2; ii += b1)
        for (long jj = JJ; jj < JJ + b2; jj += b1)
          for (long i = ii; i < ii + b1; ++i) {
            UNROLL_PRAGMA
            for (long j = jj; j < jj + b1; ++j) B[j * n + i] = A[i * n + j];
          }
#endif
}

int main(int argc, char** argv) {
  std::vector<long> sizes;
  for (int i = 1; i < argc; ++i) sizes.push_back(atol(argv[i]));
  if (sizes.empty()) sizes = {4096};
  int threads = 1;
#ifdef PAR
  threads = omp_get_max_threads();
#endif
  for (long n : sizes) {
    size_t e = (size_t)n * n;
    double* A = (double*)ALIGNED_ALLOC(e * sizeof(double));
    double* B = (double*)ALIGNED_ALLOC(e * sizeof(double));
#ifdef PAR   // first-touch: rows split statically across threads
    #pragma omp parallel for schedule(static)
#endif
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < n; ++j) { A[i * n + j] = (double)((i * 31 + j) % 9973); B[i * n + j] = 0; }
    transpose(A, B, n);                                       // warm-up
    int reps = (int)std::max(5.0, std::min(100.0, 4e8 / (double)e));
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      transpose(A, B, n);
      auto t1 = std::chrono::steady_clock::now();
      best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    bool ok = true;
    for (long i = 0; i < n && ok; i += 3)
      for (long j = 0; j < n; j += 5) if (B[j * n + i] != A[i * n + j]) { ok = false; break; }
    printf("%d,%d,%d,%d,%d,%ld,%.6e,%.3f,%s\n", MODE, MODE ? (int)mn(B1, n) : 0,
           MODE == 2 ? (int)mn(B2, n) : 0, MODE ? UNROLL : 1, threads, n, best,
           2.0 * e * sizeof(double) / best / 1e9, ok ? "OK" : "FAIL");
    fflush(stdout);
    ALIGNED_FREE(A); ALIGNED_FREE(B);
  }
}
