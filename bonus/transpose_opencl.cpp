// Bonus: dense matrix transpose on the GPU with OpenCL (runs on the AMD Radeon 860M iGPU).
// B = A^T for an N x N matrix of 64-bit elements, row-major.  Elements are moved as `ulong`
// (bit-identical to double), so the kernel is correct for double data and needs no fp64 support.
// Kernels:
//   naive      : coalesced reads, strided (uncoalesced) writes
//   tiled      : 32x32 tile staged in local memory -> coalesced reads AND writes (bank conflicts)
//   tiled_pad  : tile [32][33] -> conflict-free
//   copy       : clEnqueueCopyBuffer = practical upper bound for an out-of-place copy
// Work-group 32 x 8, each work-item handles 4 elements of its 32x32 tile.
// Build (MSYS2 UCRT64):  g++ -O2 transpose_opencl.cpp -o transpose_opencl -lOpenCL
// Output CSV: variant,N,ms,GB_per_s,check      (GB/s = 2*N*N*8 bytes / time, kernel time from event profiling)
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <algorithm>

#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { \
  fprintf(stderr, "OpenCL error %d at %s:%d (%s)\n", e_, __FILE__, __LINE__, #x); exit(1); } } while (0)

static const char* SRC = R"CLC(
#define T 32
#define R 8
__kernel void naive(__global const ulong* in, __global ulong* out, int n) {
  int x = get_group_id(0) * T + get_local_id(0);
  int y = get_group_id(1) * T + get_local_id(1);
  for (int j = 0; j < T; j += R) out[(size_t)x * n + (y + j)] = in[(size_t)(y + j) * n + x];
}
#define TILED(NAME, PAD)                                                                  \
__kernel void NAME(__global const ulong* in, __global ulong* out, int n) {                \
  __local ulong tile[T][T + PAD];                                                         \
  int lx = get_local_id(0), ly = get_local_id(1);                                         \
  int x = get_group_id(0) * T + lx, y = get_group_id(1) * T + ly;                         \
  for (int j = 0; j < T; j += R) tile[ly + j][lx] = in[(size_t)(y + j) * n + x];          \
  barrier(CLK_LOCAL_MEM_FENCE);                                                           \
  x = get_group_id(1) * T + lx; y = get_group_id(0) * T + ly;                             \
  for (int j = 0; j < T; j += R) out[(size_t)(y + j) * n + x] = tile[lx][ly + j];         \
}
TILED(tiled, 0)
TILED(tiled_pad, 1)
)CLC";

int main() {
  cl_uint np = 0; CK(clGetPlatformIDs(0, nullptr, &np));
  if (!np) { fprintf(stderr, "no OpenCL platform (install the AMD Adrenalin driver)\n"); return 1; }
  std::vector<cl_platform_id> plats(np); CK(clGetPlatformIDs(np, plats.data(), nullptr));
  cl_device_id dev = nullptr; cl_platform_id plat = nullptr;
  for (auto p : plats) {                                   // first GPU device found
    cl_uint nd = 0;
    if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) == CL_SUCCESS && nd) { plat = p; break; }
  }
  if (!dev) { fprintf(stderr, "no OpenCL GPU device found\n"); return 1; }
  char name[256]; CK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr));
  cl_ulong maxalloc = 0; CK(clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof maxalloc, &maxalloc, nullptr));
  fprintf(stderr, "# device: %s, max single allocation: %llu MB\n", name, (unsigned long long)(maxalloc >> 20));

  cl_int err;
  cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err); CK(err);
  cl_command_queue q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err); CK(err);
  cl_program prog = clCreateProgramWithSource(ctx, 1, &SRC, nullptr, &err); CK(err);
  if (clBuildProgram(prog, 1, &dev, "", nullptr, nullptr) != CL_SUCCESS) {
    size_t len; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
    std::string log(len, 0); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, len, &log[0], nullptr);
    fprintf(stderr, "build failed:\n%s\n", log.c_str()); return 1;
  }
  const char* names[3] = {"naive", "tiled", "tiled_pad"};
  cl_kernel ker[3]; for (int i = 0; i < 3; ++i) { ker[i] = clCreateKernel(prog, names[i], &err); CK(err); }

  printf("variant,N,ms,GB_per_s,check\n");
  for (int n : {256, 512, 1024, 2048, 4096, 8192}) {
    size_t e = (size_t)n * n, bytes = e * sizeof(cl_ulong);
    if (bytes > maxalloc) { fprintf(stderr, "# skip N=%d (buffer %zu MB > max alloc)\n", n, bytes >> 20); continue; }
    std::vector<cl_ulong> h(e), r(e);
    for (size_t k = 0; k < e; ++k) h[k] = (cl_ulong)k * 2654435761ULL;
    cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, h.data(), &err); CK(err);
    cl_mem dB = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, &err); CK(err);
    size_t gsz[2] = {(size_t)n, (size_t)n / 4}, lsz[2] = {32, 8};      // 32x8 work-group per 32x32 tile

    auto bench = [&](const char* label, int kidx, bool verify) {
      double best = 1e30; bool ok = true;
      for (int rep = 0; rep < 21; ++rep) {                              // rep 0 = warm-up
        cl_event ev;
        if (kidx >= 0) {
          CK(clSetKernelArg(ker[kidx], 0, sizeof(cl_mem), &dA));
          CK(clSetKernelArg(ker[kidx], 1, sizeof(cl_mem), &dB));
          CK(clSetKernelArg(ker[kidx], 2, sizeof(int), &n));
          CK(clEnqueueNDRangeKernel(q, ker[kidx], 2, nullptr, gsz, lsz, 0, nullptr, &ev));
        } else CK(clEnqueueCopyBuffer(q, dA, dB, 0, 0, bytes, 0, nullptr, &ev));
        CK(clWaitForEvents(1, &ev));
        cl_ulong s, f;
        CK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof s, &s, nullptr));
        CK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof f, &f, nullptr));
        clReleaseEvent(ev);
        if (rep) best = std::min(best, (double)(f - s) * 1e-6);        // ms
      }
      if (verify) {
        CK(clEnqueueReadBuffer(q, dB, CL_TRUE, 0, bytes, r.data(), 0, nullptr, nullptr));
        for (int i = 0; i < n && ok; ++i) for (int j = 0; j < n; j += 13)
          if (r[(size_t)j * n + i] != h[(size_t)i * n + j]) { ok = false; break; }
      }
      printf("%s,%d,%.4f,%.2f,%s\n", label, n, best, 2.0 * bytes / (best * 1e-3) / 1e9,
             verify ? (ok ? "OK" : "FAIL") : "n/a");
      fflush(stdout);
    };
    for (int k = 0; k < 3; ++k) bench(names[k], k, true);
    bench("copy", -1, false);
    clReleaseMemObject(dA); clReleaseMemObject(dB);
  }
  return 0;
}
