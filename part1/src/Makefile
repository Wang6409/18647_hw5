# Usage:
#   make                      # GCC: base + opt
#   make OPENBLAS=1           # + OpenBLAS library variant
#   make CXX=icpx MKL=1       # Intel oneAPI: base + opt + MKL library variant
#   make asm                  # emit assembly (transpose_base.s / transpose_opt.s) to inspect
CXX ?= g++
OPENBLAS_LINK ?= -lopenblas   # or: /path/libopenblas.so -Wl,-rpath,/path
NPAR ?= $(shell nproc)

ifneq (,$(findstring icpx,$(CXX)))
  OPTFLAGS = -O3 -xHost -ffast-math -qopt-report=3 -qopt-report-phase=loop,vec
else ifneq (,$(findstring icpc,$(CXX)))
  OPTFLAGS = -O3 -xHost -ipo -parallel -par-threshold=0 -qopt-report=5 -qopt-streaming-stores=always
else
  # GCC: vectorize, loop interchange / blocking (Graphite), auto-parallelisation (libgomp)
  OPTFLAGS = -O3 -march=native -ffast-math -funroll-loops \
             -floop-interchange -floop-block -floop-strip-mine -ftree-loop-distribution \
             -ftree-parallelize-loops=$(NPAR) -fopenmp -fopt-info-vec-optimized
endif

all: transpose_base transpose_opt $(if $(MKL),transpose_mkl,) $(if $(OPENBLAS),transpose_openblas,)

transpose_base: transpose.cpp
	$(CXX) -O1 -DVARIANT_BASE $< -o $@
transpose_opt: transpose.cpp
	$(CXX) $(OPTFLAGS) -DVARIANT_OPT $< -o $@
transpose_mkl: transpose.cpp
	$(CXX) -O3 -march=native -DVARIANT_LIB -DUSE_MKL -qmkl=parallel $< -o $@ 2>/dev/null || \
	$(CXX) -O3 -march=native -DVARIANT_LIB -DUSE_MKL -I$(MKLROOT)/include $< -o $@ \
	  -L$(MKLROOT)/lib/intel64 -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -lgomp -lpthread -lm -ldl
transpose_openblas: transpose.cpp
	$(CXX) -O3 -march=native -DVARIANT_LIB -DUSE_OPENBLAS $< -o $@ $(OPENBLAS_LINK)

asm:
	$(CXX) -O1 -DVARIANT_BASE -S transpose.cpp -o transpose_base.s
	$(CXX) $(OPTFLAGS) -DVARIANT_OPT -S transpose.cpp -o transpose_opt.s
clean:
	rm -f transpose_base transpose_opt transpose_mkl transpose_openblas *.s *.optrpt *.exe
