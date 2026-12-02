# Usage:
#   make                      # GCC: base(-O1), opt(-O3 ...), algo (counting sort)
#   make CXX=icpx MKL=1       # + MKL library variant
#   make asm                  # assembly for inspection
CXX ?= g++
NPAR ?= $(shell nproc)

ifneq (,$(findstring icpx,$(CXX)))
  OPTFLAGS = -O3 -xHost -ffast-math -qopt-report=3 -qopt-report-phase=loop,vec
else ifneq (,$(findstring icpc,$(CXX)))
  OPTFLAGS = -O3 -xHost -ipo -parallel -par-threshold=0 -qopt-report=5
else
  OPTFLAGS = -O3 -march=native -ffast-math -funroll-loops -floop-interchange \
             -ftree-loop-distribution -ftree-parallelize-loops=$(NPAR) -fopenmp
endif

all: sptranspose_base sptranspose_opt sptranspose_algo $(if $(MKL),sptranspose_mkl,)

sptranspose_base: sptranspose.cpp
	$(CXX) -O1 -DVARIANT_BASE $< -o $@
sptranspose_opt: sptranspose.cpp
	$(CXX) $(OPTFLAGS) -DVARIANT_OPT $< -o $@
sptranspose_algo: sptranspose.cpp
	$(CXX) $(OPTFLAGS) -DVARIANT_ALGO $< -o $@
sptranspose_mkl: sptranspose.cpp
	$(CXX) -O3 -march=native -DVARIANT_LIB -DUSE_MKL -qmkl=parallel $< -o $@ 2>/dev/null || \
	$(CXX) -O3 -march=native -DVARIANT_LIB -DUSE_MKL -I$(MKLROOT)/include $< -o $@ \
	  -L$(MKLROOT)/lib/intel64 -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -lgomp -lpthread -lm -ldl

asm:
	$(CXX) -O1 -DVARIANT_BASE -S sptranspose.cpp -o sptranspose_base.s
	$(CXX) $(OPTFLAGS) -DVARIANT_OPT -S sptranspose.cpp -o sptranspose_opt.s
clean:
	rm -f sptranspose_base sptranspose_opt sptranspose_algo sptranspose_mkl *.s *.optrpt *.exe
