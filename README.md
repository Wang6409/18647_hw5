# HW5: Matrix Transpose

## Part 0
CSR and CSC represent the same sparse matrix but organize nonzeros differently. In CSR, `val` and `colind` store all nonzeros in row-major order, while `rowptr[i]` points to the start of row `i`; thus the nonzeros of a row are contiguous in memory. CSC is the symmetric layout: `rowind` stores row indices, `colptr` points to the start of each column, and nonzeros are stored column by column. The mathematical matrix is identical, but the physical layout determines which traversal pattern is cache-friendly.

Transposing a sparse matrix is not just swapping row and column indices. In CSR, nonzeros are grouped by row; after transposition, those same nonzeros belong to different rows of the transposed matrix, so their physical order must be reorganized. Consequently, transposing a CSR matrix naturally produces a CSC representation: the original `colind` becomes the transposed matrix’s `rowind`, and `rowptr` corresponds to `colptr`. If the output is also required to be CSR, the operation is essentially a CSR-to-CSC format conversion, which requires a real data rearrangement rather than a metadata swap.

The storage format strongly affects memory access patterns. Scanning a row in CSR is sequential and cache-friendly, but accessing a column requires jumping among different row segments. A naive sparse transpose that scans all rows for each column has poor locality and can be much more expensive than a linear pass. Efficient implementations therefore avoid repeated column searches and instead use a counting-sort-like strategy that makes the output offsets known before writing.

The standard efficient algorithm has three phases and runs in `O(nnz + n)` time. First, count how many nonzeros fall into each column of the original matrix, which is the row length of the transposed matrix. Second, compute an exclusive prefix sum over these counts to obtain the starting offset of each output row. Third, scatter each nonzero to its precomputed position using the original `colind` and a per-row write cursor. The counting and scatter phases can be parallelized over rows or nonzero ranges, while the prefix sum requires global synchronization. This counting-based approach is usually preferable to merge-based alternatives such as MergeTrans, which runs in `O(e log e)` but may offer different parallel tradeoffs.

## Approach and Results

**Part 1 — dense transpose.** The same out-of-place double-precision loop was built as an `-O1` reference and with aggressive GCC optimizations; OpenBLAS `cblas_domatcopy` was also measured. Matrix dimensions ranged from 256 to 8192. 
Throughput counts one matrix read and one write, and timings use the best repeated run. At N=8192, GCC optimization reached 7.052 GB/s versus 1.507 GB/s for the reference (about 4.7×); OpenBLAS reached 3.487 GB/s at that size.

**Part 2 — sparse CSR transpose.** Tests used seeded random matrices at 1% density for N=500–8000. The implementations were a column-scan reference, the same algorithm with compiler optimization, an O(N + nnz) counting-sort transpose, and SciPy's sparse transpose. 
Each result was checked against a counting-sort reference. At N=8000, counting sort reached 18.393 GB/s (0.000839 s), compared with 0.0193 GB/s (0.801 s) for the optimized column scan and 3.056 GB/s (0.00505 s) for SciPy. This shows that choosing a linear-time algorithm mattered much more than compiler tuning the column scan.

**Part 3 — dense auto-tuning.** At N=4096, the search compared a sequential baseline, one- and two-level tiling, unroll factors, and OpenMP thread counts, then evaluated the selected configurations across N=256–8192. 
The best one-level tile was 16 elements (8.241 GB/s); the best two-level configuration (outer tile 64, inner tile 16) reached 7.968 GB/s, so the extra tiling level did not help. Unrolling alone offered little improvement. OpenMP performed best with 12 threads, reaching 27.582 GB/s at the tuning size; 16 threads were slower (25.756 GB/s). All reported correctness checks passed.

## Build and Run

Use the **MSYS2 UCRT64** terminal on Windows. Install the required packages:

```sh
pacman -S --needed make mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-openblas mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-python-numpy mingw-w64-ucrt-x86_64-python-scipy mingw-w64-ucrt-x86_64-python-matplotlib mingw-w64-ucrt-x86_64-python-openpyxl
```

From the root, run the complete workflow:

```sh
./run_all.sh
```
or
```sh
python run_all.py
```

The workflow compiles and runs Parts 1–3, writes the result CSV files, and generates the PDF and Excel plots in `plots/`.

## Bonus

Using AMD iGPU (Radeon 860M, 8 Compute Units); OpenCL runs through the AMD Adrenalin driver.

## Approach
1. naive: one work-item per element; reads of `in` are coalesced, writes `out[x*n+y]` are strided by N elements -> each wavefront write touches many cache lines -> low bandwidth.
2. tiled: a 32x32 tile is loaded coalesced into local memory (LDS), `barrier()`, then written back transposed with the group indices swapped -> both global read and write coalesced. Reading the tile column-wise causes LDS bank conflicts.
3. tiled_pad: tile `[32][33]` shifts each row by one bank -> conflict-free.
4. copy: `clEnqueueCopyBuffer` is the roofline (a transpose cannot beat a plain copy).
Work-group 32x8, 4 elements per work-item. Data is moved as 64-bit integers (bit-identical to double), so no fp64 support is needed. The iGPU shares DDR5 memory with the CPU, so absolute GB/s is bounded by system memory bandwidth; compare against the `copy` row. I stopped at padded local-memory tiling; vector loads or larger tiles would add little relative to the effort.


### Build and Run
Install the required packages:

```sh
pacman -S --needed mingw-w64-ucrt-x86_64-opencl-headers mingw-w64-ucrt-x86_64-opencl-icd
```

From the root, run the complete workflow:

```sh
cd bonus
g++ -O2 transpose_opencl.cpp -o transpose_opencl -lOpenCL
./transpose_opencl > results_bonus.csv
python3 plot_bonus.py
```
