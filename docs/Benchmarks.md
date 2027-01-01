> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · **Benchmarks** · [Verification](Verification.md)

# Benchmarks & Roofline

`keisan++` ships with [`benchmarks/regression_bench.cpp`](../benchmarks/regression_bench.cpp) to check both speed and correctness.

---

## Run It

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_BENCHMARKS=ON -DCMAKE_CXX_FLAGS="-O3 -mavx2 -mfma"
cmake --build build --target regression_bench -j
./build/regression_bench --quick --threads 12
```

`--threads N` fixes the OpenMP thread count (`omp_set_dynamic(0)`); without it the benchmark uses the process default and prints it as `THREADS=...`. The run also prints `OPENMP=1` or `OPENMP=0` so build configuration is recorded with the numbers.

Every run checks:
- **`MUTATION=OK`** — Output buffers were actually written (compiler didn't optimize the loop away).
- **`IMPOSSIBLE_COUNT=0`** — Numbers stay within the CPU's physical hardware limits.
- **`FLOOR_FAIL_COUNT=0`** — Compute-bound kernels do not fall below their sanity floor; matvec sizes `Np >= 20` must reach at least 50% of the measured `PEAK_GFLOPS`.
- **`UNSTABLE_FAIL_COUNT=0`** — In quick mode, outer-quartile timing spread stays below the noise limit.
- **Accuracy** — Results match a plain scalar reference before timing starts.

### Run History & Dashboard

Every run appends timestamped rows to `benchmarks/results/benchmark_history.csv`. Columns are `timestamp,mode,threads,openmp,metric,value,unit,spread,status`; `timestamp` is UTC ISO-8601 with milliseconds. Use `--csv PATH` to write elsewhere, or `--no-csv` to skip logging.

Generate the self-contained comparison dashboard from that history:

```bash
python3 benchmarks/benchmark_dashboard.py
```

The script parses the CSV and writes `benchmark-report.html`. It compares each mode's latest run against the previous run of the same mode, showing absolute values, percent change, spread/status, and a trend sparkline. Both the CSV directory and generated HTML are ignored by Git.

---

## Measured Numbers (GCC 16.2.1, `-O3 -mavx2 -mfma`, Ryzen 5 5500, 12 threads)

- **Full run (`n = 1 << 22`)**: Arrays are 32 MiB each, so memory traffic is RAM-bound.
- **Quick run (`--quick`, `n = 1 << 20`)**: Arrays are 8 MiB each. Dot/copy pairs sit at the 16 MiB L3 edge; three-array STREAM uses 24 MiB and spills L3. Numbers are cache-assisted, not purely in-cache.
- **Thread count matters**: `DOT_PAR` and `solve_batched_soa` report aggregate throughput across OpenMP threads. Always compare runs with the same `THREADS=` and `OPENMP=` header.

### Full Run (RAM-bound)

| Benchmark | Speed | Notes |
|---|---:|---|
| `PEAK_GFLOPS` (hardware ceiling) | **54.19 GFLOPS** | 8×4 AVX2 FMA lanes |
| `PEAK_COPY_GBPS` (STREAM copy) | **23.51 GB/s** | RAM-bound (spread 1.03) |
| `STREAM_AXPY` | **38.72 GB/s** | 2 reads + 1 write (spread 1.02) |
| `STREAM_NON_TEMPORAL_GBPS` (`assign_stream`) | **36.81 GB/s** | Skips cache on huge writes (spread 1.03) |
| `DOT_PAR` (12 threads, OpenMP) | **41.78 GB/s** | 1-thread `DOT_GBPS` = 39.74 GB/s |
| `DOT_REPRO` | **12.66 GB/s** | Bit-identical order (spread 1.02) |
| `MATVEC_NP64` | **48.29 GFLOPS** | Runtime size, 89% of peak (spread 1.00) |
| `MATVEC_FIXED_NP20` | **33.36 GFLOPS** | Compile-time size, 62% of peak (spread 1.01) |
| `SOLVE3_MELEM_S` (`solve_batched_soa<3>`) | **481.67 MElem/s** | Batched 3×3 solves across OpenMP threads (spread 1.11) |
| `SOLVE4_MELEM_S` (`solve_batched_soa<4>`) | **191.51 MElem/s** | Batched 4×4 solves across OpenMP threads (spread 1.11) |
| `SOLVE6_MELEM_S` (`solve_batched_soa<6>`) | **61.65 MElem/s** | Batched 6×6 solves across OpenMP threads (spread 1.06) |

### Quick Run (cache-assisted)

| Benchmark | Speed | Notes |
|---|---:|---|
| `PEAK_GFLOPS` (hardware ceiling) | **54.31 GFLOPS** | 8×4 AVX2 FMA lanes |
| `STREAM_AXPY` | **86.05 GB/s** | Cache-assisted (spread 1.24) |
| `DOT_PAR` (12 threads, OpenMP) | **350.50 GB/s** | 1-thread `DOT_GBPS` = 48.66 GB/s |
| `MATVEC_NP64` | **47.82 GFLOPS** | Runtime size, 88% of peak (spread 1.01) |
| `STREAM_NON_TEMPORAL_GBPS` (`assign_stream`) | **2.74 GB/s** | Don't use `assign_stream` for small arrays |

---

## Domain Benchmarks

In addition to `regression_bench`, three focused benchmark executables are built when `-DKEISAN_BUILD_BENCHMARKS=ON` is enabled:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_BENCHMARKS=ON
cmake --build build --target bench_core_reduce bench_tensor_views bench_sparse -j
./build/bench_core_reduce
./build/bench_tensor_views
./build/bench_sparse
```

| Target | Source | What It Measures |
|---|---|---|
| **`bench_core_reduce`** | [`benchmarks/bench_core_reduce.cpp`](../benchmarks/bench_core_reduce.cpp) | `WorkspaceArena` vs `std::vector`/`aligned_vector` scratch allocation and partial-overlap `assign`; `StridedSpan` (`stride=3`) vs contiguous `std::span` (`assign`, `sum`, `dot`); `sum`, `dot`/`dot_conj`, `norm_l1`, `norm_inf`, `reduce_min`, `reduce_max` across `FAST`, `REPRODUCIBLE`, `COMPENSATED`, and `*_parallel(FAST)` (`float`, `double`, `std::complex<double>`). |
| **`bench_tensor_views`** | [`benchmarks/bench_tensor_views.cpp`](../benchmarks/bench_tensor_views.cpp) | `matvec`, `matvec_static<16,16>`, `matvec_transposed`, and `MatrixView` (contiguous vs strided subview); `contract_axis_batched` along `Axis::X`/`Y`/`Z` (`N=4,6,8`, `float`/`double`) and `TensorView3D` overloads; `solve_batched_soa` vs amortized `lu_factor_batched_soa` + `lu_solve_batched_soa` (`N=4,8,16`); `transpose_aos_to_soa`/`transpose_soa_to_aos`, `gather`, and `scatter_add`. |
| **`bench_sparse`** | [`benchmarks/bench_sparse.cpp`](../benchmarks/bench_sparse.cpp) | `spmv` across 2D (`128×128`, `256×256`) and 3D (`32×32×32`) Laplacians (`float`/`double`, `uint32_t`/`size_t`); `JacobiPreconditioner`, `BlockJacobiPreconditioner(bs=4)`, and `Ilu0Preconditioner` setup/factorize/apply; `cg_solve` (2D SPD Laplacian) and `gmres_solve(30)` / `bicgstab_solve` (nonsymmetric 2D convection-diffusion) comparing unpreconditioned, Jacobi, BlockJacobi, and ILU(0) (ms/solve and iterations). |
| **`bench_roadmap_33`** | [`benchmarks/bench_roadmap_33.cpp`](../benchmarks/bench_roadmap_33.cpp) | §3.3 kernels: real serial/parallel & complex `ConjTrans` `gemm`, `contract_nd` (matricizable zero-copy & general packed), `matrix_free::cell_loop` + `even_odd_contract_axis` vs dense `contract_axis`, colored parallel `scatter_add`, `workstream_loop`, and runtime-`N` `batched_soa` (`N=4,16,40`). Optional Eigen 5.0 head-to-head comparisons when `-DKEISAN_BUILD_EIGEN_TESTS=ON`. |
| **`bench_peer_eigen`** | [`benchmarks/bench_peer_eigen.cpp`](../benchmarks/bench_peer_eigen.cpp) | Non-§3.3 Eigen 5.0 peer baselines: `kcore` fused 1D & complex expressions, `kreduce` (`sum`, `dot`, `norm_l2`), `sparse` (CSR `spmv`, `cg_solve`, `gmres_solve(30)`, `bicgstab_solve`), and `views` (`matvec`, `DiagonalView`, `TriangularView`, `SelfAdjointView`). Completely Eigen-free by default; enables Eigen 5.0 peers when `-DKEISAN_BUILD_EIGEN_TESTS=ON`. |

---

## §3.3 Roadmap Benchmarks (`bench_roadmap_33`)

Build and run with optional Eigen 5.0 head-to-head comparisons (reuses the existing `KEISAN_BUILD_EIGEN_TESTS` flag):

```bash
# Standalone keisan++ run
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_BENCHMARKS=ON -DKEISAN_ENABLE_AVX2=ON
cmake --build build --target bench_roadmap_33 -j
./build/bench_roadmap_33 --quick --threads 12

# With Eigen 5.0 head-to-head comparisons (real/complex GEMM & runtime-N LU solve)
cmake -B build-eigen -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_TESTS=ON -DKEISAN_BUILD_EIGEN_TESTS=ON \
    -DKEISAN_BUILD_BENCHMARKS=ON -DKEISAN_ENABLE_AVX2=ON
cmake --build build-eigen --target bench_roadmap_33 -j
./build-eigen/bench_roadmap_33 --threads 12
```

### §3.3 Measured Numbers (Clang 23.1.4, Release `-O3 -mavx2 -mfma`, `bench_roadmap_33 --quick --threads 12`, `OPENMP=1`, `EIGEN_BENCH=1`, `STATUS=OK`)

| Kernel | `keisan++` | Eigen 5.0 baseline | Notes |
|---|---:|---:|---|
| `gemm<double> 16x16x16 (serial)` | **16.512 GFLOP/s** | — | Small fast path (`min=0.0005 ms`, spread 1.24x) |
| `gemm<double> 128x128x128 (serial / par 12t)` | **44.697 / 88.449 GFLOP/s** | **88.938 GFLOP/s** | Blocked L1/L2/L3 & OpenMP (par spread 1.03x; Eigen spread 1.21x) |
| `gemm<double> 256x256x256 (serial / par 12t)` | **50.869 / 152.353 GFLOP/s** | **164.699 GFLOP/s** | Blocked L1/L2/L3 & OpenMP (par spread 1.02x; Eigen spread 1.92x) |
| `gemm<complex<double>> ConjTrans 128` | **43.646 GFLOP/s** | **79.076 GFLOP/s** | Planar real-SIMD micro-kernel vs `Eigen::adjoint` (`min=0.3844 ms` vs `0.2122 ms`) |
| `contract_nd matricizable (8,8,32)x(32,8,8)` | **66.534 GFLOP/s** | — | Zero-copy GEMM lowering (`min=0.0039 ms`, spread 1.25x) |
| `contract_nd general packed (8,32,8)x(8,32,8)` | **27.341 GFLOP/s** | — | Axis coalescing & contiguous pack (`min=0.0096 ms`, spread 1.08x) |
| `matrix_free::cell_loop (4^3, even_odd X)` | **8.476 Mcell/s** | — | Colored atomic-free DG sweep (`min=0.0604 ms`, spread 2.19x) |
| `dg contract_axis 3D p=6 X (dense)` | **16.336 GFLOP/s** | — | Dense axis contraction (`min=0.0006 ms`, spread 1.00x) |
| `dg even_odd_contract_axis 3D p=6 X` | **4.585 GFLOP/s** | — | Centrosymmetric split (effective GFLOP/s computed from full dense flop count; `min=0.0023 ms`, spread 1.00x) |
| `colored scatter_add (parallel)` | **17.680 GB/s** | — | Conflict-free `ColorPartitionView` (`min=0.1186 ms`, spread 1.65x) |
| `matrix_free::workstream_loop (ring)` | **231.491 Ment/s** | — | Deterministic splitter–worker–copier (`min=0.0177 ms`, spread 1.08x) |
| `batched_soa runtime solve / lu_factor / lu_solve (N=4, B=128)` | **34.235 Msolv/s / 38.374 Mfac/s / 67.847 Msolv/s** | **3.541 Msolv/s** | `Eigen5 PartialPivLU` loop (`min=0.0037 ms` solve vs `0.0361 ms`, spread 1.00x) |
| `batched_soa runtime solve / lu_factor / lu_solve (N=16, B=128)` | **2.293 Msolv/s / 2.307 Mfac/s / 6.358 Msolv/s** | **0.554 Msolv/s** | `Eigen5 PartialPivLU` loop (`min=0.0558 ms` solve vs `0.2312 ms`, spread 1.00x) |
| `batched_soa runtime solve / lu_factor / lu_solve (N=40, B=64)` | **0.220 Msolv/s / 0.180 Mfac/s / 0.909 Msolv/s** | **0.086 Msolv/s** | Exceeds legacy `N <= 32` ceiling (`min=0.2912 ms` solve vs `0.7454 ms`) |

---

## Non-§3.3 Eigen 5.0 Peer Benchmarks (`bench_peer_eigen`)

[`benchmarks/bench_peer_eigen.cpp`](../benchmarks/bench_peer_eigen.cpp) extends optional Eigen 5.0 peer comparisons (reusing `KEISAN_BUILD_EIGEN_TESTS`, zero runtime dependency added, completely Eigen-free by default) to `kcore`, `kreduce`, `sparse`, and `views`:

```bash
# Standalone keisan++ run (Eigen-free, KEISAN_BUILD_EIGEN_TESTS=OFF)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_BENCHMARKS=ON -DKEISAN_ENABLE_AVX2=ON
cmake --build build --target bench_peer_eigen -j
./build/bench_peer_eigen --quick --threads 12

# With Eigen 5.0 head-to-head peer comparisons
cmake -B build-eigen -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_TESTS=ON -DKEISAN_BUILD_EIGEN_TESTS=ON \
    -DKEISAN_BUILD_BENCHMARKS=ON -DKEISAN_ENABLE_AVX2=ON
cmake --build build-eigen --target bench_peer_eigen -j
./build-eigen/bench_peer_eigen --quick --threads 12
```

### Non-§3.3 Peer Measured Numbers (GCC 16.2.1, Release `-O3 -mavx2 -mfma`, `bench_peer_eigen --quick --threads 12`, `OPENMP=1`, `EIGEN_BENCH=1`, `STATUS=OK`)

| Module / Kernel | `keisan++` | Eigen 5.0 baseline | Notes |
|---|---:|---:|---|
| `kcore fused 1D expr (noalias)` | **116.348 GB/s** | **117.693 GB/s** | `N=65536`; `min=0.0180 ms` (1.21x) vs `0.0178 ms` (1.04x) |
| `kcore fused axpy 2.25*x + y (noalias)` | **105.517 GB/s** | **105.458 GB/s** | `N=65536`; `min=0.0149 ms` (1.01x) vs `0.0149 ms` (1.01x) |
| `kcore complex conj(a)*b + 0.5*a` | **61.163 GB/s** | **48.473 GB/s** | `N=65536`; `min=0.0514 ms` (1.01x) vs `0.0649 ms` (1.01x) |
| `kreduce::sum (FAST / REPRODUCIBLE)` | **29.826 / 5.432 GB/s** | **89.433 GB/s** | `N=262144`; `min=0.0703 / 0.3861 ms` vs `0.0234 ms` |
| `kreduce::dot (FAST / REPRODUCIBLE)` | **56.112 / 11.641 GB/s** | **123.291 GB/s** | `N=262144`; `min=0.0747 / 0.3603 ms` vs `0.0340 ms` |
| `kreduce::norm_l2 (FAST / REPRODUCIBLE)` | **5.356 / 2.848 GB/s** | **67.018 GB/s** | `N=262144`; `min=0.3915 / 0.7364 ms` vs `0.0313 ms` |
| `sparse::spmv 2D 128x128 (double/u32)` | **25.993 GB/s** | **84.970 GB/s** | `min=0.0502 ms` (1.18x) vs `0.0154 ms` (1.07x) |
| `sparse::cg_solve / +Jacobi (32x32)` | **0.544 ms (80 it) / 0.649 ms (80 it)** | **0.391 ms (79 it) / 0.294 ms (79 it)** | vs `Eigen5 CG Identity / Diagonal` |
| `sparse::gmres_solve(30) / +Jacobi (32x32)` | **0.996 ms (75 it) / 1.080 ms (75 it)** | — | Nonsymmetric conv-diff; Eigen core lacks GMRES (see BiCGSTAB below) |
| `sparse::bicgstab_solve / +Jacobi (32x32)` | **0.656 ms (46 it) / 0.731 ms (46 it)** | **0.384 ms (51 it) / 0.387 ms (51 it)** | vs `Eigen5 BiCGSTAB Identity / Diagonal` |
| `views::MatrixView matvec (128x128)` | **32.272 GFLOP/s** | **32.264 GFLOP/s** | `min=0.0010 ms` (1.01x) vs `0.0010 ms` (1.01x) |
| `views::DiagonalView matvec (N=65536)` | **116.436 GB/s** | **104.242 GB/s** | `min=0.0135 ms` (1.34x) vs `0.0151 ms` (1.03x) |
| `views::DiagonalView diagonal_solve (N=65536)` | **17.832 GB/s** | **88.668 GB/s** | `min=0.0882 ms` (1.02x) vs `0.0177 ms` (1.05x) |
| `views::DiagonalView left_scale (D*A, 128x128)` | **130.106 GB/s** | **108.417 GB/s** | `min=0.0020 ms` (1.01x) vs `0.0024 ms` (1.01x) |
| `views::DiagonalView right_scale (A*D, 128x128)` | **133.106 GB/s** | **96.904 GB/s** | `min=0.0020 ms` (1.01x) vs `0.0027 ms` (1.01x) |
| `views::TriangularView(L) matvec (128x128)` | **17.408 GFLOP/s** | **22.309 GFLOP/s** | `min=0.0009 ms` (1.01x) vs `0.0007 ms` (1.01x) |
| `views::TriangularView(L) solve (128x128)` | **9.468 GFLOP/s** | **11.224 GFLOP/s** | `min=0.0017 ms` (1.01x) vs `0.0015 ms` (1.01x) |
| `views::TriangularView(L) product L*B (128x32)` | **18.773 GFLOP/s** | **37.007 GFLOP/s** | `min=0.0281 ms` (1.00x) vs `0.0143 ms` (1.01x) |
| `views::SelfAdjointView(L) matvec (128x128)` | **25.225 GFLOP/s** | **24.816 GFLOP/s** | `min=0.0013 ms` (1.01x) vs `0.0013 ms` (1.01x) |
| `views::SelfAdjointView(L) product S*B (128x32)` | **19.166 GFLOP/s** | **46.493 GFLOP/s** | `min=0.0547 ms` (1.00x) vs `0.0226 ms` (1.03x) |

---

## SIMD Math 4-Way Benchmark (`simd_math_bench`)

[`benchmarks/simd_math_bench.cpp`](../benchmarks/simd_math_bench.cpp) benchmarks lane-wise batch SIMD math (`exp`, `exp2`, `expm1`, `log`, `log2`, `log1p`, `pow`, `sin`, `cos`, `tan`, `sincos`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `erf`, `erfc`, `lgamma`, `tgamma`) for `float` and `double` against `std::*`, with optional `xsimd` (`cmake/Xsimd.cmake`) and `SLEEF` (`cmake/Sleef.cmake`) 3-way / 4-way comparison:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DKEISAN_BUILD_BENCHMARKS=ON \
    -DKEISAN_BUILD_XSIMD_BENCH=ON \
    -DKEISAN_BUILD_SLEEF_BENCH=ON
cmake --build build --target simd_math_bench -j
./build/simd_math_bench --csv benchmarks/results/simd_math_4way.csv
python3 benchmarks/simd_math_dashboard.py benchmarks/results/simd_math_4way.csv -o simd-math-benchmark.html
```

Without `KEISAN_BUILD_XSIMD_BENCH` / `KEISAN_BUILD_SLEEF_BENCH`, `simd_math_bench` builds cleanly as a 2-way `keisan++` vs `std::*` benchmark. Generated CSVs and HTML dashboards are ignored by Git.
