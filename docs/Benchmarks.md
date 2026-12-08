> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · **Benchmarks** · [Verification](Verification.md)

# Benchmarks & Roofline

`keisan++` ships with [`benchmarks/regression_bench.cpp`](../benchmarks/regression_bench.cpp) to check both speed and correctness.

---

## Run It

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_BENCHMARKS=ON -DCMAKE_CXX_FLAGS="-O3 -mavx2 -mfma"
cmake --build build --target regression_bench -j
./build/regression_bench --quick
```

Every run checks:
- **`MUTATION=OK`** — Output buffers were actually written (compiler didn't optimize the loop away).
- **`IMPOSSIBLE_COUNT=0`** — Numbers stay within the CPU's physical hardware limits.
- **Accuracy** — Results match a plain scalar reference before timing starts.

---

## Measured Numbers (GCC 16.2.1, `-O3 -mavx2 -mfma`, Ryzen 5 5500)

- **Full run (`n = 1 << 22`)**: Arrays exceed the 16 MB L3 cache, so speed is limited by RAM bandwidth.
- **Quick run (`--quick`, `n = 1 << 20`)**: Arrays fit in L3 cache.

### Full Run (RAM-bound)

| Benchmark | Speed | Notes |
|---|---:|---|
| `PEAK_GFLOPS` (hardware ceiling) | **54.29 GFLOPS** | 8×4 AVX2 FMA lanes |
| `PEAK_COPY_GBPS` (STREAM copy) | **25.73 GB/s** | RAM-bound |
| `STREAM_AXPY` | **40.20 GB/s** | 2 reads + 1 write |
| `STREAM_NON_TEMPORAL_GBPS` (`assign_stream`) | **38.20 GB/s** | Skips cache on huge writes |
| `DOT_PAR` (12 threads, OpenMP) | **29.19 GB/s** | Multi-core RAM-saturated |
| `DOT_REPRO` | **15.58 GB/s** | Bit-identical order |
| `MATVEC_NP64` | **24.48 GFLOPS** | Runtime size |
| `MATVEC_FIXED_NP20` | **21.43 GFLOPS** | Compile-time size |
| `SOLVE3_MELEM_S` (`solve_batched_soa<3>`) | **207.62 MElem/s** | Batched 3×3 solves |
| `SOLVE4_MELEM_S` (`solve_batched_soa<4>`) | **61.68 MElem/s** | Batched 4×4 solves |
| `SOLVE6_MELEM_S` (`solve_batched_soa<6>`) | **15.57 MElem/s** | Batched 6×6 solves |

### Quick Run (L3-cache-bound)

| Benchmark | Speed | Notes |
|---|---:|---|
| `PEAK_GFLOPS` (hardware ceiling) | **54.41 GFLOPS** | 8×4 AVX2 FMA lanes |
| `STREAM_AXPY` | **86.61 GB/s** | Fits in L3 cache |
| `DOT_PAR` (12 threads, OpenMP) | **211.53 GB/s** | Multi-core in L3 cache |
| `STREAM_NON_TEMPORAL_GBPS` (`assign_stream`) | **2.66 GB/s** | Don't use `assign_stream` for small arrays |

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
