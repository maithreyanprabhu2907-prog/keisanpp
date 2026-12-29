<p align="center">
  <img src="docs/assets/keisanpp-logo.jpg" alt="keisan++ logo" width="420" />
</p>

<h1 align="center"><code>keisan++</code> (<code>keisan</code>)</h1>

<p align="center">
  <img src="docs/assets/keisanpp-icon.jpg" alt="keisan++ icon" width="24" />&nbsp;
  <a href="https://github.com/maithreyanprabhu2907-prog/keisanpp/actions/workflows/ci.yml"><img src="https://github.com/maithreyanprabhu2907-prog/keisanpp/actions/workflows/ci.yml/badge.svg" alt="C++26 GCC 16 CI" /></a>
</p>

**A header-only C++20 vector, tensor, & sparse linear algebra library with zero-allocation hot loops** powered by portable `std::simd` (C++26) / SIMD fallbacks, OpenMP, and SYCL-compatible expression templates.

Allocation scope is explicit: pre-sized destinations, caller-provided scratch spans, and `WorkspaceArena` paths perform no hidden heap allocation, while owning setup/analyze operations allocate their persistent storage, partial-overlap fallbacks above the stack threshold allocate unless `KEISAN_STRICT_ZERO_MALLOC` is defined, and `WorkspaceArena` throws if its caller-provided capacity is exhausted. See [docs/sparse.md](docs/sparse.md) and [docs/views.md](docs/views.md) for the exact per-operation contracts.

![keisan++ Architecture](docs/architecture.svg)

---

## 30-Second Quickstart (C++20+)

`keisan++` umbrella entry header: [include/keisan/keisan.hpp](include/keisan/keisan.hpp) (includes [kcore.hpp](include/keisan/kcore.hpp), [kmem.hpp](include/keisan/kmem.hpp), [ksimd.hpp](include/keisan/ksimd.hpp), [kreduce.hpp](include/keisan/kreduce.hpp), [gemm.hpp](include/keisan/gemm.hpp), [ktensor.hpp](include/keisan/ktensor.hpp), [views.hpp](include/keisan/views.hpp), [matrix_free.hpp](include/keisan/matrix_free.hpp), and [sparse.hpp](include/keisan/sparse.hpp)).

```cpp
#include <keisan/keisan.hpp>
#include <iostream>

int main() {
    using namespace keisan::ops; // enables +, -, *, /, <<= on std::vector/span/array/scalars

    keisan::aligned_vector<double> u(1024, 1.0), f(1024, 2.0), out(1024);
    keisan::assign(out, u + 0.5 * f); // single fused SIMD loop, 0 allocations (or: out <<= u + 0.5 * f)

    // Qualified named calls work without `using namespace keisan::ops;`
    // (e.g. keisan::assign(out, keisan::fma(0.5, f, u))).
    double energy = keisan::dot(out, out);              // portable SIMD/FMA reduction
    double repro  = keisan::sum_reproducible(out);      // bit-identical pairwise tree sum
    std::cout << "energy=" << energy << " repro=" << repro << "\n";
}
```

> **Note:** `out = expr` is not supported for `std::vector` (`operator=` is member-only); use `keisan::assign(out, expr)` or `out <<= expr`.

### Build & Test with CMake + CTest
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_EXAMPLES=ON -DKEISAN_BUILD_BENCHMARKS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/01_fused_expressions
./build/regression_bench --quick
```

> **Compiler requirement**: C++20 baseline (optional C++23 `std::mdspan` interop and C++26 `<simd>` acceleration on GCC 16+). Pass `-DKEISAN_NO_INTRINSICS` to compile pure portable scalar loops without `<simd>`. CI builds and runs CTest on all configurations, and builds and runs all five `examples/` (`01_fused_expressions`..`05_repro_openmp`) on Release builds.

---

## Documentation Wiki

Start at the **[Wiki Home](docs/Home.md)** or jump straight to a page:

| Page | Covers |
|---|---|
| **[Wiki Home](docs/Home.md)** | 15-second overview, architecture diagram, and module map |
| **[Setup & CMake](docs/Setup.md)** | `FetchContent`, `add_subdirectory`, `find_package`, OpenMP, AVX2 flags |
| **[API Cheatsheet](docs/Cheatsheet.md)** | 1-page raylib-style reference of every function and type |
| **[Curated Examples](docs/Examples.md)** | Copy-pasteable recipes + [runnable programs](examples/) |
| **[🟦 `kcore`](docs/kcore.md)** | Vector math (`+`, `-`, `*`, `/`, `fma`, `clamp`, `sin`), `evaluator_traits`, `keisan::noalias(dst)`, and assignment |
| **[🟩 `kmem`](docs/kmem.md)** | `aligned_vector`, `StridedSpan`, `MatrixView`, `TensorView3D`, and `WorkspaceArena` |
| **[🟨 `kreduce`](docs/kreduce.md)** | Fast or bit-identical `sum`, `dot`, `dot_conj`, `norm_l2`, `reduce_min`, `reduce_max` |
| **[🟧 `ktensor`](docs/ktensor.md)** | `matvec*`, 3D `contract_axis*`, `contract_nd`, batched $N\times N$ solvers, `gather`/`scatter_add` |
| **[🧱 `gemm`](docs/gemm.md)** | Cache-blocked Level-3 BLAS GEMM and L1/L2/L3 cache-panel packing micro-kernels |
| **[🕸️ `matrix_free`](docs/matrix_free.md)** | Cell-batching, exact deterministic graph coloring, and interior/boundary face-integral scheduler |
| **[🟪 `ksimd`](docs/ksimd.md)** | C++20/26 backends (AVX-512/AVX2/SSE2/NEON/`std::simd`), SIMD integers, `float16_t`/`bfloat16_t`, complex helpers, and batch SIMD math |
| **[👁️ `views`](docs/views.md)** | `MatrixView`, `TensorView3D`, `TensorViewND`/`DynTensorView`, lazy N-D broadcasting, structured views (`Diagonal`/`Triangular`/`SelfAdjoint`), `noalias`, and `std::mdspan` interop |
| **[🕸️ `sparse`](docs/sparse.md)** | CSR `spmv`, preconditioners, and Krylov solvers |
| **[Benchmarks](docs/Benchmarks.md)** | `regression_bench` throughput numbers and how to run it |
| **[Verification](docs/Verification.md)** | Eigen differential suite and formal assurance gates |
| **[Examples](examples/)** | 5 short runnable programs (`01_fused_expressions` .. `05_repro_openmp`) |

---

## Repository Layout

```text
include/keisan/keisan.hpp          Umbrella header-only C++20 library (includes all modules below)
include/keisan/kcore.hpp           Expression templates, AST nodes, evaluator_traits, noalias, assign*, elementwise math (core/)
include/keisan/kmem.hpp            aligned_vector, WorkspaceArena, StridedSpan (mem/)
include/keisan/ksimd.hpp           Portable SIMD backends (AVX-512/AVX2/SSE2/NEON/std::simd), integers, half, complex, batch math (simd/, config/)
include/keisan/kreduce.hpp         ReductionPolicy (FAST / REPRODUCIBLE), sum/dot/norm_*/reduce_* (reduce/)
include/keisan/gemm.hpp            Cache-blocked Level-3 BLAS GEMM & L1/L2/L3 packing micro-kernels (gemm/)
include/keisan/ktensor.hpp         matvec*, contract_axis*, contract_nd, batched NxN solvers, gather/scatter_add (tensor/)
include/keisan/views.hpp           MatrixView, TensorView3D, TensorViewND/DynTensorView, lazy N-D exprs, structured views, std::mdspan interop (views/)
include/keisan/matrix_free.hpp     Cell-batching, exact coloring & face-integral matrix-free scheduler (matrix_free/)
include/keisan/sparse.hpp          CSR matrices, spmv, Jacobi/BlockJacobi/ILU(0) preconditioners, cg/gmres/bicgstab solvers (sparse/)
examples/                          Runnable micro-examples (01..05)
tests/                             GoogleTest suites (contracts, unit, differential, death, fuzz, e2e, package_consumer)
benchmarks/                        regression_bench, bench_*, simd_math_bench (optional xsimd/SLEEF 4-way), HTML dashboards
scripts/                           verify_math_coefficients.py (256-bit MPFR coefficient check)
docs/                              In-repo Git Wiki (Home, Setup, Cheatsheet, kcore..ksimd, Benchmarks)
CMakeLists.txt                     C++20 build, CTest targets, and install/export rules
```
