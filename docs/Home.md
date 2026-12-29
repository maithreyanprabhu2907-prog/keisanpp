> **Wiki:** **Home** · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🧱 gemm](gemm.md) · [🧩 matrix_free](matrix_free.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# `keisan++` (`keisan`) Wiki

**Fast, zero-allocation hot-loop C++20 vector, small-matrix, and sparse math** in modular header-only form: umbrella [`include/keisan/keisan.hpp`](../include/keisan/keisan.hpp) includes [`kcore.hpp`](../include/keisan/kcore.hpp), [`kmem.hpp`](../include/keisan/kmem.hpp), [`ksimd.hpp`](../include/keisan/ksimd.hpp), [`kreduce.hpp`](../include/keisan/kreduce.hpp), [`gemm.hpp`](../include/keisan/gemm.hpp), [`ktensor.hpp`](../include/keisan/ktensor.hpp), [`views.hpp`](../include/keisan/views.hpp), [`matrix_free.hpp`](../include/keisan/matrix_free.hpp), and [`sparse.hpp`](../include/keisan/sparse.hpp).

Write normal math like `keisan::assign(out, a + 0.5 * b)` (or `out <<= a + 0.5 * b`) with `using namespace keisan::ops;`. It runs in one SIMD loop without hidden allocation as long as outputs are pre-sized or scratch/`WorkspaceArena` storage is provided; owning preconditioner setup/analyze and partial-overlap scratch fallbacks allocate according to the scoped contracts in [sparse.md](sparse.md) and [views.md](views.md), and `KEISAN_STRICT_ZERO_MALLOC` rejects internal fallback allocations. The library works with OpenMP and SYCL.

![keisan++ Architecture](architecture.svg)

---

## Modules

| Module | What it does | Page |
|---|---|---|
| 🟦 **`kcore`** | Vector math (`+`, `-`, `*`, `/`, `fma`, `clamp`, `sin`, `sqrt`), `evaluator_traits`, `noalias`, and fast assignment | [kcore.md](kcore.md) |
| 🟩 **`kmem`** | 64-byte aligned vectors, `StridedSpan`, and scoped `WorkspaceArena` | [kmem.md](kmem.md) |
| 🟨 **`kreduce`** | Fast, bit-identical, or compensated `sum`, `dot`, `dot_conj`, `norm_*`, `reduce_min`/`reduce_max` | [kreduce.md](kreduce.md) |
| 🟧 **`ktensor`** | Small matrix-vector, 3D/N-D tensor contractions, `SoaBatchView`/`SoaLuWorkspace`, batched $N\times N$ solvers | [ktensor.md](ktensor.md) |
| 🧱 **`gemm`** | Cache-blocked Level-3 BLAS GEMM and L1/L2/L3 cache-panel packing micro-kernels | [gemm.md](gemm.md) |
| 🧩 **`matrix_free`** | Cell-batching, exact deterministic graph coloring, and interior/boundary face-integral scheduler | [matrix_free.md](matrix_free.md) |
| 🟪 **`ksimd`** | AVX-512/AVX2/SSE2/NEON/`std::simd` backends, SIMD integers, `float16_t`/`bfloat16_t`, complex helpers, and batch SIMD math | [ksimd.md](ksimd.md) |
| 👁️ **`views`** | `MatrixView`, `TensorView3D`, `TensorViewND`/`DynTensorView`, lazy N-D broadcasting, structured views, `noalias`, and `std::mdspan` interop | [views.md](views.md) |
| 🕸️ **`sparse`** | CSR `spmv`, `Jacobi`/`BlockJacobi`/`ILU(0)` preconditioners, `cg_solve`, `gmres_solve`, `bicgstab_solve` | [sparse.md](sparse.md) |

---

## How it works (in 15 seconds)

1. **Write the math:** `a + 0.5 * b` doesn't run a loop or allocate a temp vector yet.
2. **Run it once:** `keisan::assign(out, a + 0.5 * b)` evaluates the whole formula in one fast pass.
3. **Reuse memory:** Use `aligned_vector` or `WorkspaceArena` so your hot loops never call `malloc`.

---

## Other Pages

- **[Setup](Setup.md)** — Add `keisan++` to CMake (`FetchContent`, `add_subdirectory`, `find_package`).
- **[Cheatsheet](Cheatsheet.md)** — 1-page lookup table of every function.
- **[Examples](Examples.md)** — Curated copy-pasteable recipes (and [runnable programs](../examples/)).
- **[Benchmarks](Benchmarks.md)** — Speed numbers and how to run `regression_bench`.
- **[Verification](Verification.md)** — GoogleTest differential suite in `tests/differential/eigen/` (cross-checked against Eigen 5.0.0), plus the formal assurance suite in `verification/`.
