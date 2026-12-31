> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · **🧱 gemm** · [🧩 matrix_free](matrix_free.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🧱 `gemm` — Cache-Blocked Level-3 BLAS GEMM

[`include/keisan/gemm.hpp`](../include/keisan/gemm.hpp) (backed by `include/keisan/gemm/{pack,micro_kernel,gemm}.hpp`) provides general Level-3 BLAS matrix-matrix multiplication:

$$C \leftarrow \alpha \, \mathrm{op}(A)\,\mathrm{op}(B) + \beta \, C$$

with GEBP-style L1/L2/L3 cache-panel packing (`pack_panel_a`, `pack_panel_b`) and SIMD micro-kernels (`gemm_micro_kernel_simd`, scalar tail fallback).

---

## API

| Symbol | Purpose |
|---|---|
| `Transpose` | `Transpose::NoTrans`, `Transpose::Trans`, or `Transpose::ConjTrans` (complex conjugate transpose) |
| `GemmBlockParams` | Block geometry `{mr, nr, mc, kc, nc}` (defaults target ~32 KiB L1, ~256 KiB L2, ~2 MiB L3) |
| `default_gemm_block_params<T>()` | Returns architecture/type-appropriate default blocking parameters |
| `gemm_scratch_size<T>(m, n, k, params [, max_threads])` | Computes exact packed-panel scratch capacity in elements of `T` (single- or multi-thread) |
| `gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, scratch [, params [, max_threads]])` | Zero-allocation overload using caller `std::span<T>` scratch (supports ISA-tuned real, planar real-SIMD `std::complex`, small-GEMM fast path, and OpenMP parallel tiles) |
| `gemm(..., WorkspaceArena& arena [, params [, max_threads]])` | Zero-allocation overload using a scoped `WorkspaceArena` |
| `gemm(..., params)` | Convenience overload using a stack panel buffer up to 8192 elements, then temporary heap panels (or tiny in-stack blocks under `KEISAN_STRICT_ZERO_MALLOC`) |

`MatrixView` overloads (including `keisan::noalias(C)`) live in [`include/keisan/views/view_ops.hpp`](../include/keisan/views/view_ops.hpp) and are documented in [views.md](views.md).

---

## Validation & Aliasing

- Checks dimensions, leading dimensions, and panel buffer arithmetic (`checked_size_mul` / `checked_size_add`) when `KEISAN_NO_CHECKS` is undefined; throws `std::overflow_error` or `std::invalid_argument` (or aborts under `KEISAN_NO_EXCEPTIONS`).
- `m == 0 || n == 0` is a no-op; `k == 0 || alpha == 0` scales `C` by `beta`.
- `C` overlapping `A` or `B` is handled safely via a temporary buffer (`STACK_TMP_CAP = 1024`, then heap unless `KEISAN_STRICT_ZERO_MALLOC`); `keisan::noalias(C)` skips overlap detection and debug-asserts disjointness.
