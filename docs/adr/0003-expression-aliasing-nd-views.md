# ADR 0003: Expression Templates, Aliasing Control, N-D Views, and Structured Views

**Status:** Accepted  
**Date:** 2026-12-26  
**Context:** [peer-libraries-comparison.md](../research/peer-libraries-comparison.md) (§3.2) | Issue #62 | [ADR 0001](0001-seam-aligned-hybrid-assurance.md) | [ADR 0002](0002-simd-scope-expansion.md)

## Decisions

1. **Lightweight Evaluator Traits on the Existing AST (no `CoreEvaluators` Layer)**
   - Keep `keisanpp`'s `TriviallyCopyable`, SYCL-capturable, zero-allocation `eval_simd` AST (`VecRef`, `OwnedVecLeaf`, `ScalarVal`, `UnaryExpr`, `BinExpr`, `TernaryExpr`).
   - Extend it with lightweight compile-time evaluator traits (contiguity, unit inner stride, alignment/unroll/cost hints) rather than introducing an Eigen-style `CoreEvaluators` pipeline.

2. **Explicit `keisan::noalias(dst)` Proxy**
   - Retain safe runtime overlap classification (`None` / `Exact` / `Partial`) and scratch-backed partial-overlap evaluation as the default.
   - Provide an opt-in `keisan::noalias(dst)` proxy that skips runtime overlap classification, preserves destination capacity/shape validation, and asserts disjointness and non-overflow via `detail::check_disjoint_range` and `detail::strided_span_byte_size_checked` in checked debug builds via `KEISAN_ASSERT_NO_ALIAS` (zero overhead under `KEISAN_NO_CHECKS` / `NDEBUG`).
   - Settled `noalias` target surface (from #62): `MatrixView`, `TensorView3D`, `TensorViewND`, `DynTensorView`, `matvec`, `gemm`, `contract_axis`, and `contract_nd` (in addition to 1D `std::vector`, `std::array`, `std::span`, and `StridedSpan`).

3. **Canonical Arbitrary-Rank Views in `views/`**
   - Promote `TensorViewND<T, Rank>` and `DynTensorView<T>` out of `include/keisan/tensor/contract_nd.hpp` into `include/keisan/views/tensor_view_nd.hpp` as the canonical arbitrary-rank view types exposed by `include/keisan/views.hpp`.
   - Keep backwards-compatible re-inclusion from `include/keisan/tensor/contract_nd.hpp` (and therefore `include/keisan/ktensor.hpp`) so existing consumers compile unchanged.
   - Break the `views/checks.hpp` ↔ `ktensor.hpp` include cycle by moving `#include "../ktensor.hpp"` out of `views/checks.hpp` and into `views/view_ops.hpp`, and by using `detail::checked_size_mul` / `detail::checked_size_add` from `core/ast.hpp` instead of `gemm/pack.hpp`.

4. **`MatrixView` and `TensorView3D` as Fast Paths with Explicit N-D Conversion**
   - Keep `MatrixView` (2D row-major, unit column stride) and `TensorView3D` (3D x-fastest, unit x stride) as specialized unit-stride fast paths with their existing implicit const and static-to-dynamic conversions unchanged.
   - Provide explicit conversions (`view_as_nd()` member methods and `explicit` converting constructors on `TensorViewND`) preserving const-qualification, extents, and strides with zero heap allocation and zero overload ambiguity with `matvec`, `contract_axis`, `gemm`, or `contract_nd`:
     - **`MatrixView::view_as_nd()` -> `TensorViewND<T, 2>`:** extents `(rows, cols)` and strides `(row_stride, 1)`, so `nd(r, c) == mv(r, c)`.
     - **`TensorView3D::view_as_nd()` -> `TensorViewND<T, 3>`:** extents `(nx, ny, nz)` and strides `(1, stride_y, stride_z)`, so `nd(x, y, z) == tv(x, y, z)`. (Note: `TensorView3D::to_mdspan()` uses `(z, y, x)` row-major order; `view_as_nd()` intentionally preserves `TensorView3D::operator()(x, y, z)` axis ordering so indexing matches directly.)

5. **Compile-Time-Rank Lazy N-D Expressions, Strided Ops & Broadcasting**
   - Use `TensorViewND<T, Rank>` as the primary target for future lazy N-D expressions and NumPy-style broadcasting (preserving `TriviallyCopyable`, SYCL-capturable, zero-alloc AST nodes).
   - Provide strided operations and non-lazy/fallback assignment for runtime-rank `DynTensorView<T>`.
   - Settled pillar-2 strided view operation set (from #62): `slice`, negative-stride `reverse`, `permute`/`transpose`, `reshape`, `squeeze`/`unsqueeze`, and bidirectional C++23 `std::mdspan` interop.

6. **Dense-Backed Structured Matrix Views & Explicit Solve Statuses**
   - Add non-owning structured matrix views (`DiagonalView`, `TriangularView`, `SelfAdjointView` for symmetric and optional Hermitian complex) backed by dense views.
   - Structured solves (`diagonal_solve`, `triangular_solve`) return explicit status codes (`ok` / `singular` / `non_finite`) and leave output untouched on a failing pivot, consistent with [GLOSSARY.md](../../GLOSSARY.md).

7. **Pure `noexcept`, Zero-Malloc N-D Validation Leaf Seam**
   - Extract N-D shape-product overflow, stride-span overflow (including negative strides without signed overflow UB), shape/stride rank matching, non-empty null-pointer checks, contiguous stride computation (returning `overflow` rather than saturating to `PTRDIFF_MAX`), and linear-offset calculation into pure `[[nodiscard]] constexpr ... noexcept` leaf helpers in `include/keisan/views/checks.hpp`.

8. **Explicitly Deferred / Out of Scope**
   - Blaze-style row-padding / layout-padding containers.
   - Stack-allocated fixed-shape owning N-D container (`FixedTensor`).
   - Python / NumPy adaptor (`nanobind` / `pybind11` bridge).
   - External BLAS / LAPACK bridge (intentional non-goal per peer comparison §4A).

## Delivery Order

1. **#63 (this ADR & prefactor):** Promote `TensorViewND` / `DynTensorView` into `views/`, break the include cycle, extract pure N-D leaf checks, add explicit `view_as_nd()` / converting constructors, SeaHorn and Alive2 harnesses.
2. **#64:** Evaluator traits and `keisan::noalias(dst)` for 1D expressions.
3. **#65–#67:** General N-D strided ops (`slice`, negative-stride `reverse`, `permute`/`transpose`, `reshape`, `squeeze`/`unsqueeze`, bidirectional C++23 `std::mdspan` interop), unified `noalias` across views/ops (`MatrixView`, `TensorView3D`, `TensorViewND`, `DynTensorView`, `matvec`, `gemm`, `contract_axis`, `contract_nd`), lazy N-D broadcasting.
4. **#68–#70:** `DiagonalView`, `TriangularView`, `SelfAdjointView`.
5. **#71:** End-to-end integration, fuzzing, verification manifests, and comparison doc update.

## Consequences & Alignment with ADR 0001

- **No conflict with ADR 0001.** The pure `noexcept` zero-malloc leaf seam matches ADR 0001 layer 1 directly, keeping `KEISAN_THROW_OR_ABORT` and `std::span`/`mdspan` wrappers thin.
- **Verification impact:**
  - Unbounded CHC invariants (`sea pf`, `Proved` tier per [GLOSSARY.md](../../GLOSSARY.md)) cover `seahorn_kmem`, `seahorn_views`, `seahorn_kcore`, and `seahorn_kcore_overlap`.
  - N-D bounds/overflow/null-pointer and `noalias` precondition leaf kernels (`seahorn_views_nd.cpp`, `seahorn_views_nd_offset.cpp`, `seahorn_noalias.cpp`) are checked with SeaHorn bounded-safety BMC (`sea bpf --with-arith-overflow=true --bmc=opsem --bound=6`) including non-vacuity `sat` checks; bounded BMC is distinct from unbounded CHC `Proved` evidence.
  - Contiguous N-D linear-offset calculation vs scalar Horner reference (`nd_offset_equiv.cpp`) and checked vs `noalias` SIMD assign/compound loops (`noalias_assign_equiv.cpp`) are checked with Alive2 (`alive-tv`, `Equivalence-Checked` tier) under `-fno-fast-math -ffp-contract=off`.
  - Unit tests, contract tests, `KEISAN_STRICT_ZERO_MALLOC`, ASan+UBSan+LSan, Clang TSan, and the full 18-target macro matrix remain required (`Tested` tier) with zero warning or analyzer suppressions.
- **Licensing & dependencies:** 100% header-only, zero external dependencies, compatible with AGPLv3 + commercial dual-licensing.
