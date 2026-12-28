> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · **👁️ views** · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# `views.hpp` — Non-Owning 2D/3D/N-D Views, Broadcasting, Structured Views & `std::mdspan`

[`include/keisan/views.hpp`](../include/keisan/views.hpp) provides non-owning 2D, 3D, arbitrary-rank N-D, and structured matrix views with compile-time static-extent propagation, lazy N-D broadcasting, `keisan::noalias(dst)` fast paths, and optional C++23 `std::mdspan` interoperability. Creating a view never allocates; view operations with preallocated outputs and no partial aliasing never allocate.

---

## Validation and Preconditions

View **constructors** and transformation operations validate their arguments whenever `KEISAN_NO_CHECKS` is not defined: invalid dimensions, overflow, non-positive strides (where required), null data for non-empty extents, rank/shape mismatches, invalid axes/permutations, non-contiguous reshapes, or span sizes smaller than the view throw `std::invalid_argument`, `std::length_error`, `std::out_of_range`, or `std::logic_error` (or abort when `KEISAN_NO_EXCEPTIONS` is defined). `subview()`, `span()`, `view_as_nd()`, and `to_mdspan()` related conversions validate under the same rule (including `stride <= PTRDIFF_MAX` narrowing checks on `view_as_nd()`). These checks do not depend on `NDEBUG` and remain active in Release builds.

Element accessors — `MatrixView::operator()`, `row()`, `col()`, `TensorView3D::operator()`, `slice_z()`, `pencil_*()`, and `TensorViewND::operator()` — are `noexcept` precondition-only operations: indices and offsets must be in bounds and the view's data pointer non-null for non-empty extents. They contain debug-only `assert`s that disappear under `NDEBUG`; violating a precondition is undefined behavior in every configuration. `col()` and `pencil_*()` construct their returned `StridedSpan` from view metadata already validated by the owning view constructor, so they remain `noexcept`; direct `StridedSpan` construction and `subspan()` are checked as described in [kmem.md](kmem.md).

Defining `KEISAN_NO_CHECKS` disables all constructor/subview/span validation too; the caller then owns every precondition above.

---

## Types

| Type | Layout & Purpose |
|---|---|
| `MatrixView<T, Rows = std::dynamic_extent, Cols = std::dynamic_extent>` | Row-major 2D unit-col-stride view (`row_stride >= cols`). Element `(r, c)` is at `data[r * row_stride + c]`. Explicit `view_as_nd()` yields `TensorViewND<T, 2>` with extents `(rows, cols)` and strides `(row_stride, 1)`. |
| `TensorView3D<T, Nx = std::dynamic_extent, Ny = std::dynamic_extent, Nz = std::dynamic_extent>` | 3D unit-X-stride view in **X-fastest, Z-slowest** order (`x + y * stride_y + z * stride_z`). Explicit `view_as_nd()` yields `TensorViewND<T, 3>` with extents `(nx, ny, nz)` and strides `(1, stride_y, stride_z)` preserving `nd(x, y, z) == tv(x, y, z)`. |
| `TensorViewND<T, Rank>` | Canonical compile-time-rank arbitrary-stride N-D view (`TriviallyCopyable`, signed `std::ptrdiff_t` strides supporting negative strides). Target for lazy N-D expressions and broadcasting. |
| `DynTensorView<T>` | Canonical runtime-rank arbitrary-stride N-D view (`std::span`-backed shape/strides, zero heap allocation). Supports strided ops and direct (non-lazy) assignment. |
| `DiagonalView<T, Extent = std::dynamic_extent>` | Non-owning dense-backed diagonal view wrapping `std::span`, `std::vector`, `std::array`, or `StridedSpan` (real and `std::complex`). |
| `TriangularView<MatView, Mode>` | Non-owning view over `Lower`, `Upper`, `UnitLower`, or `UnitUpper` triangle of a square `MatrixView` (real and `std::complex`). Reads strictly from the referenced triangle (never opposite triangle or unit diagonal). |
| `SelfAdjointView<MatView, Mode, Hermitian>` | Non-owning view over `Lower` or `Upper` triangle of a square `MatrixView` (real symmetric or `std::complex` Hermitian with real diagonal projection). Reads strictly from the referenced triangle. |
| `StructuredSolveStatus` | Shared `enum class` (`ok`, `singular`, `non_finite`) returned by `diagonal_solve` and `triangular_solve`. `non_finite` takes precedence over `singular`; failing solves leave output untouched. |

`MatrixView` and `TensorView3D` implicitly convert from mutable `T` to `const T` and from static extents to `std::dynamic_extent`; converting to `TensorViewND` is explicit (`view_as_nd()` / explicit converting constructors). When `KEISAN_HAS_STD_MDSPAN` is defined (`<mdspan>`), `MatrixView`, `TensorView3D`, `TensorViewND`, and `DynTensorView` support bidirectional `std::mdspan` interop (`layout_right`, `layout_left`, and `layout_stride` for N-D views).

---

## Operations

### 2D, 3D & N-D Tensor Operations

- **`matvec(matrix, input_vec, output_vec [, scratch | arena])`**
- **`matvec_transposed(matrix, input_vec, output_vec [, scratch | arena])`**
- **`gemm(A, B, C [, alpha, beta, scratch | arena])`**
- **`contract_axis<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor [, scratch | arena])`**
- **`contract_axis_batched<AxisDir, OutDim, InDim>(op_matrix, in_tensors, out_tensors [, scratch | arena])`**
- **`contract_nd(A, axes_A, B, axes_B, C [, scratch | arena])`**
  - All accept `keisan::noalias(dst)` as the destination argument to skip runtime overlap detection and assert disjointness via `KEISAN_ASSERT_NO_ALIAS` / `KEISAN_ASSERT_ND_NO_ALIAS` in checked debug builds (zero overhead under `KEISAN_NO_CHECKS` / `NDEBUG`).
  - Non-`noalias` callers retain full runtime overlap protection via `with_overlap_scratch` (stack buffer up to 1024 elements on host / 128 on SYCL device, then caller `scratch` / `WorkspaceArena`, then heap fallback unless `KEISAN_STRICT_ZERO_MALLOC`).

### Strided N-D View Ops & Lazy Broadcasting (`views/tensor_view_nd.hpp`, `views/nd_expr.hpp`)

- **Zero-allocation view transforms** on both `TensorViewND<T, Rank>` and `DynTensorView<T>`:
  - `slice` (including empty slices and step), `reverse` (negative `std::ptrdiff_t` strides), `permute` / `transpose`, contiguous/overflow-checked `reshape`, `squeeze`, `unsqueeze`.
  - `TensorViewND<T, Rank>` stays `TriviallyCopyable` / SYCL-compatible after transformations.
- **Lazy N-D broadcasting & elementwise AST** (`TensorViewND<T, Rank>`):
  - `broadcast_to` and automatic NumPy-rule shape alignment along size-1 and prepended dimensions.
  - `TriviallyCopyable` unary, binary, and ternary expression nodes reusing `core/ops.hpp` scalar/SIMD functors.
  - Evaluated via `dst <<= expr`, `keisan::noalias(dst) <<= expr`, or `keisan::assign(dst, expr [, scratch | arena])`, dispatching contiguous SIMD loops when runtime contiguity permits and safe strided/broadcast/negative-stride loops otherwise.
  - `DynTensorView<T>` supports direct (non-lazy) strided assignment with overlap safety.

### Structured Matrix Views

- **`DiagonalView`** (`views/diagonal_view.hpp`): `matvec`, `diagonal_solve` (returns `StructuredSolveStatus`), `diagonal_left_scale` (`D * A`), `diagonal_right_scale` (`A * D`), `to_dense`.
- **`TriangularView`** (`views/triangular_view.hpp`): `matvec`, forward/backward `triangular_solve` (returns `StructuredSolveStatus`, supports in-place `x == b`), `triangular_copy`, `triangular_scale`, `triangular_product` (`op(T) * B`, `A * op(T)` with `TriangularOp::{None, Transpose, ConjTranspose}`), `to_dense`.
- **`SelfAdjointView`** (`views/self_adjoint_view.hpp`): `matvec`, `self_adjoint_product` (`S * B`, `A * S`), `to_dense`.
  - All structured ops accept `keisan::noalias(dst)` and handle aliasing safely via scratch/`WorkspaceArena` when omitted.

```cpp
#include <keisan/keisan.hpp>
#include <array>

std::array<double, 4> mat_buf = {2.0, 1.0, 0.0, 3.0};
std::array<double, 2> xy = {3.0, 4.0};
keisan::MatrixView<const double, 2, 2> M(std::span<const double, 4>(mat_buf), 2, 2);
keisan::matvec(M, std::span<const double, 2>(xy), std::span<double, 2>(xy)); // aliasing-safe: xy = {10, 12}

// Structured triangular solve with explicit status (output untouched on singular / non_finite)
std::array<double, 4> tri_buf = {2.0, 999.0 /* ignored */, 1.0, 4.0};
std::array<double, 2> rhs = {2.0, 5.0}, sol = {-1.0, -1.0};
keisan::MatrixView<const double> T_mat(std::span<const double>(tri_buf), 2, 2);
keisan::TriangularView<decltype(T_mat), keisan::TriangularMode::Lower> L(T_mat);
auto status = keisan::triangular_solve(L, std::span<const double>(rhs), std::span<double>(sol));
```
