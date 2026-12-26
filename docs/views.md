> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · **👁️ views** · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# `views.hpp` — Non-Owning 2D/3D Views & `std::mdspan`

[`include/keisan/views.hpp`](../include/keisan/views.hpp) provides non-owning 2D and 3D views with compile-time static-extent propagation and optional C++23 `std::mdspan` interoperability. Creating a view never allocates; view operations with preallocated outputs and no partial aliasing never allocate.

---

## Validation and Preconditions

View **constructors** validate their arguments whenever `KEISAN_NO_CHECKS` is not defined: invalid dimensions, overflow, non-positive strides, null data for non-empty extents, or span sizes smaller than the view throw `std::invalid_argument` or `std::length_error` (or abort when `KEISAN_NO_EXCEPTIONS` is defined). `subview()`, `span()`, and `to_mdspan()` related conversions validate under the same rule. These checks do not depend on `NDEBUG` and remain active in Release builds.

Element accessors — `MatrixView::operator()`, `row()`, `col()`, `subview()` access paths, and `TensorView3D::operator()`, `slice_z()`, `pencil_x()`, `pencil_y()`, `pencil_z()` — are `noexcept` precondition-only operations: indices and offsets must be in bounds and the view's data pointer non-null for non-empty extents. They contain debug-only `assert`s that disappear under `NDEBUG`; violating a precondition is undefined behavior in every configuration. `col()` and `pencil_*()` construct their returned `StridedSpan` from view metadata already validated by the owning view constructor, so they remain `noexcept`; direct `StridedSpan` construction and `subspan()` are checked as described in [kmem.md](kmem.md).

Defining `KEISAN_NO_CHECKS` disables all constructor/subview/span validation too; the caller then owns every precondition above.

---

## Types

| Type | Layout & Purpose |
|---|---|
| `MatrixView<T, Rows = std::dynamic_extent, Cols = std::dynamic_extent>` | Row-major 2D view (`row_stride >= cols`, unit column stride). Element `(r, c)` is at `data[r * row_stride + c]`. |
| `TensorView3D<T, Nx = std::dynamic_extent, Ny = std::dynamic_extent, Nz = std::dynamic_extent>` | 3D view in **X-fastest, Z-slowest** order (`x + y * stride_y + z * stride_z`). |

Both views implicitly convert from mutable `T` to `const T` and from static extents to `std::dynamic_extent`. When `KEISAN_HAS_STD_MDSPAN` is defined (`<mdspan>`), both support construction from `std::mdspan` and `.to_mdspan()`.

---

## Operations

- **`matvec(matrix, input_vec, output_vec [, scratch | arena])`**
- **`matvec_transposed(matrix, input_vec, output_vec [, scratch | arena])`**
  - Contiguous and strided `MatrixView` inputs share one kernel path and handle aliased `input_vec` / `output_vec` safely via `with_overlap_scratch`. Partial overlap uses a stack buffer up to 1024 elements on host (128 on SYCL device); larger counts require caller-provided `scratch` (at least count elements) or `WorkspaceArena`, otherwise the host path falls back to a temporary `std::vector<T>(count)` or throws `std::bad_alloc` under `KEISAN_STRICT_ZERO_MALLOC` (device asserts).
  - Static-extent `MatrixView` dispatches to tail-free unrolled kernels.
- **`contract_axis<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor [, scratch | arena])`**
- **`contract_axis_batched<AxisDir, OutDim, InDim>(op_matrix, in_tensors, out_tensors [, scratch | arena])`**
  - Uniformly handles contiguous and strided `TensorView3D` aliasing across X, Y, and Z axes.

```cpp
#include <keisan/keisan.hpp>
#include <array>

std::array<double, 4> mat_buf = {2.0, 1.0, 0.0, 3.0};
std::array<double, 2> xy = {3.0, 4.0};
keisan::MatrixView<const double, 2, 2> M(std::span<const double, 4>(mat_buf), 2, 2);
keisan::matvec(M, std::span<const double, 2>(xy), std::span<double, 2>(xy)); // aliasing-safe: xy = {10, 12}
```
