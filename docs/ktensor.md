
## Validation and Preconditions

`SoaBatchView(T*, batch_size)` and `SoaBatchView(T*, batch_size, component_stride)` validate setup when `KEISAN_NO_CHECKS` is not defined: they throw `std::invalid_argument` if `data == nullptr` when `batch_size > 0 && Components > 0`, or if `component_stride < batch_size` when `batch_size > 0` (or abort under `KEISAN_NO_EXCEPTIONS`). These checks do not depend on `NDEBUG`. Defining `KEISAN_NO_CHECKS` disables them. The checked constructors are not `noexcept`; `operator[]` and `component()` remain `noexcept` precondition-only accessors (`comp < Components` is a debug-only `assert`).

`SoaBatchView(std::span<T>)` is checked under the same rule: it throws `std::invalid_argument` on a too-small span and `std::length_error` on overflow, regardless of `NDEBUG`.

---

## Pointer-Free Batched SoA (`SoaBatchView` & `SoaLuWorkspace`)

Avoid building `N*N` / `N` raw-pointer tables by passing `SoaBatchView<T, Components>` and `SoaLuWorkspace<N, T, PivotIndexT>` directly:

```cpp
keisan::SoaBatchView<const double, N * N> A_view(std::span<const double>(A_buf), batch_size);
keisan::SoaBatchView<const double, N> b_view(std::span<const double>(b_buf), batch_size);
keisan::SoaBatchView<double, N> x_view(std::span<double>(x_buf), batch_size);
keisan::solve_batched_soa<N>(A_view, b_view, x_view);
```
