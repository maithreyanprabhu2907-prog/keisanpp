
## Validation and Preconditions

`SoaBatchView(T*, batch_size)` and `SoaBatchView(T*, batch_size, component_stride)` are `noexcept` precondition-only constructors: `data` must be non-null when `batch_size > 0 && Components > 0`, and `component_stride >= batch_size` when `batch_size > 0`. `operator[]` requires `comp < Components`. These are debug-only `assert`s that disappear under `NDEBUG`; violating them is undefined behavior in every configuration.

`SoaBatchView(std::span<T>)` is checked: when `KEISAN_NO_CHECKS` is not defined it throws `std::invalid_argument` on a too-small span and `std::length_error` on overflow, regardless of `NDEBUG`.

---

## Pointer-Free Batched SoA (`SoaBatchView` & `SoaLuWorkspace`)

Avoid building `N*N` / `N` raw-pointer tables by passing `SoaBatchView<T, Components>` and `SoaLuWorkspace<N, T, PivotIndexT>` directly:

```cpp
keisan::SoaBatchView<const double, N * N> A_view(std::span<const double>(A_buf), batch_size);
keisan::SoaBatchView<const double, N> b_view(std::span<const double>(b_buf), batch_size);
keisan::SoaBatchView<double, N> x_view(std::span<double>(x_buf), batch_size);
keisan::solve_batched_soa<N>(A_view, b_view, x_view);
```
