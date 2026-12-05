
---

## Pointer-Free Batched SoA (`SoaBatchView` & `SoaLuWorkspace`)

Avoid building `N*N` / `N` raw-pointer tables by passing `SoaBatchView<T, Components>` and `SoaLuWorkspace<N, T, PivotIndexT>` directly:

```cpp
keisan::SoaBatchView<const double, N * N> A_view(std::span<const double>(A_buf), batch_size);
keisan::SoaBatchView<const double, N> b_view(std::span<const double>(b_buf), batch_size);
keisan::SoaBatchView<double, N> x_view(std::span<double>(x_buf), batch_size);
keisan::solve_batched_soa<N>(A_view, b_view, x_view);
```
