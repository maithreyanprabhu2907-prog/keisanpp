
---

## Aligned Dispatch & AVX-512 / FMA

- **Aligned loads/stores**: `SimdVec<T>::loada` / `storea` and `simd::is_aligned<Alignment>(ptr)` are used automatically in `kcore.hpp` and `kreduce.hpp` when 64-byte (or `alignof(V)`) alignment is proven.
- **AVX-512 & FMA**: `SimdTraits` / `SimdVec` support 512-bit `__m512d` / `__m512` under `__AVX512F__`, and `simd::fma` dispatches to `_mm512_fmadd_*` / `_mm256_fmadd_*` / `_mm_fmadd_*` when FMA is enabled.
- **Scalar fallback macro**: Define `KEISAN_NO_STD_SIMD` to disable C++26 `std::simd` independently of `KEISAN_NO_INTRINSICS`.
