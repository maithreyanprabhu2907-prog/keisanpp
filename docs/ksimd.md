
---

## Aligned Dispatch & AVX-512 / FMA

- **Aligned loads/stores**: `SimdVec<T>::loada` / `storea` and `simd::is_aligned<Alignment>(ptr)` are used automatically in `kcore.hpp` and `kreduce.hpp` when 64-byte (or `alignof(V)`) alignment is proven.
- **AVX-512, AVX2, SSE2 & ARM64 NEON**: `SimdTraits` / `SimdVec` support 512-bit (`__AVX512F__`), 256-bit (`__AVX__`), 128-bit x86 (`__SSE2__`), and 128-bit ARM64 NEON (`__aarch64__`, using `vfmaq`/`vfmsq`, `vminvq`/`vmaxvq`, and `vld2q`–`vld4q`/`vst2q`–`vst4q`). `simd::fma` dispatches to hardware FMA when enabled.
- **Scalar fallback macro**: Define `KEISAN_NO_STD_SIMD` to disable C++26 `std::simd` independently of `KEISAN_NO_INTRINSICS`.
