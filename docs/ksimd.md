> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · **🟪 ksimd** · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🟪 `ksimd` — SIMD Backend, Concepts & Macros

Portable SIMD traits plus the concepts and compile-time macros shared by every module.

| Name | Kind | What it does |
|---|---|---|
| [Concepts](#concepts) | Concepts | `Scalar`, `NumericVector`, `VectorExpression`, `VectorOperand` |
| [`SyclCompatible` / `real_of_t`](#syclcompatible--real_of_t) | Concept / trait | Device-capture check and real scalar extraction |
| [Compile-time macros](#compile-time-macros) | Macros | `KEISAN_*` build configuration |

---

## Concepts

- `Scalar<T>` accepts `float`, `double`, integers, and `std::complex`.
- `NumericVector<T>` accepts contiguous vectors (`std::vector`, `aligned_vector`, `std::span`, `std::array`) and `StridedSpan`.
- `VectorExpression<T>` accepts expression-template nodes.
- `VectorOperand<T>` accepts either a numeric vector or an expression.
- `VectorContainerTarget` and `VectorViewTarget` constrain writable assignment targets.

## `SyclCompatible` / `real_of_t`

`SyclCompatible<T>` is true when `T` is trivially copyable, so it is safe to capture in a SYCL kernel; `is_sycl_compatible_v<T>` is the variable form. `real_of_t<T>` maps `std::complex<R>` to `R` and leaves real scalars unchanged.

## Compile-time macros

| Macro | Effect |
|---|---|
| `KEISAN_NO_INTRINSICS` | Disable native intrinsics and `std::simd`; use portable scalar loops |
| `KEISAN_NO_STD_SIMD` | Disable C++26 `std::simd` only |
| `KEISAN_STRICT_ZERO_MALLOC` | Error instead of allocating in internal fallback paths |
| `KEISAN_NO_EXCEPTIONS` | Replace throws with diagnostics and `std::abort()` |
| `KEISAN_NO_CHECKS` | Disable documented runtime precondition checks regardless of `NDEBUG` |

All `KEISAN_*` configuration macros change inline and template definitions, so every translation unit in one program must use the same set. See [Setup](Setup.md#supported-builds-and-contracts).

---

## Aligned Dispatch & AVX-512 / FMA

- **Aligned loads/stores**: `SimdVec<T>::loada` / `storea` and `simd::is_aligned<Alignment>(ptr)` are used automatically in `kcore.hpp` and `kreduce.hpp` when 64-byte (or `alignof(V)`) alignment is proven.
- **AVX-512, AVX2, SSE2 & ARM64 NEON**: `SimdTraits` / `SimdVec` support 512-bit (`__AVX512F__`), 256-bit (`__AVX__`), 128-bit x86 (`__SSE2__`), and 128-bit ARM64 NEON (`__aarch64__`, using `vfmaq`/`vfmsq`, `vminvq`/`vmaxvq`, and `vld2q`–`vld4q`/`vst2q`–`vst4q`). `simd::fma` dispatches to hardware FMA when enabled.
- **ISA selection**: top-level CMake builds default `KEISAN_NATIVE_ISA=ON`, which probes AVX-512F/FMA, then AVX2/FMA, then baseline. See [Setup](Setup.md#additional-cmake--ci-options).
