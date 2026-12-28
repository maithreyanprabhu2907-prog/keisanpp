> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🧱 gemm](gemm.md) · [🧩 matrix_free](matrix_free.md) · **🟪 ksimd** · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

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
- **Modular backends**: backend implementations live under `include/keisan/simd/backends/{avx512,avx,sse2,neon,std_simd,scalar}.hpp`, with cross-backend helpers (`fnma`, `fms`, `min_nan`, `max_nan`, `reduce_min_nan`, `reduce_max_nan`) in `include/keisan/simd/ops.hpp`.

---

## SIMD Integers, Half Precision & Complex

See [ADR 0002](adr/0002-simd-scope-expansion.md) for the scope decisions behind these additions:

- **Integer lanes (`include/keisan/simd/integers.hpp`)**: `SimdTraits` / `SimdVec` / `SimdMask` support for `int32_t`, `uint32_t`, `int64_t`, and `uint64_t`.
- **Half precision (`include/keisan/simd/half.hpp`)**: `float16_t` and `bfloat16_t` 2-byte storage types (`from_bits`, `to_bits`, `to_float`, `explicit operator float()`, `==`/`!=`) and bulk conversions `f32_to_f16`, `f16_to_f32`, `f32_to_bf16`, `bf16_to_f32` (raw pointer and `std::span`).
- **Complex vectors (`include/keisan/simd/complex.hpp`)**: `SimdVec<std::complex<T>>` with arithmetic operators (`+`, `-`, `*`, `/`, compound forms) plus `real`, `imag`, `conj`, `conj_mul`, `mag2`, `norm`, `abs`, `arg`, `fma`, and `reduce_add`.
- **Interleaved NEON loads/stores**: AArch64 NEON paths use `vld2q`/`vst2q` in `simd/complex.hpp` and `vld2q`–`vld4q`/`vst2q`–`vst4q` in `tensor/transpose.hpp` and `reduce/public_api.hpp`.

---

## Batch SIMD Math

Lane-wise `<cmath>`-style batch math lives under `include/keisan/simd/math/` (`common.hpp`, `exp_log.hpp`, `hyp.hpp`, `pow.hpp`, `special.hpp`, `trig.hpp`, `trig_reduce.hpp`) for `float` and `double` `SimdVec<T>`:

- **Exponential & logarithmic (`exp_log.hpp`, `pow.hpp`)**: `exp`, `exp2`, `expm1`, `log`, `log2`, `log1p`, `pow`.
- **Trigonometric & inverse (`trig.hpp`, `trig_reduce.hpp`)**: `sin`, `cos`, `tan`, `sincos` (returning `SinCosResult<T>`), `asin`, `acos`, `atan`, `atan2`.
- **Hyperbolic (`hyp.hpp`, `exp_log.hpp`)**: `sinh`, `cosh`, `tanh`.
- **Special functions (`special.hpp`)**: `erf`, `erfc`, `lgamma`, `tgamma` (with native AVX-512F and ARM64 NEON fast paths for `erfcx_f32` and `lgamma_f32` internals, and `+0.0` root guards at `x == 1` and `x == 2`).
- **Verification**: cross-checked against 256-bit MPFR (`keisan_elementary_math_oracle_test`, `keisan_special_math_oracle_test`), coefficient checker [`scripts/verify_math_coefficients.py`](../scripts/verify_math_coefficients.py), and Lean 4 invariants in `verification/lean/KeisanProofs/SimdMathInvariants.lean`.
