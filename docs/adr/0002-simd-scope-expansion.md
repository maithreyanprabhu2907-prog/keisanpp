# ADR 0002: SIMD, Math, Half-Precision, and Complex Scope Decisions

**Status:** Accepted  
**Date:** 2026-12-22  
**Context:** [peer-libraries-comparison.md](../research/peer-libraries-comparison.md) | [user-and-maintainer-friendliness.md](../research/user-and-maintainer-friendliness.md) | [ADR 0001](0001-seam-aligned-hybrid-assurance.md)

## Decisions

1. **ISA Selection — Per-ISA Compile-Time Builds Only (for now)**
   - Keep compile-time per-chip selection (`KEISAN_ENABLE_AVX2`, `KEISAN_ENABLE_AVX512`, `KEISAN_NATIVE_ISA`, NEON, scalar, optional C++26 `std::simd`).
   - Do **not** add runtime CPU dispatching right now.
   - Revisit runtime dispatch only as an opt-in add-on for large entry points (`dot`, `matvec`, `spmv`, `contract_axis`) if users require a single redistributable binary.

2. **Integer SIMD — 32-bit and 64-bit First**
   - Implement `SimdVec` / `SimdTraits` support for `int32_t`, `uint32_t`, `int64_t`, and `uint64_t`.
   - Defer 8-bit and 16-bit integer lanes until a concrete user need appears.

3. **Batch `<cmath>` Functions — 3 Waves, Strict IEEE-754 Compatibility**
   - Vectorize math ops so one math call no longer drops the enclosing expression to scalar.
   - Use modern, high-speed, high-accuracy algorithms while staying strictly **IEEE-754 compatible** (proper `NaN`, `±Inf`, `-0.0`, subnormals, domain errors, and round-to-nearest-even behavior; no fast-math shortcuts).
   - **Wave 1 (high value):** `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `sincos`, `tanh`, `expm1`, `log1p`, `copysign`.
   - **Wave 2 (build on Wave 1):** `pow`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`.
   - **Wave 3 (as needed):** `erf`, `erfc`, `lgamma`, `tgamma`.

4. **Reduced Precision (`float16` / `bfloat16`) — Storage & Conversion First**
   - Keep the C++20 baseline (do not require C++23 `<stdfloat>`).
   - **Phase 1:** Compact 16-bit storage and fast bulk conversion to/from `float32`.
   - **Phase 2:** Mixed-precision compute (load 16-bit → compute in `float32` SIMD → store 16-bit).
   - Avoid direct 16-bit arithmetic inside reductions, norms, and Krylov solvers due to rapid rounding-error growth.

5. **Complex Numbers — Full Public Helper Surface**
   - Keep existing internal SIMD ops (`abs`, `conj`, `conj_mul`, `mag2`, `fma`, Smith's safe division, `reduce_add`).
   - Expose all standard public expression helpers and accessors: `real`, `imag`, `abs`, `arg`, `norm` (squared magnitude), `conj`, and related utilities so they work seamlessly inside fused expressions.

6. **Interleaved / Paired Loads & Stores — Architecture-Aware**
   - Keep hardware `vld2q` / `vst2q` on ARM64 NEON.
   - Replace the scalar stack-buffer deinterleave/interleave loops on x86 (SSE2/AVX/AVX-512) with native register-shuffle loads and stores.

## Suggested Delivery Order

1. **Quick wins:** x86 register-shuffle paired loads/stores + full public complex helpers.
2. **Core math:** Wave 1 batch math (strict IEEE-754, verified against 256-bit MPFR).
3. **New types:** `int32_t` / `uint32_t` / `int64_t` / `uint64_t` SIMD + `float16` / `bfloat16` storage and bulk conversion.
4. **Later:** Wave 2/3 batch math and Phase 2 mixed-precision compute.

## Consequences & Alignment with ADR 0001

- **No conflict with ADR 0001.** Per-ISA compile-time builds preserve the pinned baseline, Alive2 IR equivalence, and 18-target macro matrix; strict IEEE-754 math matches ADR 0001's `-fno-fast-math -ffp-contract=off` baseline.
- **Verification impact:**
  - Each wave of batch math must be validated against 256-bit MPFR (explicit max-ULP bounds and edge-case tests for `NaN`, `±Inf`, `-0.0`, subnormals, and out-of-domain inputs).
  - Integer SIMD adds signed/unsigned overflow and shift edge cases to unit tests, Alive2 equivalence checks, and the macro matrix.
  - x86 paired complex loads/stores must pass Alive2 / differential checks against the existing scalar reference.
  - Keep everything header-only, zero-external-dependency, and zero-allocation on hot loops.
