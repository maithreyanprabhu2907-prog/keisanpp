# Lock `libm`, `OpFma`, `std::simd`, and `std::mdspan` Axiom Boundaries

**Status:** Resolved (Closed)  
**Label:** `wayfinder:grilling`  
**Part of:** [full-coverage-proof-map.md](../full-coverage-proof-map.md)  
**Blocked by:** None  
**Assignee:** `architect`

## Resolution

1. **`glibc`/`libm` Transcendentals (`include/keisan/kcore.hpp:502-588`):**
   - **Decision:** Axiomatize per-function ULP bounds on the pinned Arch Linux baseline and classify `std::<fn>` transcendentals (`exp`, `log`, `sin`, `cos`, `pow`, `tan`, `atan2`, `tanh`, `expm1`, `log1p`, `copysign`) as **Tested** / TCB rather than replacing them with custom `Low*` polynomials.
2. **`OpFma` (`include/keisan/kcore.hpp:450-469`, `include/keisan/ksimd.hpp:1382-1384`):**
   - **Decision:** Split `OpFma`'s formal contract by backend capability (do not require `-mfma` or software FMA globally):
     - **FMA-capable backends** (AVX2+FMA, AVX-512, NEON FMA, runtime `std::fma`): `0.5 ulp` single-rounding contract.
     - **Unfused fallback** (`constexpr` `a * b + c`, scalar non-FMA, SSE2): `u(|ab| + |ab+c|) + O(u^2)` two-rounding contract.
3. **`std::simd` (`KEISAN_HAS_STD_SIMD`, `include/keisan/ksimd.hpp:178-337`):**
   - **Decision:** Standard-library `std::simd` internals remain in the **Tested** tier (differential oracle against scalar/AVX2). `KEISAN_NO_STD_SIMD` is added to `CMakeLists.txt` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`).
4. **`std::mdspan` (`KEISAN_HAS_STD_MDSPAN`, `include/keisan/views.hpp`):**
   - **Decision:** `std::mdspan` interop wrappers validate unit minor stride (`stride(1) == 1` / `stride(2) == 1`) and major-stride invariants at the C++20 wrapper boundary, then delegate all index/bounds arithmetic to the proved `views` leaf kernels.
