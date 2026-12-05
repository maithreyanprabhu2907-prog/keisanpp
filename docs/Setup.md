
---

## Additional CMake & CI Options

| Option / Macro | Default | Purpose |
|---|---|---|
| `KEISAN_ENABLE_AVX2` | `OFF` | Enables `-mavx2 -mfma` / `/arch:AVX2` on test and example targets |
| `KEISAN_BUILD_MACRO_MATRIX_TESTS` | `OFF` | Builds all `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_CHECKS`, `KEISAN_NO_INTRINSICS`, and `KEISAN_NO_EXCEPTIONS` targets |
| `KEISAN_BUILD_SYCL_TESTS` | `OFF` | Builds optional SYCL kernel test (`tests/sycl_test.cpp`) when a SYCL compiler is present |
| `KEISAN_NO_STD_SIMD` | unset | Disables C++26 `std::simd` while keeping native intrinsics or scalar fallback |
