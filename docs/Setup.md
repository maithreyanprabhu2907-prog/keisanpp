> **Wiki:** [Home](Home.md) · **Setup** · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# Setup & CMake

## Integration

`keisan` is a header-only CMake interface target (`keisan::keisan`). Use `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(
    keisan
    GIT_REPOSITORY https://github.com/maithreyanprabhu2907-prog/keisanpp.git
    GIT_TAG        v1.1.0
)
FetchContent_MakeAvailable(keisan)
target_link_libraries(my_app PRIVATE keisan::keisan)
```

> **Release tag strategy:** Pin an explicit release tag (`vX.Y.Z`, matching `project(keisan VERSION X.Y.Z)` in `CMakeLists.txt`) rather than floating `master` so builds remain reproducible. The latest tagged release is `v1.1.0`. (Note: the historical `v1.1.0` tag predates aligning `CMakeLists.txt` from `1.0.0` to `1.1.0`; consumers fetching that historical tag directly should pass `1.0` or omit the version argument in `find_package(keisan ...)`.)

Or place the checkout in your source tree and use `add_subdirectory(keisan)` before linking `keisan::keisan`.

For an installed package:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/path/to/prefix
cmake --build build
cmake --install build
```

Then consume it with:

```cmake
find_package(keisan 1.1 REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE keisan::keisan)
```

`keisanConfigVersion.cmake` uses `COMPATIBILITY SameMajorVersion` and `ARCH_INDEPENDENT`, so newer `1.x` releases satisfy `1.1` across architectures.

Package-manager recipes and manifests (header-only, zero runtime dependencies) live under [`packaging/`](../packaging/README.md):

- **vcpkg:** [`packaging/vcpkg/`](../packaging/vcpkg/) (`vcpkg.json`, `portfile.cmake`)
- **Conan 2:** [`packaging/conan/`](../packaging/conan/) (`conanfile.py`, `test_package/`)
- **Spack:** [`packaging/spack/`](../packaging/spack/) (`package.py`)

To verify the installed CMake package config, exported target properties, include paths, version metadata, and recipe manifests locally:

```bash
bash scripts/verify_package.sh
```

OpenMP is optional. Link it from the consuming target when you want parallel reductions:

```cmake
find_package(OpenMP)
target_link_libraries(my_app PRIVATE OpenMP::OpenMP_CXX)
```

## Supported Builds and Contracts

- **Standard:** C++20 or newer (`keisan::keisan` sets `cxx_std_20`). C++26 enables `std::simd` when available; define `KEISAN_NO_STD_SIMD` to disable it.
- **Tested toolchains:**

  | Platform / Arch | Compiler | ISA / SIMD | CI Status | Scope |
  |---|---|---|---|---|
  | Linux x86_64 | GCC, Clang | AVX2+FMA, AVX-512F, scalar | Release-gated | Full C++20/C++26 Release, ASan+UBSan+LSan, TSan, MSan, libc++ hardening, differential/MPFR/Eigen oracles, full 18-target macro-matrix, formal assurance |
  | macOS ARM64 | AppleClang | NEON (optional OpenMP via Homebrew `libomp`) | Verified in CI (`macos-arm64`) | C++20 Release, unit/contract/e2e tests, fuzz corpus replay, macro-matrix smoke (`STRICT_ZERO_MALLOC`, `NO_CHECKS`, `NO_EXCEPTIONS+NO_CHECKS`) |
  | Windows x64 | MSVC | AVX2/FMA3/F16C (`/arch:AVX2`), OpenMP 2.0 | Verified in CI (`windows-msvc`) | C++20 Release (`/W4 /WX /permissive- /utf-8`), unit/contract/e2e tests, fuzz corpus replay, macro-matrix smoke (`STRICT_ZERO_MALLOC`, `NO_CHECKS`, `NO_EXCEPTIONS+NO_CHECKS`) |
  | Linux ARM64 | GCC, Clang | NEON | Not release-gated in PR CI | Supported by header guards (`KEISAN_HAS_NEON`) |

  Other compilers, platforms, and ISA combinations are not release-gated unless covered by CI.
- **Windows / MSVC notes:** CMake automatically maps `KEISAN_ENABLE_AVX2` / `KEISAN_ENABLE_AVX512` to `/arch:AVX2` / `/arch:AVX512` (do not pass GCC/Clang flags like `-mavx2 -mfma` to MSVC). If a downstream translation unit includes `<windows.h>` before `keisan` headers, define `NOMINMAX` to prevent Windows' `min`/`max` macros from clashing with `std::min`/`std::max`.
- **Macro consistency:** `KEISAN_*` configuration macros (`KEISAN_NO_CHECKS`, `KEISAN_NO_EXCEPTIONS`, `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_INTRINSICS`, `KEISAN_NO_STD_SIMD`, `KEISAN_RESTRICT`, etc.) change inline function and template definitions. Every translation unit in the same linked program must use the same macro configuration; mixing configurations violates the C++ ODR.
- **Thread safety:** Independent objects and const operations are safe to use concurrently from different threads. Concurrent mutation of the same object, or sharing one scratch buffer/`WorkspaceArena` between concurrent calls, requires external synchronization. Preconditioners own mutable setup state (`setup`/`analyze`/`factorize`); solver calls write to the scratch storage or arena passed by the caller.
- **Validation modes:** With `KEISAN_NO_CHECKS` undefined, public constructors and entry points validate documented size, stride, overflow, CSR, and aliasing preconditions, regardless of `NDEBUG`. This includes `StridedSpan` construction/`subspan()` and the raw-pointer `SoaBatchView` constructors; those checked setup paths are not `noexcept`. Defining `KEISAN_NO_CHECKS` disables those runtime checks and makes all documented preconditions the caller's responsibility (current exception: binary and ternary expression construction in `core/ast.hpp` / `core/operators.hpp` still checks operand size equality; `assign_into` iterates `src.size()` while `operator<<=` iterates `dst.size()`). Hot element-accessor bounds remain `noexcept` precondition-only and are not a substitute for checked indexing. See [views.md](views.md), [kmem.md](kmem.md), [ktensor.md](ktensor.md), and [sparse.md](sparse.md).
- **Exceptions:** `KEISAN_NO_EXCEPTIONS` replaces throws with diagnostics and `std::abort()`. With `KEISAN_NO_CHECKS`, invalid-input throws are unavailable by design.

---

## Additional CMake & CI Options

| Option / Macro | Default | Purpose |
|---|---|---|
| `KEISAN_NATIVE_ISA` | `ON` for top-level builds | Auto-detects and verifies the highest supported x86_64 ISA (AVX-512F/FMA, then AVX2/FMA, else baseline) with a compile-and-run probe; disabled when cross-compiling or `KEISAN_NO_INTRINSICS` is set |
| `KEISAN_ENABLE_AVX2` | `OFF` | Enables `-mavx2 -mfma` (GCC/Clang) or `/arch:AVX2` (MSVC) on x86_64 test, example, and benchmark targets; overrides native detection |
| `KEISAN_ENABLE_AVX512` | `OFF` | Enables `-mavx512f -mfma` (GCC/Clang) or `/arch:AVX512` (MSVC) on x86_64 test, example, and benchmark targets; overrides native detection |
| `KEISAN_BUILD_MACRO_MATRIX_TESTS` | `OFF` | Builds all `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_CHECKS`, `KEISAN_NO_INTRINSICS`, and `KEISAN_NO_EXCEPTIONS` targets |
| `KEISAN_BUILD_EIGEN_TESTS` | `OFF` | Builds the Eigen 5.0.0 differential suite (`tests/differential/eigen/`, described in [Verification.md](Verification.md)) |
| `KEISAN_BUILD_MPFR_TESTS` | `OFF` | Builds the 256-bit MPFR differential oracle tests (`keisan_mpfr_oracle_gtest`, `keisan_elementary_math_oracle_test`, `keisan_special_math_oracle_test`) |
| `KEISAN_BUILD_XSIMD_BENCH` | `OFF` | Enables optional `xsimd` comparison inside `simd_math_bench` (`cmake/Xsimd.cmake`) |
| `KEISAN_BUILD_SLEEF_BENCH` | `OFF` | Enables optional `SLEEF` 4-way comparison inside `simd_math_bench` (`cmake/Sleef.cmake`) |
| `KEISAN_BUILD_SYCL_TESTS` | `OFF` | Builds optional SYCL kernel test (`tests/sycl_test.cpp`) when a SYCL compiler is present |
| `KEISAN_NO_STD_SIMD` | unset | Disables C++26 `std::simd` while keeping native intrinsics or scalar fallback |
