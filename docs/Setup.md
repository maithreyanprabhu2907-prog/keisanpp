---

## Integration

`keisan` is a header-only CMake interface target (`keisan::keisan`). Use `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(
    keisan
    GIT_REPOSITORY https://github.com/maithreyanprabhu2907-prog/keisanpp.git
    GIT_TAG        master
)
FetchContent_MakeAvailable(keisan)
target_link_libraries(my_app PRIVATE keisan::keisan)
```

Or place the checkout in your source tree and use `add_subdirectory(keisan)` before linking `keisan::keisan`.

For an installed package:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/path/to/prefix
cmake --build build
cmake --install build
```

Then consume it with:

```cmake
find_package(keisan 1.0 REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE keisan::keisan)
```

OpenMP is optional. Link it from the consuming target when you want parallel reductions:

```cmake
find_package(OpenMP)
target_link_libraries(my_app PRIVATE OpenMP::OpenMP_CXX)
```

## Supported Builds and Contracts

- **Standard:** C++20 or newer (`keisan::keisan` sets `cxx_std_20`). C++26 enables `std::simd` when available; define `KEISAN_NO_STD_SIMD` to disable it.
- **Tested toolchains:** Release-gated platforms are Linux only: x86_64 GCC/Clang with AVX2 or AVX-512F, and Linux ARM64/NEON. macOS/AppleClang and Windows/MSVC are explicitly unsupported and unverified. Other compilers, platforms, and ISA combinations are not release-gated unless covered by CI.
- **Macro consistency:** `KEISAN_*` configuration macros (`KEISAN_NO_CHECKS`, `KEISAN_NO_EXCEPTIONS`, `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_INTRINSICS`, `KEISAN_NO_STD_SIMD`, `KEISAN_RESTRICT`, etc.) change inline function and template definitions. Every translation unit in the same linked program must use the same macro configuration; mixing configurations violates the C++ ODR.
- **Thread safety:** Independent objects and const operations are safe to use concurrently from different threads. Concurrent mutation of the same object, or sharing one scratch buffer/`WorkspaceArena` between concurrent calls, requires external synchronization. Preconditioners own mutable setup state (`setup`/`analyze`/`factorize`); solver calls write to the scratch storage or arena passed by the caller.
- **Validation modes:** With `KEISAN_NO_CHECKS` undefined, public constructors and entry points validate documented size, stride, overflow, CSR, and aliasing preconditions, regardless of `NDEBUG`. This includes `StridedSpan` construction/`subspan()` and the raw-pointer `SoaBatchView` constructors; those checked setup paths are not `noexcept`. Defining `KEISAN_NO_CHECKS` disables those runtime checks and makes all documented preconditions the caller's responsibility (current exception: binary expression construction in `kcore.hpp` still checks operand size equality; `assign_into` iterates `src.size()` while `operator<<=` iterates `dst.size()`). Hot element-accessor bounds remain `noexcept` precondition-only and are not a substitute for checked indexing. See [views.md](views.md), [kmem.md](kmem.md), [ktensor.md](ktensor.md), and [sparse.md](sparse.md).
- **Exceptions:** `KEISAN_NO_EXCEPTIONS` replaces throws with diagnostics and `std::abort()`. With `KEISAN_NO_CHECKS`, invalid-input throws are unavailable by design.

---

## Additional CMake & CI Options

| Option / Macro | Default | Purpose |
|---|---|---|
| `KEISAN_ENABLE_AVX2` | `OFF` | Enables `-mavx2 -mfma` on x86_64 test, example, and benchmark targets |
| `KEISAN_ENABLE_AVX512` | `OFF` | Enables `-mavx512f -mfma` on x86_64 test, example, and benchmark targets |
| `KEISAN_BUILD_MACRO_MATRIX_TESTS` | `OFF` | Builds all `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_CHECKS`, `KEISAN_NO_INTRINSICS`, and `KEISAN_NO_EXCEPTIONS` targets |
| `KEISAN_BUILD_SYCL_TESTS` | `OFF` | Builds optional SYCL kernel test (`tests/sycl_test.cpp`) when a SYCL compiler is present |
| `KEISAN_NO_STD_SIMD` | unset | Disables C++26 `std::simd` while keeping native intrinsics or scalar fallback |
