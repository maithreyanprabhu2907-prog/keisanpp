> **Wiki:** [Home](Home.md) · **Setup** · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [Benchmarks](Benchmarks.md)

# Setup & CMake

`keisan++` is header-only and requires **C++20** and **CMake 3.21+** (with optional C++23 `std::mdspan` interop and C++26 `std::simd` acceleration).
Tests and benchmarks are turned off automatically when you include it in your own project.

---

## Option 1: `FetchContent` (Easiest)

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

---

## Option 2: `add_subdirectory`

If you copied `keisanpp` into `third_party/keisanpp`:

```cmake
add_subdirectory(third_party/keisanpp)
target_link_libraries(my_app PRIVATE keisan::keisan)
```

---

## Option 3: Install & `find_package`

```bash
cmake -B build -DKEISAN_BUILD_TESTS=OFF -DKEISAN_BUILD_BENCHMARKS=OFF
cmake --install build --prefix /usr/local
```

```cmake
find_package(keisan CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE keisan::keisan)
```

---

## Optional Flags

### Enable Multi-Core OpenMP (`assign_parallel`, `sum_parallel`, `dot_parallel`)
```cmake
find_package(OpenMP REQUIRED)
target_link_libraries(my_app PRIVATE keisan::keisan OpenMP::OpenMP_CXX)
```

### Enable AVX2 + FMA on x86_64
Without these flags, compilers fall back to narrower 128-bit SIMD:
```cmake
if(MSVC)
  target_compile_options(my_app PRIVATE $<$<CONFIG:Release>:/arch:AVX2>)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "amd64|x86_64|AMD64")
  target_compile_options(my_app PRIVATE $<$<CONFIG:Release>:-mavx2 -mfma>)
endif()
```

---

## Build Tests, Examples & Benchmarks

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKEISAN_BUILD_EXAMPLES=ON -DKEISAN_BUILD_BENCHMARKS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| CMake Option | Default | What it builds |
|---|---|---|
| `KEISAN_BUILD_TESTS` | On for standalone | Unit tests (`ctest`) |
| `KEISAN_BUILD_BENCHMARKS` | On for standalone | `regression_bench`, `benchmark`, `opt_compare` |
| `KEISAN_BUILD_EXAMPLES` | `OFF` | `01_fused_expressions` .. `05_repro_openmp` |
