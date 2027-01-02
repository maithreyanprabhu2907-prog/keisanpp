cmake_minimum_required(VERSION 3.21)



project(keisan

        VERSION 1.1.0

        DESCRIPTION "Zero-allocation, battle-tested header-only vector math for std::vector"

        LANGUAGES CXX

)

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)

include(CMakePackageConfigHelpers)



# Header-only INTERFACE target

add_library(keisan INTERFACE)

add_library(keisan::keisan ALIAS keisan)



target_compile_features(keisan INTERFACE cxx_std_20)

target_include_directories(keisan

        INTERFACE

        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>

        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>

)



# Only build tests when keisan is the top-level project (avoids polluting

# downstream projects that consume keisan via FetchContent/add_subdirectory).

option(KEISAN_BUILD_TESTS "Build keisan unit and zero-malloc tests" ${PROJECT_IS_TOP_LEVEL})
option(KEISAN_BUILD_BENCHMARKS "Build keisan performance benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(KEISAN_BUILD_XSIMD_BENCH "Build optional xsimd 3-way comparison in simd_math_bench" OFF)
option(KEISAN_BUILD_SLEEF_BENCH "Build optional SLEEF 4-way comparison in simd_math_bench" OFF)
option(KEISAN_BUILD_EXAMPLES "Build keisan runnable examples" OFF)
option(KEISAN_NATIVE_ISA "Auto-detect and verify the best local x86_64 ISA" ${PROJECT_IS_TOP_LEVEL})
option(KEISAN_ENABLE_AVX2 "Enable AVX2/FMA flags on tests and examples on x86_64" OFF)
option(KEISAN_ENABLE_AVX512 "Enable AVX-512F/FMA flags on tests, examples, and benchmarks on x86_64" OFF)
option(KEISAN_ENABLE_RUNTIME_DISPATCH "Build opt-in runtime CPU dispatch library (keisan::dispatch)" OFF)
option(KEISAN_BUILD_MACRO_MATRIX_TESTS "Build configuration-macro matrix test targets" OFF)
option(KEISAN_BUILD_SYCL_TESTS "Build optional SYCL kernel test" OFF)
option(KEISAN_BUILD_MPFR_TESTS "Build 256-bit MPFR differential numerical oracle tests" OFF)
option(KEISAN_BUILD_EIGEN_TESTS "Build Eigen 5.0.0 differential oracle tests" OFF)
option(KEISAN_BUILD_FUZZERS "Build structure-aware libFuzzer targets" OFF)
option(KEISAN_BUILD_FUZZ_REPLAY "Build standalone fuzz corpus replay targets" ON)

if(KEISAN_BUILD_TESTS OR KEISAN_BUILD_BENCHMARKS OR KEISAN_BUILD_EXAMPLES OR KEISAN_BUILD_FUZZERS)
    find_package(OpenMP)
endif()

set(KEISAN_ARCH_FLAGS "")
set(KEISAN_SELECTED_ISA "baseline")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "amd64|x86_64|AMD64")
    if(MSVC)
        set(_keisan_avx512_flag "/arch:AVX512")
        set(_keisan_avx2_flag "/arch:AVX2")
        set(_keisan_avx512_req "/arch:AVX512")
        set(_keisan_avx2_req "/arch:AVX2")
    else()
        set(_keisan_avx512_flag -mavx512f -mfma)
        set(_keisan_avx2_flag -mavx2 -mfma)
        set(_keisan_avx512_req "-mavx512f -mfma")
        set(_keisan_avx2_req "-mavx2 -mfma")
    endif()
    if(KEISAN_ENABLE_AVX512)
        set(KEISAN_ARCH_FLAGS ${_keisan_avx512_flag})
        set(KEISAN_SELECTED_ISA "avx512")
    elseif(KEISAN_ENABLE_AVX2)
        set(KEISAN_ARCH_FLAGS ${_keisan_avx2_flag})
        set(KEISAN_SELECTED_ISA "avx2")
    elseif(KEISAN_NATIVE_ISA AND NOT CMAKE_CROSSCOMPILING AND NOT "${CMAKE_CXX_FLAGS}" MATCHES "KEISAN_NO_INTRINSICS")
        include(CheckCXXSourceRuns)
        set(_keisan_probe_avx512 [==[
#include <immintrin.h>
int main() {
    volatile double a = 1.0, b = 2.0, c = 3.0;
    alignas(64) double out[8];
    _mm512_store_pd(out, _mm512_fmadd_pd(_mm512_set1_pd(a), _mm512_set1_pd(b), _mm512_set1_pd(c)));
    return out[0] == 5.0 ? 0 : 1;
}
]==])
        set(_keisan_probe_avx2 [==[
#include <immintrin.h>
int main() {
    volatile double a = 1.0, b = 2.0, c = 3.0;
    alignas(32) double out[4];
    _mm256_store_pd(out, _mm256_fmadd_pd(_mm256_set1_pd(a), _mm256_set1_pd(b), _mm256_set1_pd(c)));
    return out[0] == 5.0 ? 0 : 1;
}
]==])
        set(_keisan_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
        set(CMAKE_REQUIRED_FLAGS "${_keisan_avx512_req}")
        unset(KEISAN_PROBE_AVX512 CACHE)
        check_cxx_source_runs("${_keisan_probe_avx512}" KEISAN_PROBE_AVX512)
        set(_keisan_avx512_ok ${KEISAN_PROBE_AVX512})
        unset(KEISAN_PROBE_AVX512 CACHE)
        if(_keisan_avx512_ok)
            set(KEISAN_ARCH_FLAGS ${_keisan_avx512_flag})
            set(KEISAN_SELECTED_ISA "avx512")
        else()
            set(CMAKE_REQUIRED_FLAGS "${_keisan_avx2_req}")
            unset(KEISAN_PROBE_AVX2 CACHE)
            check_cxx_source_runs("${_keisan_probe_avx2}" KEISAN_PROBE_AVX2)
            set(_keisan_avx2_ok ${KEISAN_PROBE_AVX2})
            unset(KEISAN_PROBE_AVX2 CACHE)
            if(_keisan_avx2_ok)
                set(KEISAN_ARCH_FLAGS ${_keisan_avx2_flag})
                set(KEISAN_SELECTED_ISA "avx2")
            endif()
        endif()
        set(CMAKE_REQUIRED_FLAGS "${_keisan_saved_required_flags}")
    endif()
endif()
if(KEISAN_ARCH_FLAGS)
    message(STATUS "keisan: verified ISA tier ${KEISAN_SELECTED_ISA} (${KEISAN_ARCH_FLAGS})")
else()
    message(STATUS "keisan: ISA tier ${KEISAN_SELECTED_ISA}")
endif()

function(keisan_apply_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX /permissive- /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_compile_options(${target} PRIVATE -Wrestrict -Wstrict-aliasing=3)
        endif()
    endif()
endfunction()

function(keisan_apply_arch target)
    if(KEISAN_ARCH_FLAGS)
        target_compile_options(${target} PRIVATE ${KEISAN_ARCH_FLAGS})
    endif()
endfunction()

if(KEISAN_BUILD_TESTS)
    enable_testing()

    if(KEISAN_BUILD_SYCL_TESTS)
        set(_keisan_sycl_found FALSE)
        if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM" OR CMAKE_CXX_COMPILER MATCHES "(^|[\\\\/])(icpx|dpcpp)(\\.exe)?$")
            set(_keisan_sycl_found TRUE)
            add_executable(sycl_test tests/sycl_test.cpp)
            target_link_libraries(sycl_test PRIVATE keisan::keisan)
            target_compile_options(sycl_test PRIVATE -fsycl)
            target_link_options(sycl_test PRIVATE -fsycl)
            keisan_apply_warnings(sycl_test)
            add_test(NAME sycl_test COMMAND sycl_test)
        else()
            find_package(IntelSYCL QUIET)
            if(IntelSYCL_FOUND)
                set(_keisan_sycl_found TRUE)
                add_executable(sycl_test tests/sycl_test.cpp)
                target_link_libraries(sycl_test PRIVATE keisan::keisan)
                add_sycl_to_target(TARGET sycl_test)
                keisan_apply_warnings(sycl_test)
                add_test(NAME sycl_test COMMAND sycl_test)
            else()
                find_package(SYCL QUIET)
                if(SYCL_FOUND)
                    set(_keisan_sycl_found TRUE)
                    add_executable(sycl_test tests/sycl_test.cpp)
                    target_link_libraries(sycl_test PRIVATE keisan::keisan SYCL::SYCL)
                    keisan_apply_warnings(sycl_test)
                    add_test(NAME sycl_test COMMAND sycl_test)
                else()
                    find_program(KEISAN_SYCL_COMPILER NAMES icpx dpcpp)
                    if(KEISAN_SYCL_COMPILER)
                        set(_keisan_sycl_found TRUE)
                        set(_keisan_sycl_exe "${CMAKE_CURRENT_BINARY_DIR}/sycl_test${CMAKE_EXECUTABLE_SUFFIX}")
                        add_custom_command(
                            OUTPUT "${_keisan_sycl_exe}"
                            COMMAND "${KEISAN_SYCL_COMPILER}" -std=c++20 -fsycl -O2 -Wall -Wextra -Wpedantic -Werror
                                    -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
                                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_test.cpp"
                                    -o "${_keisan_sycl_exe}"
                            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sycl_test.cpp"
                            COMMENT "Building sycl_test with ${KEISAN_SYCL_COMPILER}"
                        )
                        add_custom_target(sycl_test ALL DEPENDS "${_keisan_sycl_exe}")
                        add_test(NAME sycl_test COMMAND "${_keisan_sycl_exe}")
                    endif()
                endif()
            endif()
        endif()
        if(NOT _keisan_sycl_found)
            message(WARNING "KEISAN_BUILD_SYCL_TESTS=ON, but no SYCL compiler (icpx/dpcpp) or SYCL CMake package was found; skipping sycl_test.")
        endif()
    endif()
    if(KEISAN_BUILD_FUZZ_REPLAY AND NOT CMAKE_CXX_FLAGS MATCHES "KEISAN_NO_EXCEPTIONS")
        foreach(_fuzz_name kmem kcore ktensor views sparse)
            add_executable(fuzz_replay_${_fuzz_name}
                tests/fuzz/fuzz_${_fuzz_name}.cpp
                tests/fuzz/replay_main.cpp
            )
            target_link_libraries(fuzz_replay_${_fuzz_name} PRIVATE keisan::keisan)
            if(TARGET OpenMP::OpenMP_CXX)
                target_link_libraries(fuzz_replay_${_fuzz_name} PRIVATE OpenMP::OpenMP_CXX)
            endif()
            keisan_apply_warnings(fuzz_replay_${_fuzz_name})
            keisan_apply_arch(fuzz_replay_${_fuzz_name})
            add_test(
                NAME fuzz_replay_${_fuzz_name}
                COMMAND fuzz_replay_${_fuzz_name} "${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz/corpus/${_fuzz_name}"
            )
        endforeach()
    endif()

    add_subdirectory(tests)
endif()

if(KEISAN_BUILD_FUZZERS)
    foreach(_fuzz_name kmem kcore ktensor views sparse)
        add_executable(fuzz_${_fuzz_name} tests/fuzz/fuzz_${_fuzz_name}.cpp)
        target_link_libraries(fuzz_${_fuzz_name} PRIVATE keisan::keisan)
        if(TARGET OpenMP::OpenMP_CXX)
            target_link_libraries(fuzz_${_fuzz_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        target_compile_options(fuzz_${_fuzz_name} PRIVATE -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer)
        target_link_options(fuzz_${_fuzz_name} PRIVATE -fsanitize=fuzzer,address,undefined)
        keisan_apply_warnings(fuzz_${_fuzz_name})
        keisan_apply_arch(fuzz_${_fuzz_name})
    endforeach()
endif()

if(KEISAN_BUILD_BENCHMARKS)
    if(MSVC)
        set(_keisan_bench_opt_o3 /O2)
        set(_keisan_bench_opt_ofast /O2)
        set(_keisan_bench_opt_os /O1)
        set(_keisan_bench_warn_basic /W3 /permissive- /utf-8)
        set(_keisan_bench_warn_strict /W4 /WX /permissive- /utf-8)
        set(_keisan_bench_strict_fp /fp:precise)
    else()
        set(_keisan_bench_opt_o3 -O3)
        set(_keisan_bench_opt_ofast -Ofast)
        set(_keisan_bench_opt_os -Os)
        set(_keisan_bench_warn_basic -Wall -Wextra)
        set(_keisan_bench_warn_strict -Wall -Wextra -Wpedantic -Werror)
        set(_keisan_bench_strict_fp -fno-fast-math -ffp-contract=off)
    endif()

    add_executable(benchmark benchmarks/benchmark.cpp)
    target_link_libraries(benchmark PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(benchmark PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(benchmark PRIVATE
        $<$<CONFIG:Release>:${_keisan_bench_opt_o3}>
        ${KEISAN_ARCH_FLAGS}
        ${_keisan_bench_warn_basic}
    )

    add_executable(regression_bench benchmarks/regression_bench.cpp)
    target_link_libraries(regression_bench PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(regression_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(regression_bench PRIVATE
        $<$<CONFIG:Release>:${_keisan_bench_opt_o3}>
        ${KEISAN_ARCH_FLAGS}
        ${_keisan_bench_warn_strict}
    )

    foreach(bench_name bench_core_reduce bench_tensor_views bench_sparse bench_roadmap_33 bench_peer_eigen)
        add_executable(${bench_name} benchmarks/${bench_name}.cpp)
        target_link_libraries(${bench_name} PRIVATE keisan::keisan)
        if(TARGET OpenMP::OpenMP_CXX)
            target_link_libraries(${bench_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        target_compile_options(${bench_name} PRIVATE
            $<$<CONFIG:Release>:${_keisan_bench_opt_o3}>
            ${KEISAN_ARCH_FLAGS}
            ${_keisan_bench_warn_strict}
        )
    endforeach()

    if(KEISAN_BUILD_EIGEN_TESTS)
        foreach(eigen_bench_target bench_roadmap_33 bench_peer_eigen)
            if(TARGET Eigen3::Eigen)
                target_link_libraries(${eigen_bench_target} PRIVATE Eigen3::Eigen)
                target_compile_definitions(${eigen_bench_target} PRIVATE KEISAN_HAS_EIGEN_BENCH=1)
            elseif(TARGET support_eigen)
                target_link_libraries(${eigen_bench_target} PRIVATE support_eigen)
                target_compile_definitions(${eigen_bench_target} PRIVATE KEISAN_HAS_EIGEN_BENCH=1)
            endif()
        endforeach()
    endif()

    add_executable(odd_bench benchmarks/odd_bench.cpp)
    target_link_libraries(odd_bench PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(odd_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(odd_bench PRIVATE
        $<$<CONFIG:Release>:${_keisan_bench_opt_o3}>
        ${KEISAN_ARCH_FLAGS}
        ${_keisan_bench_warn_strict}
    )

    add_executable(simd_math_bench benchmarks/simd_math_bench.cpp)
    target_link_libraries(simd_math_bench PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(simd_math_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    execute_process(
        COMMAND git rev-parse --short HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE KEISAN_BENCH_GIT_REV
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT KEISAN_BENCH_GIT_REV)
        set(KEISAN_BENCH_GIT_REV "unknown")
    endif()
    target_compile_definitions(simd_math_bench PRIVATE KEISAN_GIT_REV="${KEISAN_BENCH_GIT_REV}")
    target_compile_options(simd_math_bench PRIVATE
        $<$<CONFIG:Release>:${_keisan_bench_opt_o3}>
        ${KEISAN_ARCH_FLAGS}
        ${_keisan_bench_strict_fp}
        ${_keisan_bench_warn_strict}
    )
    if(KEISAN_BUILD_XSIMD_BENCH)
        include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Xsimd.cmake")
        if(TARGET xsimd)
            target_link_libraries(simd_math_bench PRIVATE xsimd)
            target_compile_definitions(simd_math_bench PRIVATE KEISAN_HAS_XSIMD_BENCH=1)
        elseif(TARGET xsimd::xsimd)
            target_link_libraries(simd_math_bench PRIVATE xsimd::xsimd)
            target_compile_definitions(simd_math_bench PRIVATE KEISAN_HAS_XSIMD_BENCH=1)
        endif()
    endif()
    if(KEISAN_BUILD_SLEEF_BENCH)
        include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Sleef.cmake")
        if(TARGET sleef)
            target_link_libraries(simd_math_bench PRIVATE sleef)
            target_compile_definitions(simd_math_bench PRIVATE KEISAN_HAS_SLEEF_BENCH=1)
        elseif(TARGET sleef::sleef)
            target_link_libraries(simd_math_bench PRIVATE sleef::sleef)
            target_compile_definitions(simd_math_bench PRIVATE KEISAN_HAS_SLEEF_BENCH=1)
        endif()
    endif()

    # Optimization Comparison Benchmarks (-Ofast vs -O3 vs -Os)
    add_executable(bench_ofast benchmarks/opt_compare.cpp)
    target_link_libraries(bench_ofast PRIVATE keisan::keisan)
    target_compile_definitions(bench_ofast PRIVATE OPT_OFAST)

    add_executable(bench_o3 benchmarks/opt_compare.cpp)
    target_link_libraries(bench_o3 PRIVATE keisan::keisan)
    target_compile_definitions(bench_o3 PRIVATE OPT_O3)

    add_executable(bench_os benchmarks/opt_compare.cpp)
    target_link_libraries(bench_os PRIVATE keisan::keisan)
    target_compile_definitions(bench_os PRIVATE OPT_OS)

    target_compile_options(bench_ofast PRIVATE $<$<CONFIG:Release>:${_keisan_bench_opt_ofast}> ${KEISAN_ARCH_FLAGS} ${_keisan_bench_warn_basic})
    target_compile_options(bench_o3 PRIVATE $<$<CONFIG:Release>:${_keisan_bench_opt_o3}> ${KEISAN_ARCH_FLAGS} ${_keisan_bench_warn_basic})
    target_compile_options(bench_os PRIVATE $<$<CONFIG:Release>:${_keisan_bench_opt_os}> ${KEISAN_ARCH_FLAGS} ${_keisan_bench_warn_basic})
endif()

if(KEISAN_BUILD_EXAMPLES)
    foreach(ex_name
            01_fused_expressions
            02_zero_malloc_rk
            03_sum_factorization
            04_batched_imex
            05_repro_openmp)
        add_executable(${ex_name} examples/${ex_name}.cpp)
        target_link_libraries(${ex_name} PRIVATE keisan::keisan)
        if(TARGET OpenMP::OpenMP_CXX)
            target_link_libraries(${ex_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        keisan_apply_warnings(${ex_name})
        keisan_apply_arch(${ex_name})
    endforeach()
endif()

if(KEISAN_ENABLE_RUNTIME_DISPATCH)
    include(CheckCXXCompilerFlag)

    set(_keisan_dispatch_sources
        src/dispatch/dispatch.cpp
        src/dispatch/kernel_scalar.cpp
    )
    set_source_files_properties(src/dispatch/kernel_scalar.cpp PROPERTIES
        COMPILE_DEFINITIONS "KEISAN_NO_INTRINSICS"
    )
    set(_keisan_dispatch_defs KEISAN_RUNTIME_DISPATCH=1)
    set(_keisan_dispatch_tiers "scalar")

    if(NOT "${CMAKE_CXX_FLAGS}" MATCHES "KEISAN_NO_INTRINSICS")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "amd64|x86_64|AMD64")
            set(_keisan_saved_req "${CMAKE_REQUIRED_FLAGS}")
            set(CMAKE_REQUIRED_FLAGS "-mno-avx -mno-avx2 -mno-fma")
            check_cxx_compiler_flag("-msse2" KEISAN_DISPATCH_CC_SSE2)
            set(CMAKE_REQUIRED_FLAGS "-mfma")
            check_cxx_compiler_flag("-mavx2" KEISAN_DISPATCH_CC_AVX2)
            set(CMAKE_REQUIRED_FLAGS "-mfma")
            check_cxx_compiler_flag("-mavx512f" KEISAN_DISPATCH_CC_AVX512)
            set(CMAKE_REQUIRED_FLAGS "${_keisan_saved_req}")

            if(KEISAN_DISPATCH_CC_SSE2)
                list(APPEND _keisan_dispatch_sources src/dispatch/kernel_sse2.cpp)
                set_source_files_properties(src/dispatch/kernel_sse2.cpp PROPERTIES
                    COMPILE_OPTIONS "-msse2;-mno-avx;-mno-avx2;-mno-fma"
                )
                list(APPEND _keisan_dispatch_defs KEISAN_DISPATCH_HAS_SSE2=1)
                list(APPEND _keisan_dispatch_tiers "sse2")
            endif()
            if(KEISAN_DISPATCH_CC_AVX2)
                list(APPEND _keisan_dispatch_sources src/dispatch/kernel_avx2.cpp)
                set_source_files_properties(src/dispatch/kernel_avx2.cpp PROPERTIES
                    COMPILE_OPTIONS "-mavx2;-mfma"
                )
                list(APPEND _keisan_dispatch_defs KEISAN_DISPATCH_HAS_AVX2=1)
                list(APPEND _keisan_dispatch_tiers "avx2")
            endif()
            if(KEISAN_DISPATCH_CC_AVX512)
                list(APPEND _keisan_dispatch_sources src/dispatch/kernel_avx512.cpp)
                set_source_files_properties(src/dispatch/kernel_avx512.cpp PROPERTIES
                    COMPILE_OPTIONS "-mavx512f;-mfma"
                )
                list(APPEND _keisan_dispatch_defs KEISAN_DISPATCH_HAS_AVX512=1)
                list(APPEND _keisan_dispatch_tiers "avx512")
            endif()
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
            list(APPEND _keisan_dispatch_sources src/dispatch/kernel_neon.cpp)
            list(APPEND _keisan_dispatch_defs KEISAN_DISPATCH_HAS_NEON=1)
            list(APPEND _keisan_dispatch_tiers "neon")
        endif()
    endif()

    add_library(keisan_dispatch STATIC ${_keisan_dispatch_sources})
    add_library(keisan::dispatch ALIAS keisan_dispatch)
    target_link_libraries(keisan_dispatch PUBLIC keisan::keisan)
    target_compile_definitions(keisan_dispatch PUBLIC ${_keisan_dispatch_defs})
    keisan_apply_warnings(keisan_dispatch)
    message(STATUS "keisan: runtime CPU dispatch tiers: ${_keisan_dispatch_tiers}")
endif()

# Installation & find_package(keisan) export rules

install(

        TARGETS keisan

        EXPORT keisanTargets

)



install(

        DIRECTORY include/

        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}

)



configure_package_config_file(

        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keisanConfig.cmake.in"

        "${CMAKE_CURRENT_BINARY_DIR}/keisanConfig.cmake"

        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/keisan"

)



write_basic_package_version_file(

        "${CMAKE_CURRENT_BINARY_DIR}/keisanConfigVersion.cmake"

        VERSION ${PROJECT_VERSION}

        COMPATIBILITY SameMajorVersion

        ARCH_INDEPENDENT

)



install(

        EXPORT keisanTargets

        FILE keisanTargets.cmake

        NAMESPACE keisan::

        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/keisan"

)



install(

        FILES

        "${CMAKE_CURRENT_BINARY_DIR}/keisanConfig.cmake"

        "${CMAKE_CURRENT_BINARY_DIR}/keisanConfigVersion.cmake"

        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/keisan"

)

