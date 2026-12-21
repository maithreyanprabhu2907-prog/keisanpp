cmake_minimum_required(VERSION 3.21)



project(keisan

        VERSION 1.0.0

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
option(KEISAN_BUILD_EXAMPLES "Build keisan runnable examples" OFF)
option(KEISAN_ENABLE_AVX2 "Enable AVX2/FMA flags on tests and examples on x86_64" OFF)
option(KEISAN_ENABLE_AVX512 "Enable AVX-512F/FMA flags on tests, examples, and benchmarks on x86_64" OFF)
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
if(CMAKE_SYSTEM_PROCESSOR MATCHES "amd64|x86_64|AMD64")
    if(KEISAN_ENABLE_AVX512)
        set(KEISAN_ARCH_FLAGS "-mavx512f" "-mfma")
    else()
        set(KEISAN_ARCH_FLAGS "-mavx2" "-mfma")
    endif()
endif()

function(keisan_apply_warnings target)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target} PRIVATE -Wrestrict -Wstrict-aliasing=3)
    endif()
endfunction()

function(keisan_apply_arch target)
    if((KEISAN_ENABLE_AVX512 OR KEISAN_ENABLE_AVX2) AND KEISAN_ARCH_FLAGS)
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

    add_executable(benchmark benchmarks/benchmark.cpp)
    target_link_libraries(benchmark PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(benchmark PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        ${KEISAN_ARCH_FLAGS}
        -Wall
        -Wextra
    )

    add_executable(regression_bench benchmarks/regression_bench.cpp)
    target_link_libraries(regression_bench PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(regression_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(regression_bench PRIVATE
        $<$<CONFIG:Release>:-O3>
        ${KEISAN_ARCH_FLAGS}
        -Wall -Wextra -Wpedantic -Werror
    )

    foreach(bench_name bench_core_reduce bench_tensor_views bench_sparse)
        add_executable(${bench_name} benchmarks/${bench_name}.cpp)
        target_link_libraries(${bench_name} PRIVATE keisan::keisan)
        if(TARGET OpenMP::OpenMP_CXX)
            target_link_libraries(${bench_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        target_compile_options(${bench_name} PRIVATE
            $<$<CONFIG:Release>:-O3>
            ${KEISAN_ARCH_FLAGS}
            -Wall -Wextra -Wpedantic -Werror
        )
    endforeach()

    add_executable(odd_bench benchmarks/odd_bench.cpp)
    target_link_libraries(odd_bench PRIVATE keisan::keisan)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(odd_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(odd_bench PRIVATE
        $<$<CONFIG:Release>:-O3>
        ${KEISAN_ARCH_FLAGS}
        -Wall -Wextra -Wpedantic -Werror
    )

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

    target_compile_options(bench_ofast PRIVATE $<$<CONFIG:Release>:-Ofast> ${KEISAN_ARCH_FLAGS} -Wall -Wextra)
    target_compile_options(bench_o3 PRIVATE $<$<CONFIG:Release>:-O3> ${KEISAN_ARCH_FLAGS} -Wall -Wextra)
    target_compile_options(bench_os PRIVATE $<$<CONFIG:Release>:-Os> ${KEISAN_ARCH_FLAGS} -Wall -Wextra)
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

