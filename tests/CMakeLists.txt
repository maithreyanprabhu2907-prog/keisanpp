if(NOT KEISAN_BUILD_TESTS)
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../cmake/GoogleTest.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/Eigen.cmake")
add_subdirectory(support)

set(KEISAN_GTEST_JSON_DIR "${CMAKE_BINARY_DIR}/gtest-json")
file(MAKE_DIRECTORY "${KEISAN_GTEST_JSON_DIR}")

add_custom_target(keisan_gtest_targets)

function(keisan_add_gtest target)
    cmake_parse_arguments(ARG "" "" "SOURCES;LABELS;LINK_LIBS;INCLUDE_DIRS" ${ARGN})
    if(ARG_SOURCES)
        set(_sources ${ARG_SOURCES})
    else()
        set(_sources ${ARG_UNPARSED_ARGUMENTS})
    endif()
    if(NOT _sources)
        message(FATAL_ERROR "keisan_add_gtest(${target}) requires at least one source file")
    endif()

    add_executable(${target} ${_sources})
    add_dependencies(keisan_gtest_targets ${target})
    target_link_libraries(${target} PRIVATE keisan::keisan GTest::gtest_main)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(TARGET keisan_test_support)
        target_link_libraries(${target} PRIVATE keisan_test_support)
    endif()
    if(ARG_LINK_LIBS)
        target_link_libraries(${target} PRIVATE ${ARG_LINK_LIBS})
    endif()
    if(ARG_INCLUDE_DIRS)
        target_include_directories(${target} PRIVATE ${ARG_INCLUDE_DIRS})
    endif()
    keisan_apply_warnings(${target})
    keisan_apply_arch(${target})
    set(_keisan_all_cxx_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG} ${CMAKE_CXX_FLAGS_RELEASE} ${CMAKE_CXX_FLAGS_RELWITHDEBINFO} ${CMAKE_CXX_FLAGS_MINSIZEREL}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC AND _keisan_all_cxx_flags MATCHES "-fsanitize=")
        target_compile_options(${target} PRIVATE
            "-fsanitize-ignorelist=${CMAKE_CURRENT_LIST_DIR}/../cmake/sanitizer-ignorelist.txt"
        )
    endif()

    add_test(
        NAME ${target}
        COMMAND ${target}
                "--gtest_output=json:${KEISAN_GTEST_JSON_DIR}/${target}.json"
    )
    if(ARG_LABELS)
        set_tests_properties(${target} PROPERTIES LABELS "${ARG_LABELS}")
    endif()
endfunction()

keisan_add_gtest(
    keisan_support_pilot_test
    SOURCES contracts/support_pilot_test.cpp
    LABELS fast full
)

keisan_add_gtest(
    keisan_views_kmem_contract_test
    SOURCES contracts/views_kmem_contract_test.cpp
    LABELS fast full
)

keisan_add_gtest(
    keisan_core_math_contract_test
    SOURCES contracts/core_math_contract_test.cpp
    LABELS fast full
)

keisan_add_gtest(
    keisan_reduce_contract_test
    SOURCES contracts/reduce_contract_test.cpp
    LABELS fast full
)

keisan_add_gtest(
    keisan_views_kmem_contract_ext_test
    SOURCES contracts/views_kmem_contract_ext_test.cpp
    LABELS full
)

keisan_add_gtest(
    keisan_tensor_contract_test
    SOURCES contracts/tensor_contract_test.cpp
    LABELS full
)

keisan_add_gtest(
    keisan_sparse_contract_test
    SOURCES contracts/sparse_contract_test.cpp
    LABELS full
)

keisan_add_gtest(
    keisan_api_sycl_contract_test
    SOURCES contracts/api_sycl_contract_test.cpp
    LABELS nightly
)

keisan_add_gtest(
    keisan_e2e_test
    SOURCES e2e/e2e_test.cpp
    LABELS fast full
)

keisan_add_gtest(
    keisan_property_contracts_test
    SOURCES unit/property_contracts_test.cpp
    LABELS full
)

keisan_add_gtest(
    keisan_arch_overhaul_test
    SOURCES unit/arch_overhaul_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_tensor_view_nd_test
    SOURCES unit/tensor_view_nd_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_nd_expr_test
    SOURCES unit/nd_expr_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_evaluator_traits_noalias_test
    SOURCES unit/evaluator_traits_noalias_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_views_noalias_test
    SOURCES unit/views_noalias_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_self_adjoint_view_test
    SOURCES unit/self_adjoint_view_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_diagonal_view_test
    SOURCES unit/diagonal_view_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_triangular_view_test
    SOURCES unit/triangular_view_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_roadmap_32_e2e_test
    SOURCES unit/roadmap_32_e2e_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_roadmap_33_checks_test
    SOURCES unit/roadmap_33_checks_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_roadmap_33_integration_test
    SOURCES unit/roadmap_33_integration_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_matrix_free_hardening_test
    SOURCES unit/matrix_free_hardening_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_batched_soa_runtime_test
    SOURCES unit/batched_soa_runtime_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_workstream_test
    SOURCES unit/workstream_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_dg_sumfact_test
    SOURCES unit/dg_sumfact_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_contract_nd_test
    SOURCES unit/contract_nd_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_simd_types_test
    SOURCES unit/simd_types_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_scalable_isa_test
    SOURCES unit/scalable_isa_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_simd_math_elementary_test
    SOURCES unit/simd_math_elementary_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_simd_math_special_test
    SOURCES unit/simd_math_special_test.cpp
    LABELS unit
)

keisan_add_gtest(
    keisan_custom_assert_hook_test
    SOURCES unit/custom_assert_hook_test.cpp
    LABELS unit full
)

keisan_add_gtest(
    keisan_custom_assert_msg_hook_test
    SOURCES unit/custom_assert_msg_hook_test.cpp
    LABELS unit full
)

if(KEISAN_ENABLE_RUNTIME_DISPATCH)
    find_package(Threads REQUIRED)
    keisan_add_gtest(
        keisan_dispatch_test
        SOURCES unit/dispatch_test.cpp
        LINK_LIBS keisan::dispatch Threads::Threads
        LABELS unit full
    )
    keisan_add_gtest(
        keisan_dispatch_init_tsan_test
        SOURCES unit/dispatch_init_tsan_test.cpp
        LINK_LIBS keisan::dispatch Threads::Threads
        LABELS unit full
    )
endif()

if(KEISAN_BUILD_EIGEN_TESTS)
    if(NOT TARGET support_eigen)
        message(FATAL_ERROR "KEISAN_BUILD_EIGEN_TESTS=ON requires Eigen3 5.0+ and support_eigen target")
    endif()
    keisan_add_gtest(
        keisan_eigen_kcore_test
        SOURCES differential/eigen/test_kcore.cpp
        LINK_LIBS support_eigen
        LABELS full
    )
    keisan_add_gtest(
        keisan_eigen_kreduce_test
        SOURCES differential/eigen/test_kreduce.cpp
        LINK_LIBS support_eigen
        LABELS full
    )
    keisan_add_gtest(
        keisan_eigen_ktensor_test
        SOURCES differential/eigen/test_ktensor.cpp
        LINK_LIBS support_eigen
        LABELS full
    )
    keisan_add_gtest(
        keisan_eigen_views_test
        SOURCES differential/eigen/test_views.cpp
        LINK_LIBS support_eigen
        LABELS full
    )
    keisan_add_gtest(
        keisan_eigen_sparse_test
        SOURCES differential/eigen/test_sparse.cpp
        LINK_LIBS support_eigen
        LABELS full
    )
    keisan_add_gtest(
        keisan_eigen_dg_sumfact_test
        SOURCES differential/eigen/test_dg_sumfact.cpp
        LINK_LIBS support_eigen
        LABELS full
    )
endif()

if(KEISAN_BUILD_MPFR_TESTS)
    find_path(MPFR_INCLUDE_DIR mpfr.h REQUIRED)
    find_library(MPFR_LIBRARY mpfr REQUIRED)
    find_library(GMP_LIBRARY gmp REQUIRED)
    keisan_add_gtest(
        keisan_mpfr_oracle_gtest
        SOURCES differential/mpfr/mpfr_oracle_test.cpp
        LINK_LIBS ${MPFR_LIBRARY} ${GMP_LIBRARY}
        INCLUDE_DIRS ${MPFR_INCLUDE_DIR}
        LABELS full
    )
    keisan_add_gtest(
        keisan_elementary_math_oracle_test
        SOURCES differential/mpfr/elementary_math_oracle_test.cpp
        LINK_LIBS ${MPFR_LIBRARY} ${GMP_LIBRARY}
        INCLUDE_DIRS ${MPFR_INCLUDE_DIR}
        LABELS full
    )
    keisan_add_gtest(
        keisan_special_math_oracle_test
        SOURCES differential/mpfr/special_math_oracle_test.cpp
        LINK_LIBS ${MPFR_LIBRARY} ${GMP_LIBRARY}
        INCLUDE_DIRS ${MPFR_INCLUDE_DIR}
        LABELS full
    )
endif()

set(_keisan_death_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG} ${CMAKE_CXX_FLAGS_RELEASE} ${CMAKE_CXX_FLAGS_RELWITHDEBINFO} ${CMAKE_CXX_FLAGS_MINSIZEREL}")
set(_keisan_skip_death FALSE)
if(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
    set(_keisan_skip_death TRUE)
endif()
if(_keisan_death_flags MATCHES "KEISAN_NO_CHECKS|KEISAN_NO_EXCEPTIONS|KEISAN_NO_INTRINSICS|KEISAN_NO_STD_SIMD|KEISAN_STRICT_ZERO_MALLOC|-fsanitize=thread")
    set(_keisan_skip_death TRUE)
endif()
if(WIN32)
    set(_keisan_skip_death TRUE)
endif()

if(_keisan_skip_death)
    message(STATUS "Skipping deterministic abort death tests for this configuration")
else()
    keisan_add_gtest(
        keisan_deterministic_abort_death_test
        SOURCES death/deterministic_abort_death_test.cpp
        LABELS full death
    )
    keisan_add_gtest(
        keisan_fatal_diagnostics_noexcept_ndebug_death_test
        SOURCES death/fatal_diagnostics_noexcept_ndebug_death_test.cpp
        LABELS full death
    )
    target_compile_definitions(keisan_fatal_diagnostics_noexcept_ndebug_death_test PRIVATE
        KEISAN_NO_EXCEPTIONS
        NDEBUG
    )
    if(NOT MSVC)
        target_compile_options(keisan_fatal_diagnostics_noexcept_ndebug_death_test PRIVATE -fno-exceptions)
    endif()
endif()

if(KEISAN_BUILD_MACRO_MATRIX_TESTS)
    set(KEISAN_GTEST_MATRIX_JSON_DIR "${CMAKE_BINARY_DIR}/gtest-json-matrix")
    file(MAKE_DIRECTORY "${KEISAN_GTEST_MATRIX_JSON_DIR}")

    function(keisan_add_matrix_gtest target_name source_file)
        cmake_parse_arguments(ARG "NO_EXCEPTIONS" "" "DEFS" ${ARGN})
        add_executable(${target_name} ${source_file})
        target_link_libraries(${target_name} PRIVATE keisan::keisan GTest::gtest_main)
        if(TARGET OpenMP::OpenMP_CXX)
            target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        if(TARGET keisan_test_support)
            target_link_libraries(${target_name} PRIVATE keisan_test_support)
        endif()
        if(ARG_DEFS)
            target_compile_definitions(${target_name} PRIVATE ${ARG_DEFS})
        endif()
        if(ARG_NO_EXCEPTIONS)
            if(NOT MSVC)
                target_compile_options(${target_name} PRIVATE -fno-exceptions)
            endif()
        endif()
        keisan_apply_warnings(${target_name})
        keisan_apply_arch(${target_name})
        set(_keisan_all_cxx_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG} ${CMAKE_CXX_FLAGS_RELEASE} ${CMAKE_CXX_FLAGS_RELWITHDEBINFO} ${CMAKE_CXX_FLAGS_MINSIZEREL}")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC AND _keisan_all_cxx_flags MATCHES "-fsanitize=")
            target_compile_options(${target_name} PRIVATE
                "-fsanitize-ignorelist=${CMAKE_CURRENT_LIST_DIR}/../cmake/sanitizer-ignorelist.txt"
            )
        endif()
        add_test(
            NAME ${target_name}
            COMMAND ${target_name}
                    "--gtest_output=json:${KEISAN_GTEST_MATRIX_JSON_DIR}/${target_name}.json"
        )
        set_tests_properties(${target_name} PROPERTIES LABELS "macro_matrix")
    endfunction()

    foreach(_pair
            "core_math:contracts/core_math_contract_test.cpp"
            "reduce:contracts/reduce_contract_test.cpp"
            "views_kmem_ext:contracts/views_kmem_contract_ext_test.cpp")
        string(REPLACE ":" ";" _parts "${_pair}")
        list(GET _parts 0 _name)
        list(GET _parts 1 _src)

        keisan_add_matrix_gtest(${_name}_strict_zero_malloc_test ${_src} DEFS KEISAN_STRICT_ZERO_MALLOC)
        keisan_add_matrix_gtest(${_name}_no_checks_test ${_src} DEFS KEISAN_NO_CHECKS)
        keisan_add_matrix_gtest(${_name}_no_intrinsics_test ${_src} DEFS KEISAN_NO_INTRINSICS)
        keisan_add_matrix_gtest(${_name}_no_std_simd_test ${_src} DEFS KEISAN_NO_STD_SIMD)
        keisan_add_matrix_gtest(${_name}_no_exceptions_test ${_src} DEFS KEISAN_NO_EXCEPTIONS NO_EXCEPTIONS)
        keisan_add_matrix_gtest(${_name}_no_exceptions_no_checks_test ${_src} DEFS KEISAN_NO_EXCEPTIONS KEISAN_NO_CHECKS NO_EXCEPTIONS)
    endforeach()
endif()
