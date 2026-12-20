if(NOT KEISAN_BUILD_TESTS)
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../cmake/GoogleTest.cmake")
add_subdirectory(support)

set(KEISAN_GTEST_JSON_DIR "${CMAKE_BINARY_DIR}/gtest-json")
file(MAKE_DIRECTORY "${KEISAN_GTEST_JSON_DIR}")

add_custom_target(keisan_gtest_targets)

function(keisan_add_gtest target)
    cmake_parse_arguments(ARG "" "" "SOURCES;LABELS" ${ARGN})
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
    keisan_apply_warnings(${target})
    keisan_apply_arch(${target})
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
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
endif()
