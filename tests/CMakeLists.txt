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
