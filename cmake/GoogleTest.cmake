# Dev-only pinned GoogleTest dependency. Included only when KEISAN_BUILD_TESTS=ON.
if(NOT KEISAN_BUILD_TESTS)
    return()
endif()

include(FetchContent)

if(NOT TARGET GTest::gtest_main)
    set(BUILD_GMOCK OFF CACHE BOOL "Build Google Mock" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "Install GoogleTest" FORCE)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/b514bdc898e2951020cbdca1304b75f5950d1f59.tar.gz
        URL_HASH SHA256=9257316d65d6259f6596bc4fa5464092305ab3f3d9dc6d7e5780ab462d8baa64
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    # libstdc++ std::string::_M_disjunct compares unrelated pointers; keep the
    # pointer-pair sanitizers on our tests while excluding third-party gtest.
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    set(_keisan_gtest_all_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG} ${CMAKE_CXX_FLAGS_RELEASE} ${CMAKE_CXX_FLAGS_RELWITHDEBINFO} ${CMAKE_CXX_FLAGS_MINSIZEREL}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC AND _keisan_gtest_all_flags MATCHES "-fsanitize=")
        if(TARGET gtest)
            target_compile_options(gtest PRIVATE -fno-sanitize=pointer-compare -fno-sanitize=pointer-subtract)
        endif()
        if(TARGET gtest_main)
            target_compile_options(gtest_main PRIVATE -fno-sanitize=pointer-compare -fno-sanitize=pointer-subtract)
        endif()
    endif()
    unset(_keisan_gtest_all_flags)
endif()
