# Dev-only optional xsimd dependency for 3-way simd_math_bench comparisons.
# Included only when KEISAN_BUILD_BENCHMARKS=ON and KEISAN_BUILD_XSIMD_BENCH=ON.
if(NOT KEISAN_BUILD_BENCHMARKS OR NOT KEISAN_BUILD_XSIMD_BENCH)
    return()
endif()

if(NOT TARGET xsimd AND NOT TARGET xsimd::xsimd)
    find_package(xsimd QUIET)
endif()

if(NOT TARGET xsimd AND NOT TARGET xsimd::xsimd)
    include(FetchContent)
    set(BUILD_TESTS OFF CACHE BOOL "Build xsimd tests" FORCE)
    set(BUILD_BENCHMARK OFF CACHE BOOL "Build xsimd benchmarks" FORCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "Build xsimd examples" FORCE)
    set(ENABLE_XTL_COMPLEX OFF CACHE BOOL "Disable xtl complex support in xsimd" FORCE)

    # SHA256 verified against https://github.com/xtensor-stack/xsimd/archive/refs/tags/14.3.0.tar.gz
    FetchContent_Declare(
        xsimd
        URL https://github.com/xtensor-stack/xsimd/archive/refs/tags/14.3.0.tar.gz
        URL_HASH SHA256=b3d50e7a73fbf4642ceef30131c93414901d69eee41c2a5302db650b03e2c792
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(xsimd)
endif()

# Ensure xsimd headers are treated as SYSTEM so -Wpedantic -Werror does not fire
# on xsimd internals when sourced via FetchContent (IMPORTED targets are already SYSTEM).
foreach(_keisan_xsimd_candidate xsimd xsimd::xsimd)
    if(TARGET ${_keisan_xsimd_candidate})
        get_target_property(_keisan_xsimd_target ${_keisan_xsimd_candidate} ALIASED_TARGET)
        if(NOT _keisan_xsimd_target)
            set(_keisan_xsimd_target ${_keisan_xsimd_candidate})
        endif()
        get_target_property(_keisan_xsimd_imported ${_keisan_xsimd_target} IMPORTED)
        if(NOT _keisan_xsimd_imported)
            get_target_property(_keisan_xsimd_dirs ${_keisan_xsimd_target} INTERFACE_INCLUDE_DIRECTORIES)
            if(_keisan_xsimd_dirs)
                set_target_properties(${_keisan_xsimd_target} PROPERTIES
                    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_keisan_xsimd_dirs}"
                )
            endif()
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.25")
                set_target_properties(${_keisan_xsimd_target} PROPERTIES SYSTEM TRUE)
            endif()
        endif()
        unset(_keisan_xsimd_target)
        unset(_keisan_xsimd_imported)
        unset(_keisan_xsimd_dirs)
    endif()
endforeach()
unset(_keisan_xsimd_candidate)
