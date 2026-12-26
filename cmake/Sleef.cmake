# Dev-only optional SLEEF dependency for 4-way simd_math_bench comparisons.
# Included only when KEISAN_BUILD_BENCHMARKS=ON and KEISAN_BUILD_SLEEF_BENCH=ON.
if(NOT KEISAN_BUILD_BENCHMARKS OR NOT KEISAN_BUILD_SLEEF_BENCH)
    return()
endif()

if(NOT TARGET sleef AND NOT TARGET sleef::sleef)
    find_package(sleef QUIET)
endif()

if(NOT TARGET sleef AND NOT TARGET sleef::sleef)
    include(FetchContent)
    set(SLEEF_BUILD_SHARED_LIBS OFF CACHE BOOL "Build SLEEF as static lib" FORCE)
    set(SLEEF_BUILD_TESTS OFF CACHE BOOL "Build SLEEF tests" FORCE)
    set(SLEEF_BUILD_DFT OFF CACHE BOOL "Build SLEEF DFT" FORCE)
    set(SLEEF_BUILD_GNUABI_LIBS OFF CACHE BOOL "Build SLEEF GNUABI libs" FORCE)
    set(SLEEF_BUILD_QUAD OFF CACHE BOOL "Build SLEEF quad precision" FORCE)
    set(SLEEF_BUILD_SCALAR_LIB OFF CACHE BOOL "Build SLEEF scalar lib" FORCE)
    set(SLEEF_BUILD_BENCH OFF CACHE BOOL "Build SLEEF bench" FORCE)
    set(SLEEF_DISABLE_OPENMP ON CACHE BOOL "Disable OpenMP in SLEEF" FORCE)
    set(SLEEF_DISABLE_SSL ON CACHE BOOL "Disable OpenSSL in SLEEF" FORCE)
    set(SLEEF_ENABLE_TLFLOAT OFF CACHE BOOL "Disable tlfloat in SLEEF" FORCE)

    # SHA256 verified against https://github.com/shibatch/sleef/archive/refs/tags/3.9.0.tar.gz
    FetchContent_Declare(
        sleef
        URL https://github.com/shibatch/sleef/archive/refs/tags/3.9.0.tar.gz
        URL_HASH SHA256=af60856abac08a3b5e72a8d156dd71fec1f7ac23de8ee67793f45f9edcdf0908
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(sleef)
endif()

# Ensure SLEEF headers are treated as SYSTEM so -Wpedantic -Werror does not fire on sleef.h.
foreach(_keisan_sleef_candidate sleef sleef::sleef)
    if(TARGET ${_keisan_sleef_candidate})
        get_target_property(_keisan_sleef_target ${_keisan_sleef_candidate} ALIASED_TARGET)
        if(NOT _keisan_sleef_target)
            set(_keisan_sleef_target ${_keisan_sleef_candidate})
        endif()
        get_target_property(_keisan_sleef_imported ${_keisan_sleef_target} IMPORTED)
        if(NOT _keisan_sleef_imported)
            get_target_property(_keisan_sleef_dirs ${_keisan_sleef_target} INTERFACE_INCLUDE_DIRECTORIES)
            if(_keisan_sleef_dirs)
                set_target_properties(${_keisan_sleef_target} PROPERTIES
                    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_keisan_sleef_dirs}"
                )
            endif()
            if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.25")
                set_target_properties(${_keisan_sleef_target} PROPERTIES SYSTEM TRUE)
            endif()
        endif()
        unset(_keisan_sleef_target)
        unset(_keisan_sleef_imported)
        unset(_keisan_sleef_dirs)
    endif()
endforeach()
unset(_keisan_sleef_candidate)
