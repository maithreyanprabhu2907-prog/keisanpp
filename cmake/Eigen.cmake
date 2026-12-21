# Dev-only pinned Eigen 5.0.0 dependency. Included only when KEISAN_BUILD_TESTS=ON
# and KEISAN_BUILD_EIGEN_TESTS=ON.
if(NOT KEISAN_BUILD_TESTS OR NOT KEISAN_BUILD_EIGEN_TESTS)
    return()
endif()

if(NOT TARGET Eigen3::Eigen)
    find_package(Eigen3 5.0 QUIET NO_MODULE)
endif()

if(NOT TARGET Eigen3::Eigen)
    include(FetchContent)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "Build Eigen documentation" FORCE)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "Build Eigen tests" FORCE)
    set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "Build Eigen pkgconfig" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "Build testing" FORCE)

    # SHA256 verified against https://gitlab.com/libeigen/eigen/-/archive/5.0.0/eigen-5.0.0.tar.gz
    FetchContent_Declare(
        Eigen3
        URL https://gitlab.com/libeigen/eigen/-/archive/5.0.0/eigen-5.0.0.tar.gz
        URL_HASH SHA256=315c881e19e17542a7d428c5aa37d113c89b9500d350c433797b730cd449c056
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(Eigen3)
endif()

# Ensure Eigen headers are treated as SYSTEM so -Wpedantic -Werror does not fire
# on Eigen internals when sourced via FetchContent (IMPORTED targets are already SYSTEM).
if(TARGET Eigen3::Eigen)
    get_target_property(_keisan_eigen_target Eigen3::Eigen ALIASED_TARGET)
    if(NOT _keisan_eigen_target)
        set(_keisan_eigen_target Eigen3::Eigen)
    endif()
    get_target_property(_keisan_eigen_imported ${_keisan_eigen_target} IMPORTED)
    if(NOT _keisan_eigen_imported)
        get_target_property(_keisan_eigen_dirs ${_keisan_eigen_target} INTERFACE_INCLUDE_DIRECTORIES)
        if(_keisan_eigen_dirs)
            set_target_properties(${_keisan_eigen_target} PROPERTIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_keisan_eigen_dirs}"
            )
        endif()
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.25")
            set_target_properties(${_keisan_eigen_target} PROPERTIES SYSTEM TRUE)
        endif()
    endif()
    unset(_keisan_eigen_target)
    unset(_keisan_eigen_imported)
    unset(_keisan_eigen_dirs)
endif()
