cmake_minimum_required(VERSION 3.21)

project(keisan_eigen_tools
    VERSION 1.0.0
    DESCRIPTION "Standalone Eigen3 comparison test suite for keisanpp"
    LANGUAGES CXX
)

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Standalone header-only target pointing directly at ../include (independent of root CMakeLists.txt)
add_library(keisan_headers INTERFACE)
target_compile_features(keisan_headers INTERFACE cxx_std_20)
target_include_directories(keisan_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
)

# Find system Eigen3, or fall back to FetchContent
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    find_package(Eigen3 QUIET)
endif()

if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found on system; fetching Eigen 3.4.0 via FetchContent...")
    include(FetchContent)
    # Eigen 3.4.0 uses cmake_minimum_required(VERSION 3.5.0); allow CMake 4.x to configure it cleanly.
    if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
        set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
    endif()
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        Eigen3
        URL            https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(Eigen3)
endif()

find_package(OpenMP QUIET)

# ----------------------------------------------------------------------------
# Domain comparison test sources
# Add domain test .cpp files here (each should #include "common.hpp" and
# register tests with KEISAN_TEST(name) { ... }).
# ----------------------------------------------------------------------------
set(KEISAN_COMPARE_SOURCES
    test_kcore.cpp
    test_kreduce.cpp
    test_ktensor.cpp
    test_views.cpp
    test_sparse.cpp
)

add_executable(keisan_eigen_compare
    main.cpp
    ${KEISAN_COMPARE_SOURCES}
)

target_link_libraries(keisan_eigen_compare PRIVATE
    keisan_headers
    Eigen3::Eigen
)

if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(keisan_eigen_compare PRIVATE OpenMP::OpenMP_CXX)
endif()

target_compile_options(keisan_eigen_compare PRIVATE -Wall -Wextra)

enable_testing()
add_test(NAME keisan_eigen_compare COMMAND keisan_eigen_compare)
