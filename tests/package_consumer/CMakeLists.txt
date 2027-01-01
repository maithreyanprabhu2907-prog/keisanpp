cmake_minimum_required(VERSION 3.21)
project(keisan_package_consumer LANGUAGES CXX)

find_package(keisan 1.1 REQUIRED CONFIG)

if(NOT keisan_FOUND)
    message(FATAL_ERROR "find_package(keisan) did not set keisan_FOUND")
endif()

if(NOT DEFINED keisan_VERSION OR keisan_VERSION STREQUAL "")
    message(FATAL_ERROR "find_package(keisan) did not export keisan_VERSION")
endif()

if(DEFINED KEISAN_EXPECTED_VERSION AND NOT KEISAN_EXPECTED_VERSION STREQUAL "")
    if(NOT keisan_VERSION STREQUAL KEISAN_EXPECTED_VERSION)
        message(FATAL_ERROR
            "keisan_VERSION mismatch: got '${keisan_VERSION}', expected '${KEISAN_EXPECTED_VERSION}'")
    endif()
endif()

if(NOT TARGET keisan::keisan)
    message(FATAL_ERROR "find_package(keisan) did not export target keisan::keisan")
endif()

get_target_property(_keisan_target_type keisan::keisan TYPE)
if(NOT _keisan_target_type STREQUAL "INTERFACE_LIBRARY")
    message(FATAL_ERROR
        "Expected keisan::keisan to be INTERFACE_LIBRARY, got '${_keisan_target_type}'")
endif()

get_target_property(_keisan_include_dirs keisan::keisan INTERFACE_INCLUDE_DIRECTORIES)
if(NOT _keisan_include_dirs)
    message(FATAL_ERROR "keisan::keisan exports empty INTERFACE_INCLUDE_DIRECTORIES")
endif()

set(_keisan_found_umbrella FALSE)
foreach(_inc_dir IN LISTS _keisan_include_dirs)
    if(NOT EXISTS "${_inc_dir}")
        message(FATAL_ERROR "Exported include directory does not exist: ${_inc_dir}")
    endif()
    if(EXISTS "${_inc_dir}/keisan/keisan.hpp")
        set(_keisan_found_umbrella TRUE)
    endif()
    if(DEFINED KEISAN_EXPECTED_INSTALL_PREFIX AND NOT KEISAN_EXPECTED_INSTALL_PREFIX STREQUAL "")
        cmake_path(NORMAL_PATH _inc_dir OUTPUT_VARIABLE _inc_dir_norm)
        cmake_path(NORMAL_PATH KEISAN_EXPECTED_INSTALL_PREFIX OUTPUT_VARIABLE _prefix_norm)
        cmake_path(IS_PREFIX _prefix_norm "${_inc_dir_norm}" NORMALIZE _is_under_prefix)
        if(NOT _is_under_prefix)
            message(FATAL_ERROR
                "Exported include directory '${_inc_dir_norm}' is outside install prefix '${_prefix_norm}'")
        endif()
    endif()
endforeach()
if(NOT _keisan_found_umbrella)
    message(FATAL_ERROR
        "None of keisan::keisan INTERFACE_INCLUDE_DIRECTORIES contain keisan/keisan.hpp: ${_keisan_include_dirs}")
endif()

get_target_property(_keisan_compile_features keisan::keisan INTERFACE_COMPILE_FEATURES)
if(NOT _keisan_compile_features OR NOT "cxx_std_20" IN_LIST _keisan_compile_features)
    message(FATAL_ERROR
        "Expected keisan::keisan INTERFACE_COMPILE_FEATURES to contain cxx_std_20, got '${_keisan_compile_features}'")
endif()

message(STATUS "Verified keisan ${keisan_VERSION} (includes: ${_keisan_include_dirs})")

add_executable(keisan_package_consumer main.cpp)
target_link_libraries(keisan_package_consumer PRIVATE keisan::keisan)
target_compile_options(keisan_package_consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
