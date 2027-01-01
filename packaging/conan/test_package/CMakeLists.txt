cmake_minimum_required(VERSION 3.21)
project(keisanpp_test_package LANGUAGES CXX)

find_package(keisan 1.0 REQUIRED CONFIG)

if(NOT TARGET keisan::keisan)
    message(FATAL_ERROR "find_package(keisan) did not export target keisan::keisan")
endif()

add_executable(test_package test_package.cpp)
target_link_libraries(test_package PRIVATE keisan::keisan)
target_compile_features(test_package PRIVATE cxx_std_20)
target_compile_options(test_package PRIVATE -Wall -Wextra -Wpedantic -Werror)
