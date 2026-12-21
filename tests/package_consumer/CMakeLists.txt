cmake_minimum_required(VERSION 3.21)
project(keisan_package_consumer LANGUAGES CXX)

find_package(keisan 1.0 REQUIRED CONFIG)

add_executable(keisan_package_consumer main.cpp)
target_link_libraries(keisan_package_consumer PRIVATE keisan::keisan)
target_compile_options(keisan_package_consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
