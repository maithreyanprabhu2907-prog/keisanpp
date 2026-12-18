find_package(Eigen3 5.0 QUIET NO_MODULE)

add_library(keisan_test_support STATIC zero_malloc.cpp)
target_include_directories(keisan_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(keisan_test_support PUBLIC keisan::keisan GTest::gtest)
if(TARGET Eigen3::Eigen)
    # Private include path only; non-differential consumers do not link Eigen.
    target_link_libraries(keisan_test_support PRIVATE Eigen3::Eigen)
endif()
keisan_apply_warnings(keisan_test_support)
keisan_apply_arch(keisan_test_support)

if(TARGET Eigen3::Eigen)
    add_library(keisan_test_support_eigen INTERFACE)
    target_include_directories(
        keisan_test_support_eigen INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
    target_link_libraries(
        keisan_test_support_eigen INTERFACE keisan_test_support Eigen3::Eigen
    )
    add_library(support_eigen ALIAS keisan_test_support_eigen)
endif()
