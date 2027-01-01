if(NOT TARGET Eigen3::Eigen)
    find_package(Eigen3 5.0 QUIET NO_MODULE)
endif()

# OBJECT library so zero_malloc.cpp's global operator new/delete overrides are
# always linked directly before stdlib archives/shared libraries (e.g. -lc++abi).
add_library(keisan_test_support OBJECT zero_malloc.cpp)
target_include_directories(keisan_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(keisan_test_support PUBLIC keisan::keisan GTest::gtest)
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(keisan_test_support PRIVATE OpenMP::OpenMP_CXX)
endif()
keisan_apply_warnings(keisan_test_support)
keisan_apply_arch(keisan_test_support)

if(TARGET Eigen3::Eigen)
    add_library(keisan_test_support_eigen INTERFACE)
    target_include_directories(
        keisan_test_support_eigen INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/.."
    )
    target_link_libraries(
        keisan_test_support_eigen INTERFACE Eigen3::Eigen
    )
    add_library(support_eigen ALIAS keisan_test_support_eigen)
endif()
