set(VCPKG_BUILD_TYPE release) # header-only port

# Template portfile: replace SHA512 0 with the verified digest of the v${VERSION}
# GitHub release archive before submitting to vcpkg or a curated registry.
vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO maithreyanprabhu2907-prog/keisanpp
    REF "v${VERSION}"
    SHA512 0
    HEAD_REF master
)

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    OPTIONS
        -DKEISAN_BUILD_TESTS=OFF
        -DKEISAN_BUILD_BENCHMARKS=OFF
        -DKEISAN_BUILD_EXAMPLES=OFF
        -DKEISAN_BUILD_FUZZERS=OFF
        -DKEISAN_BUILD_FUZZ_REPLAY=OFF
        -DKEISAN_BUILD_MACRO_MATRIX_TESTS=OFF
        -DKEISAN_BUILD_SYCL_TESTS=OFF
        -DKEISAN_BUILD_MPFR_TESTS=OFF
        -DKEISAN_BUILD_EIGEN_TESTS=OFF
        -DKEISAN_NATIVE_ISA=OFF
)

vcpkg_cmake_install()
vcpkg_cmake_config_fixup(PACKAGE_NAME keisan CONFIG_PATH "lib/cmake/keisan")

# Header-only library: remove empty lib and debug directories if created.
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug")
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/lib")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")
