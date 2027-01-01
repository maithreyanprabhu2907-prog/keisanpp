# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack.package import *


class Keisanpp(CMakePackage):
    """Zero-allocation header-only C++20 vector, tensor, and sparse linear
    algebra library with portable SIMD and OpenMP/SYCL expression templates."""

    homepage = "https://github.com/maithreyanprabhu2907-prog/keisanpp"
    url = "https://github.com/maithreyanprabhu2907-prog/keisanpp/archive/refs/tags/v1.1.0.tar.gz"
    git = "https://github.com/maithreyanprabhu2907-prog/keisanpp.git"

    maintainers("maithreyanprabhu2907-prog")

    license("AGPL-3.0-or-later", checked_by="maithreyanprabhu2907-prog")

    version("master", branch="master")
    # Pinned to the immutable v1.1.0 tag commit. Switch to a verified tarball
    # sha256 (via `spack checksum keisanpp`) before submitting upstream.
    version("1.1.0", tag="v1.1.0", commit="5b8bf82d3aa5e78c0cc3df30b50271aa2c288bf6")

    depends_on("cxx", type="build")
    depends_on("cmake@3.21:", type="build")

    conflicts("platform=darwin", msg="keisanpp release-gated builds support Linux only")
    conflicts("platform=windows", msg="keisanpp release-gated builds support Linux only")

    def cmake_args(self):
        return [
            self.define("KEISAN_BUILD_TESTS", False),
            self.define("KEISAN_BUILD_BENCHMARKS", False),
            self.define("KEISAN_BUILD_EXAMPLES", False),
            self.define("KEISAN_BUILD_FUZZERS", False),
            self.define("KEISAN_BUILD_FUZZ_REPLAY", False),
            self.define("KEISAN_BUILD_MACRO_MATRIX_TESTS", False),
            self.define("KEISAN_BUILD_SYCL_TESTS", False),
            self.define("KEISAN_BUILD_MPFR_TESTS", False),
            self.define("KEISAN_BUILD_EIGEN_TESTS", False),
            self.define("KEISAN_NATIVE_ISA", False),
        ]
