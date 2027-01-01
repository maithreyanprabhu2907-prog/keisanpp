import os

from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.build import check_min_cppstd
from conan.tools.files import copy, get
from conan.tools.layout import basic_layout


class KeisanppConan(ConanFile):
    name = "keisanpp"
    version = "1.1.0"
    package_type = "header-library"
    description = (
        "Zero-allocation header-only C++20 vector, tensor, and sparse linear "
        "algebra library"
    )
    license = "AGPL-3.0-or-later"
    url = "https://github.com/maithreyanprabhu2907-prog/keisanpp"
    homepage = "https://github.com/maithreyanprabhu2907-prog/keisanpp"
    topics = (
        "header-only",
        "linear-algebra",
        "simd",
        "tensor",
        "sparse",
        "zero-allocation",
        "cpp20",
    )
    settings = "os", "arch", "compiler", "build_type"
    no_copy_source = True

    def layout(self):
        basic_layout(self, src_folder="src")

    def package_id(self):
        self.info.clear()

    def validate(self):
        if self.settings.os != "Linux":
            raise ConanInvalidConfiguration(
                "keisanpp release-gated builds support Linux only."
            )
        if self.settings.compiler.get_safe("cppstd"):
            check_min_cppstd(self, 20)

    def source(self):
        # Add sha256="<verified-tarball-sha256>" (or move to conandata.yml)
        # before submitting this recipe to ConanCenter or a production remote.
        get(
            self,
            url=(
                "https://github.com/maithreyanprabhu2907-prog/keisanpp/"
                f"archive/refs/tags/v{self.version}.tar.gz"
            ),
            strip_root=True,
        )

    def build(self):
        pass

    def package(self):
        copy(
            self,
            "LICENSE",
            src=self.source_folder,
            dst=os.path.join(self.package_folder, "licenses"),
        )
        copy(
            self,
            "*",
            src=os.path.join(self.source_folder, "include"),
            dst=os.path.join(self.package_folder, "include"),
        )

    def package_info(self):
        self.cpp_info.bindirs = []
        self.cpp_info.libdirs = []
        self.cpp_info.set_property("cmake_file_name", "keisan")
        self.cpp_info.set_property("cmake_target_name", "keisan::keisan")
