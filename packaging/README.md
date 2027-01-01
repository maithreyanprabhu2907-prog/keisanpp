# Packaging Recipes for `keisan++` (`keisan`)

Header-only, zero-runtime-dependency packaging manifests and recipes matching `CMakeLists.txt` (`VERSION 1.1.0`, license `AGPL-3.0-or-later`).

## Layout

| Manager | Path | Notes |
|---|---|---|
| **vcpkg** | [`vcpkg/vcpkg.json`](vcpkg/vcpkg.json), [`vcpkg/portfile.cmake`](vcpkg/portfile.cmake) | Copy into `<overlay-ports>/keisanpp/` (or `<vcpkg>/ports/keisanpp/`). Uses only build-time host dependencies `vcpkg-cmake` and `vcpkg-cmake-config`. |
| **Conan 2** | [`conan/conanfile.py`](conan/conanfile.py), [`conan/test_package/`](conan/test_package/) | `package_type = "header-library"`, exports `find_package(keisan REQUIRED CONFIG)` and target `keisan::keisan`. |
| **Spack** | [`spack/package.py`](spack/package.py) | Copy into `<repo>/packages/keisanpp/package.py`. Builds with `CMakePackage` and installs header-only CMake config files. |

## Release Tag & Checksum Notes

- Git release tags follow `v<major>.<minor>.<patch>` and match `project(keisan VERSION <major>.<minor>.<patch>)` in [`CMakeLists.txt`](../CMakeLists.txt).
- **Historical `v1.1.0` note:** Git tag `v1.1.0` (commit `5b8bf82d3aa5e78c0cc3df30b50271aa2c288bf6`) predates updating `CMakeLists.txt` from `1.0.0` to `1.1.0`. Consumers building from that historical archive should use `find_package(keisan 1.0 REQUIRED CONFIG)` (or omit the version); future releases tagged after this change export the matching version automatically.
- **Registry submissions:** Before submitting to upstream package registries, pin verified archive digests for the immutable release tag tarball:
  - **vcpkg:** replace `SHA512 0` in `vcpkg/portfile.cmake` with the SHA-512 printed by vcpkg on first fetch (or `sha512sum`).
  - **Conan:** add the release tarball `sha256` to `source()` (or `conandata.yml`) in `conan/conanfile.py`.
  - **Spack:** `spack/package.py` pins the verified immutable commit SHA for `v1.1.0`; switch to the release tarball `sha256` (`spack checksum keisanpp`) if required by upstream Spack policy.
- **Platform support:** Recipes declare Linux-only support to match the release-gated platform matrix in [`docs/Setup.md`](../docs/Setup.md).

## Local Verification

Run the end-to-end installed-package and manifest verification script (builds and installs from the current checkout into a temporary prefix, checks `keisanConfig.cmake` / `keisanConfigVersion.cmake` / `keisanTargets.cmake`, verifies `keisan::keisan` target metadata and include paths via `tests/package_consumer`, and validates the vcpkg/Conan/Spack manifests):

```bash
bash scripts/verify_package.sh
```
