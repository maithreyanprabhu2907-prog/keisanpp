#!/usr/bin/env bash
set -euo pipefail

# Verify installed CMake package config, exported target metadata, include paths,
# version metadata, and packaging recipe manifests (vcpkg, Conan 2, Spack).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
KEEP_TMP=0
for arg in "$@"; do
    case "${arg}" in
        --keep-tmp) KEEP_TMP=1 ;;
        -h|--help)
            echo "Usage: $0 [--keep-tmp]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/keisan-verify-pkg.XXXXXX")"
cleanup() {
    if [[ "${KEEP_TMP}" -eq 0 ]]; then
        rm -rf "${TMP_DIR}"
    else
        echo "Keeping temp directory: ${TMP_DIR}"
    fi
}
trap cleanup EXIT

EXPECTED_VERSION="$(
    python3 - "${REPO_ROOT}/CMakeLists.txt" <<'PY'
import pathlib, re, sys
text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r"project\s*\(\s*keisan\b[^)]*\bVERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", text, re.DOTALL)
if not m:
    raise SystemExit("ERROR: could not extract project(keisan VERSION ...) from CMakeLists.txt")
print(m.group(1))
PY
)"
echo "keisan CMakeLists.txt version: ${EXPECTED_VERSION}"

echo "Validating packaging manifests..."
python3 - "${REPO_ROOT}" "${EXPECTED_VERSION}" <<'PY'
import ast, json, pathlib, sys

root = pathlib.Path(sys.argv[1])
expected_ver = sys.argv[2]

vcpkg_path = root / "packaging" / "vcpkg" / "vcpkg.json"
vcpkg = json.loads(vcpkg_path.read_text(encoding="utf-8"))
assert vcpkg["name"] == "keisanpp", f"unexpected vcpkg name: {vcpkg.get('name')}"
assert vcpkg["version"] == expected_ver, f"vcpkg version {vcpkg.get('version')} != {expected_ver}"
assert vcpkg["license"] == "AGPL-3.0-or-later", f"unexpected vcpkg license: {vcpkg.get('license')}"
for dep in vcpkg.get("dependencies", []):
    assert isinstance(dep, dict) and dep.get("host") is True, (
        f"unexpected runtime vcpkg dependency: {dep!r}"
    )

conan_path = root / "packaging" / "conan" / "conanfile.py"
conan_tree = ast.parse(conan_path.read_text(encoding="utf-8"), filename=str(conan_path))
conan_version = None
conan_license = None
conan_pkg_type = None
for node in conan_tree.body:
    if isinstance(node, ast.ClassDef) and node.name == "KeisanppConan":
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                key = stmt.targets[0].id
                if isinstance(stmt.value, ast.Constant):
                    if key == "version":
                        conan_version = stmt.value.value
                    elif key == "license":
                        conan_license = stmt.value.value
                    elif key == "package_type":
                        conan_pkg_type = stmt.value.value
assert conan_version == expected_ver, f"conan version {conan_version!r} != {expected_ver!r}"
assert conan_license == "AGPL-3.0-or-later", f"unexpected conan license: {conan_license!r}"
assert conan_pkg_type == "header-library", f"unexpected conan package_type: {conan_pkg_type!r}"

conan_test_path = root / "packaging" / "conan" / "test_package" / "conanfile.py"
ast.parse(conan_test_path.read_text(encoding="utf-8"), filename=str(conan_test_path))

spack_path = root / "packaging" / "spack" / "package.py"
spack_tree = ast.parse(spack_path.read_text(encoding="utf-8"), filename=str(spack_path))
spack_has_version = False
spack_has_license = False
for node in spack_tree.body:
    if isinstance(node, ast.ClassDef) and node.name == "Keisanpp":
        for stmt in node.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
                fn = stmt.value.func.id
                if fn == "version" and stmt.value.args and isinstance(stmt.value.args[0], ast.Constant):
                    if stmt.value.args[0].value == expected_ver:
                        spack_has_version = True
                elif fn == "license" and stmt.value.args and isinstance(stmt.value.args[0], ast.Constant):
                    if stmt.value.args[0].value == "AGPL-3.0-or-later":
                        spack_has_license = True
assert spack_has_version, f"spack package.py missing version({expected_ver!r})"
assert spack_has_license, "spack package.py missing license('AGPL-3.0-or-later')"

print("Packaging manifests validated (vcpkg, conan, spack).")
PY

GEN_ARGS=()
if [[ -n "${CMAKE_GENERATOR:-}" ]]; then
    GEN_ARGS=(-G "${CMAKE_GENERATOR}")
elif command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-G Ninja)
fi

BUILD_INSTALL="${TMP_DIR}/build-install"
INSTALL_DIR="${TMP_DIR}/install"
BUILD_CONSUMER="${TMP_DIR}/build-consumer"

cmake -B "${BUILD_INSTALL}" -S "${REPO_ROOT}" "${GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    -DKEISAN_BUILD_TESTS=OFF \
    -DKEISAN_BUILD_BENCHMARKS=OFF \
    -DKEISAN_BUILD_EXAMPLES=OFF \
    -DKEISAN_BUILD_FUZZERS=OFF \
    -DKEISAN_BUILD_FUZZ_REPLAY=OFF \
    -DKEISAN_NATIVE_ISA=OFF
cmake --build "${BUILD_INSTALL}"
cmake --install "${BUILD_INSTALL}"

INSTALL_DIR_CANON="$(cd "${INSTALL_DIR}" && pwd -P)"

if [[ ! -f "${INSTALL_DIR_CANON}/include/keisan/keisan.hpp" ]]; then
    echo "ERROR: missing installed header ${INSTALL_DIR_CANON}/include/keisan/keisan.hpp" >&2
    exit 1
fi

CONFIG_FILE="$(find "${INSTALL_DIR_CANON}" -path '*/cmake/keisan/keisanConfig.cmake' -print -quit)"
if [[ -z "${CONFIG_FILE}" ]]; then
    echo "ERROR: missing installed keisanConfig.cmake under ${INSTALL_DIR_CANON}" >&2
    exit 1
fi
CONFIG_DIR="$(dirname "${CONFIG_FILE}")"
for f in keisanConfig.cmake keisanConfigVersion.cmake keisanTargets.cmake; do
    if [[ ! -f "${CONFIG_DIR}/${f}" ]]; then
        echo "ERROR: missing ${CONFIG_DIR}/${f}" >&2
        exit 1
    fi
done

if ! grep -Fq "set(PACKAGE_VERSION \"${EXPECTED_VERSION}\")" "${CONFIG_DIR}/keisanConfigVersion.cmake"; then
    echo "ERROR: keisanConfigVersion.cmake does not declare PACKAGE_VERSION \"${EXPECTED_VERSION}\"" >&2
    exit 1
fi

cmake -B "${BUILD_CONSUMER}" -S "${REPO_ROOT}/tests/package_consumer" "${GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="${INSTALL_DIR_CANON}" \
    -DKEISAN_EXPECTED_VERSION="${EXPECTED_VERSION}" \
    -DKEISAN_EXPECTED_INSTALL_PREFIX="${INSTALL_DIR_CANON}"
cmake --build "${BUILD_CONSUMER}"
"${BUILD_CONSUMER}/keisan_package_consumer"

echo "Package verification PASSED for keisan ${EXPECTED_VERSION}."
