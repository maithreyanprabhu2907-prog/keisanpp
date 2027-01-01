#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPORT_DIR="${ROOT_DIR}/verification/reports"
REPORT_JSON="${REPORT_DIR}/assurance-report.json"
mkdir -p "${REPORT_DIR}"

export PATH="${HOME}/.local/bin:${HOME}/.elan/bin:${PATH}"

status_seahorn="Uncovered"
status_lean="Uncovered"
status_ctest="Uncovered"
status_mpfr="Uncovered"
status_fptaylor="Uncovered"
status_alive2="Uncovered"

# 1. SeaHorn (Podman)
if bash "${ROOT_DIR}/verification/scripts/run_seahorn.sh"; then
  status_seahorn="Proved"
else
  status_seahorn="Uncovered"
fi

# 2. Lean 4 (lake build + deterministic source scan for unfinished/axiomatic proofs)
if command -v lake >/dev/null 2>&1; then
  if (cd "${ROOT_DIR}/verification/lean" && lake build) > "${REPORT_DIR}/lean_build.log" 2>&1; then
    lean_scan_status=0
    grep -RInE '(^|[^[:alnum:]_])(sorry|admit)([^[:alnum:]_]|$)|^[[:space:]]*axiom([[:space:]]|$)' \
      "${ROOT_DIR}/verification/lean/KeisanProofs" --include='*.lean' \
      > "${REPORT_DIR}/lean_proof_scan.log" 2>&1 || lean_scan_status=$?
    if [[ "${lean_scan_status}" -eq 1 ]]; then
      status_lean="Proved"
    else
      status_lean="Uncovered"
    fi
  fi
fi

# 3. CMake + CTest (Macro Matrix + 256-bit MPFR + Fuzz Replay)
BUILD_DIR="${ROOT_DIR}/build-assurance"
JOBS="$(nproc 2>/dev/null || echo 4)"
GTEST_CACHE_ARGS=()
for _gtest_src in \
  "${ROOT_DIR}/build/_deps/googletest-src" \
  "${ROOT_DIR}/.git/keisan-prepush-cache/gcc-release/_deps/googletest-src"; do
  if [[ -f "${_gtest_src}/CMakeLists.txt" ]]; then
    GTEST_CACHE_ARGS=("-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=${_gtest_src}")
    break
  fi
done
if cmake -B "${BUILD_DIR}" -S "${ROOT_DIR}" -G Ninja \
  -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release \
  -DKEISAN_BUILD_TESTS=ON -DKEISAN_BUILD_MACRO_MATRIX_TESTS=ON \
  -DKEISAN_BUILD_MPFR_TESTS=ON -DKEISAN_BUILD_BENCHMARKS=OFF \
  -DKEISAN_BUILD_EXAMPLES=OFF "${GTEST_CACHE_ARGS[@]}" > "${REPORT_DIR}/cmake_configure.log" 2>&1 && \
  cmake --build "${BUILD_DIR}" -j "${JOBS}" > "${REPORT_DIR}/cmake_build.log" 2>&1 && \
  ctest --test-dir "${BUILD_DIR}" -j "${JOBS}" --output-on-failure > "${REPORT_DIR}/ctest.log" 2>&1; then
  status_ctest="Tested"
  if grep -q "keisan_mpfr_oracle_gtest .*Passed" "${REPORT_DIR}/ctest.log"; then
    status_mpfr="Round-Off Bounded"
  fi
fi
rm -rf "${BUILD_DIR}"

# 4. FPTaylor (local CLI or Podman keisanpp/fptaylor:latest; fail-closed if absent)
if command -v fptaylor >/dev/null 2>&1; then
  if fptaylor "${ROOT_DIR}/verification/fptaylor/op_fma.txt" \
    "${ROOT_DIR}/verification/fptaylor/neumaier_step.txt" \
    "${ROOT_DIR}/verification/fptaylor/fast_reduce_4.txt" > "${REPORT_DIR}/fptaylor.log" 2>&1; then
    status_fptaylor="Round-Off Bounded"
  fi
elif command -v podman >/dev/null 2>&1 && podman image exists keisanpp/fptaylor:latest; then
  if podman run --rm -v "${ROOT_DIR}:/work:ro" keisanpp/fptaylor:latest \
    bash -lc 'eval $(opam env) && fptaylor /work/verification/fptaylor/op_fma.txt /work/verification/fptaylor/neumaier_step.txt /work/verification/fptaylor/fast_reduce_4.txt' \
    > "${REPORT_DIR}/fptaylor.log" 2>&1; then
    status_fptaylor="Round-Off Bounded"
  fi
fi

# 5. Alive2 (live LLVM-IR equivalence on all 12 harnesses; fail-closed if absent)
if command -v alive-tv >/dev/null 2>&1 && command -v clang++ >/dev/null 2>&1; then
  ALIVE_HARNESSES=(
    "ksimd_equiv"
    "soa_chunk_equiv"
    "nd_offset_equiv"
    "nd_strided_offset_equiv"
    "nd_broadcast_equiv"
    "noalias_assign_equiv"
    "views_noalias_equiv"
    "self_adjoint_view_equiv"
    "diagonal_view_equiv"
    "triangular_view_equiv"
    "gemm_panel_offset_equiv"
    "gemm_micro_kernel_equiv"
    "gemm_complex_micro_kernel_equiv"
    "gemm_parallel_tile_equiv"
    "matrix_free_batch_equiv"
    "batched_soa_elim_equiv"
    "workstream_ring_equiv"
    "dg_sumfact_equiv"
    "contract_nd_pack_equiv"
    "first_true_lane_equiv"
  )
  ALIVE_EXPECTED="${#ALIVE_HARNESSES[@]}"
  : > "${REPORT_DIR}/alive2.log"
  alive_ok=1
  for h in "${ALIVE_HARNESSES[@]}"; do
    ll_path="${REPORT_DIR}/${h}.ll"
    if ! clang++ -std=c++20 -O2 -emit-llvm -S -fno-fast-math -ffp-contract=off -fno-strict-aliasing \
        -mavx2 -mfma -DKEISAN_NO_STD_SIMD -I"${ROOT_DIR}/include" \
        "${ROOT_DIR}/verification/alive2/${h}.cpp" -o "${ll_path}" >> "${REPORT_DIR}/alive2.log" 2>&1 || \
       ! alive-tv --smt-to=30000 "${ll_path}" >> "${REPORT_DIR}/alive2.log" 2>&1; then
      alive_ok=0
      rm -f "${ll_path}"
      break
    fi
    rm -f "${ll_path}"
  done
  if [[ "${alive_ok}" -eq 1 ]] && \
     [[ "$(grep -c "0 incorrect transformations" "${REPORT_DIR}/alive2.log")" -eq "${ALIVE_EXPECTED}" ]] && \
     [[ "$(grep -c "0 failed-to-prove transformations" "${REPORT_DIR}/alive2.log")" -eq "${ALIVE_EXPECTED}" ]] && \
     [[ "$(grep -c "0 Alive2 errors" "${REPORT_DIR}/alive2.log")" -eq "${ALIVE_EXPECTED}" ]]; then
    status_alive2="Equivalence-Checked"
  fi
fi

clang_ver="$(clang++ --version 2>/dev/null | head -n 1 || echo unknown)"
lean_ver="$(lean --version 2>/dev/null | head -n 1 || echo unknown)"
alive_ver="$(alive-tv --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g; s/ $//' || echo unknown)"
seahorn_img="${KEISAN_SEAHORN_IMAGE:-docker.io/seahorn/seahorn-llvm14@sha256:c5c595f833045d5d46bd9b7822810def65a16e97099330e4983978fce5df1d44}"

cat > "${REPORT_JSON}" <<EOF
{
  "generated_at": "$(date -Iseconds)",
  "fail_closed": true,
  "toolchain": {
    "clang": "${clang_ver}",
    "lean": "${lean_ver}",
    "alive2": "${alive_ver}",
    "seahorn_image": "${seahorn_img}"
  },
  "gates": {
    "seahorn_llvm_ir": "${status_seahorn}",
    "lean4_deductive": "${status_lean}",
    "mpfr_256bit_oracle": "${status_mpfr}",
    "ctest_macro_matrix_and_fuzz": "${status_ctest}",
    "fptaylor_cli": "${status_fptaylor}",
    "alive2_cli": "${status_alive2}"
  }
}
EOF

echo "[run_all] Wrote ${REPORT_JSON}"
cat "${REPORT_JSON}"

# Fail closed if any of the 6 assurance gates did not pass
if [[ "${status_seahorn}" != "Proved" || "${status_lean}" != "Proved" || "${status_ctest}" != "Tested" || "${status_mpfr}" != "Round-Off Bounded" || "${status_fptaylor}" != "Round-Off Bounded" || "${status_alive2}" != "Equivalence-Checked" ]]; then
  echo "[run_all] FAIL-CLOSED: One or more required assurance gates are Uncovered." >&2
  exit 1
fi
