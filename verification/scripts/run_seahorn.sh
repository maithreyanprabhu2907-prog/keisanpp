#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE="${KEISAN_SEAHORN_IMAGE:-docker.io/seahorn/seahorn-llvm14@sha256:c5c595f833045d5d46bd9b7822810def65a16e97099330e4983978fce5df1d44}"
OUT_DIR="${ROOT_DIR}/verification/reports"
mkdir -p "${OUT_DIR}"

CONTAINER_RT="${KEISAN_CONTAINER_RT:-}"
if [[ -z "${CONTAINER_RT}" ]]; then
  if command -v podman >/dev/null 2>&1; then
    CONTAINER_RT="podman"
  elif command -v docker >/dev/null 2>&1; then
    CONTAINER_RT="docker"
  else
    echo "podman/docker not found; SeaHorn checks uncovered" >&2
    exit 2
  fi
fi

run_case() {
  local name="$1"
  local src="$2"
  local mode="$3"
  local extra="$4"
  local cxx_extra="${5:-}"

  echo "[seahorn] Running ${name} (${mode})..."
  local t0 t1 elapsed rc=0
  t0="$(date +%s.%N)"
  "${CONTAINER_RT}" run --rm \
    -v "${ROOT_DIR}:/work:ro" \
    -w /tmp \
    "${IMAGE}" \
    bash -lc "clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -fno-exceptions ${cxx_extra} -I/work/include /work/${src} -o /tmp/harness.bc && ${mode} ${extra} /tmp/harness.bc && echo '---VACUITY---' && clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -DKEISAN_VACUITY_CHECK -fno-exceptions ${cxx_extra} -I/work/include /work/${src} -o /tmp/harness_vac.bc && ${mode} ${extra} /tmp/harness_vac.bc" \
    > "${OUT_DIR}/seahorn_${name}.log" 2>&1 || rc=$?
  t1="$(date +%s.%N)"
  elapsed="$(awk "BEGIN {printf \"%.3f\", ${t1} - ${t0}}")"

  if [[ "${rc}" -eq 0 ]] && \
     awk '/^---VACUITY---$/{exit} {print}' "${OUT_DIR}/seahorn_${name}.log" | grep -qE "^unsat$" && \
     awk 'found{print} /^---VACUITY---$/{found=1}' "${OUT_DIR}/seahorn_${name}.log" | grep -qE "^sat$"; then
    echo "  PASS (${name}): unsat + non-vacuous (sat) in ${elapsed}s"
  else
    echo "  FAIL (${name}): rc=${rc} in ${elapsed}s (see ${OUT_DIR}/seahorn_${name}.log)"
    cat "${OUT_DIR}/seahorn_${name}.log"
    return 1
  fi
}

# Unbounded CHC proofs (sea pf, Glossary "Proved" tier):
#   kmem, views, kcore, kcore_overlap
# Bounded-safety BMC checks (sea bpf --bmc=opsem --bound=..., NOT unbounded CHC "Proved"):
#   views_bv, views_nd, views_nd_offset, views_nd_ops, nd_broadcast, views_noalias_2d/3d/nd/disjoint/signed/reversed, self_adjoint_view, diagonal_view, triangular_view, sparse, noalias, ktensor_bounds, ktensor_lu, sparse_spmv, gemm_checks_{args,layout,offset}, matrix_free_checks_{coloring,bounds,loop_scratch}
run_case "kmem" "verification/seahorn/seahorn_kmem.cpp" "sea pf" ""
run_case "views" "verification/seahorn/seahorn_views.cpp" "sea pf" ""
run_case "views_bv" "verification/seahorn/seahorn_views_bv.cpp" "sea bpf" ""
run_case "views_nd" "verification/seahorn/seahorn_views_nd.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
run_case "views_nd_offset" "verification/seahorn/seahorn_views_nd_offset.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
run_case "views_nd_ops" "verification/seahorn/seahorn_views_nd_ops.cpp" "sea bpf" "--inline --with-arith-overflow=true --bmc=opsem --bound=6"
run_case "nd_broadcast" "verification/seahorn/seahorn_nd_broadcast.cpp" "sea bpf" "--inline --with-arith-overflow=true --bmc=opsem --bound=6"
run_case "views_noalias_2d" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=0"
run_case "views_noalias_3d" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=1"
run_case "views_noalias_nd" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=2"
run_case "views_noalias_disjoint" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=3"
run_case "views_noalias_signed" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=4"
run_case "views_noalias_reversed" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=5"
run_case "self_adjoint_view" "verification/seahorn/seahorn_self_adjoint_view.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
run_case "diagonal_view" "verification/seahorn/seahorn_diagonal_view.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
run_case "triangular_view" "verification/seahorn/seahorn_triangular_view.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
run_case "sparse" "verification/seahorn/seahorn_sparse.cpp" "sea bpf" "--bmc=opsem --bound=8"
run_case "kcore" "verification/seahorn/seahorn_kcore.cpp" "sea pf" ""
run_case "kcore_overlap" "verification/seahorn/seahorn_kcore_overlap.cpp" "sea pf" ""
run_case "noalias" "verification/seahorn/seahorn_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
run_case "ktensor_bounds" "verification/seahorn/seahorn_ktensor_bounds.cpp" "sea bpf" "--bmc=opsem --bound=9"
run_case "ktensor_lu" "verification/seahorn/seahorn_ktensor_lu.cpp" "sea bpf" "--bmc=opsem --bound=9"
run_case "sparse_spmv" "verification/seahorn/seahorn_sparse_spmv.cpp" "sea bpf" "--bound=9" "-fno-builtin"
run_case "gemm_checks_args" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=0"
run_case "gemm_checks_layout" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=1"
run_case "gemm_checks_offset" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=2"
run_case "matrix_free_checks_coloring" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=0"
run_case "matrix_free_checks_bounds" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=1"
run_case "matrix_free_checks_loop_scratch" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=2"

echo "[seahorn] All 29 SeaHorn verification suites passed (unsat + non-vacuous sat)."
