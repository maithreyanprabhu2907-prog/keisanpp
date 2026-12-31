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

# Default concurrency capped safely at 4 (23 GiB RAM host) to avoid OOM/instability.
if [[ -n "${KEISAN_SEAHORN_JOBS:-}" ]]; then
  SEAHORN_JOBS="${KEISAN_SEAHORN_JOBS}"
else
  _detected_cpus="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
  if ! [[ "${_detected_cpus}" =~ ^[1-9][0-9]*$ ]]; then
    _detected_cpus=1
  fi
  SEAHORN_JOBS="${_detected_cpus}"
  if (( SEAHORN_JOBS > 4 )); then
    SEAHORN_JOBS=4
  fi
fi

if ! [[ "${SEAHORN_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid KEISAN_SEAHORN_JOBS='${SEAHORN_JOBS}'; expected a positive integer." >&2
  exit 2
fi

SEAHORN_MODE="${KEISAN_SEAHORN_MODE:-all}"
case "${SEAHORN_MODE}" in
  all|pf|non-esbmc) ;;
  *)
    echo "Invalid KEISAN_SEAHORN_MODE='${SEAHORN_MODE}'; expected 'all', 'pf', or 'non-esbmc'." >&2
    exit 2
    ;;
esac

SEAHORN_TIMEOUT="${KEISAN_SEAHORN_TIMEOUT:-300}"
if ! [[ "${SEAHORN_TIMEOUT}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "Invalid KEISAN_SEAHORN_TIMEOUT='${SEAHORN_TIMEOUT}'; expected a non-negative integer (seconds; 0 disables)." >&2
  exit 2
fi

RUN_PREFIX="keisan-seahorn-$$"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${RUN_PREFIX}.XXXXXX")"
CLEANING_UP=0
declare -A PID_TO_IDX=()

cleanup_containers() {
  local cname_file cname
  for cname_file in "${TMP_DIR}"/*.cname; do
    [[ -f "${cname_file}" ]] || continue
    cname="$(<"${cname_file}")"
    if [[ -n "${cname}" ]]; then
      "${CONTAINER_RT}" rm -f "${cname}" >/dev/null 2>&1 || true
    fi
  done
}

on_exit() {
  if [[ -d "${TMP_DIR}" ]]; then
    rm -rf "${TMP_DIR}"
  fi
}

on_signal() {
  local sig_code="$1"
  if (( CLEANING_UP )); then
    return
  fi
  CLEANING_UP=1
  trap '' INT TERM

  local pid
  for pid in "${!PID_TO_IDX[@]}"; do
    kill -TERM "${pid}" >/dev/null 2>&1 || true
  done
  cleanup_containers
  for pid in "${!PID_TO_IDX[@]}"; do
    wait "${pid}" >/dev/null 2>&1 || true
  done
  on_exit
  exit "${sig_code}"
}

trap on_exit EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

CASE_NAMES=()
CASE_SRCS=()
CASE_MODES=()
CASE_EXTRAS=()
CASE_CXX_EXTRAS=()

# Keep synchronized with verification/scripts/run_esbmc.sh so non-esbmc runs only
# cases not covered by ESBMC+Bitwuzla (zero duplicate work, zero coverage loss).
is_esbmc_covered_case() {
  case "$1" in
    gemm_checks_args|\
    gemm_checks_layout|\
    gemm_checks_offset|\
    gemm_checks_align|\
    gemm_checks_tail_small|\
    gemm_checks_planar|\
    gemm_checks_parallel_scratch|\
    gemm_checks_parallel_tiles|\
    matrix_free_checks_coloring|\
    matrix_free_checks_bounds|\
    matrix_free_checks_loop_scratch|\
    matrix_free_checks_color_partition|\
    matrix_free_checks_incidence|\
    batched_soa_runtime_lu_layout|\
    batched_soa_runtime_scratch_layout|\
    batched_soa_runtime_bounds|\
    batched_soa_runtime_singularity|\
    workstream_checks_scratch|\
    workstream_checks_window|\
    workstream_checks_ring_slot|\
    workstream_checks_batch_range|\
    dg_sumfact_checks_geom|\
    dg_sumfact_checks_even_odd|\
    dg_sumfact_checks_contract_face|\
    dg_sumfact_checks_centrosym|\
    contract_nd_checks_coalesce|\
    contract_nd_checks_matrix_layout|\
    contract_nd_checks_overflow|\
    views_nd|\
    views_nd_ops|\
    views_nd_offset|\
    nd_broadcast|\
    views_noalias_2d|\
    views_noalias_3d|\
    views_noalias_nd|\
    views_noalias_disjoint|\
    views_noalias_signed|\
    self_adjoint_view|\
    diagonal_view|\
    triangular_view)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

add_case() {
  local name="$1"
  local src="$2"
  local mode="$3"
  local extra="$4"
  local cxx_extra="${5:-}"

  if [[ "${SEAHORN_MODE}" == "pf" && "${mode}" != "sea pf" ]]; then
    return 0
  fi
  if [[ "${SEAHORN_MODE}" == "non-esbmc" ]] && is_esbmc_covered_case "${name}"; then
    return 0
  fi

  CASE_NAMES+=("${name}")
  CASE_SRCS+=("${src}")
  CASE_MODES+=("${mode}")
  CASE_EXTRAS+=("${extra}")
  CASE_CXX_EXTRAS+=("${cxx_extra}")
}

run_case() {
  local idx="$1"
  local name="$2"
  local src="$3"
  local mode="$4"
  local extra="$5"
  local cxx_extra="$6"

  local cname="${RUN_PREFIX}-${name}"
  local cname_file="${TMP_DIR}/${idx}.cname"
  local out_file="${TMP_DIR}/${idx}.out"
  local log_file="${OUT_DIR}/seahorn_${name}.log"
  local t0 t1 elapsed rc=0

  local -a timeout_prefix=()
  if (( SEAHORN_TIMEOUT > 0 )); then
    timeout_prefix=(timeout "${SEAHORN_TIMEOUT}")
  fi

  printf '%s\n' "${cname}" > "${cname_file}"
  t0="$(date +%s.%N)"
  "${timeout_prefix[@]}" "${CONTAINER_RT}" run --rm \
    --name "${cname}" \
    -v "${ROOT_DIR}:/work:ro" \
    -w /tmp \
    "${IMAGE}" \
    bash -lc "clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -fno-exceptions ${cxx_extra} -I/work/include /work/${src} -o /tmp/harness.bc && ${mode} ${extra} /tmp/harness.bc && echo '---VACUITY---' && clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -DKEISAN_VACUITY_CHECK -fno-exceptions ${cxx_extra} -I/work/include /work/${src} -o /tmp/harness_vac.bc && ${mode} ${extra} /tmp/harness_vac.bc" \
    > "${log_file}" 2>&1 || rc=$?
  if (( rc == 124 || rc == 137 )); then
    "${CONTAINER_RT}" rm -f "${cname}" >/dev/null 2>&1 || true
  fi
  rm -f "${cname_file}"
  t1="$(date +%s.%N)"
  elapsed="$(awk "BEGIN {printf \"%.3f\", ${t1} - ${t0}}")"

  if [[ "${rc}" -eq 0 ]] && \
     awk '
       !vac && /^---VACUITY---$/ { vac = 1; next }
       !vac && /^unsat$/ { got_unsat = 1 }
       vac && /^sat$/ { got_sat = 1 }
       END { exit !(got_unsat && got_sat) }
     ' "${log_file}"; then
    printf '  PASS (%s): unsat + non-vacuous (sat) in %ss\n' "${name}" "${elapsed}" > "${out_file}"
    return 0
  else
    {
      printf '  FAIL (%s): rc=%s in %ss (see %s)\n' "${name}" "${rc}" "${elapsed}" "${log_file}"
      if [[ -f "${log_file}" ]]; then
        cat "${log_file}"
      fi
    } > "${out_file}"
    return 1
  fi
}

# Unbounded CHC proofs (sea pf, Glossary "Proved" tier):
#   kmem, views, kcore, kcore_overlap
# Bounded-safety BMC checks (sea bpf --bmc=opsem --bound=..., NOT unbounded CHC "Proved"):
#   views_bv, views_nd, views_nd_offset, views_nd_ops, nd_broadcast, views_noalias_2d/3d/nd/disjoint/signed/reversed, self_adjoint_view, diagonal_view, triangular_view, sparse, noalias, ktensor_bounds, ktensor_lu, sparse_spmv, gemm_checks_{args,layout,offset}, matrix_free_checks_{coloring,bounds,loop_scratch}, batched_soa_runtime_{lu_layout,scratch_layout,bounds,singularity}
#
# Scheduled slowest-first (LPT) based on measured per-case timings to minimize tail latency.
add_case "views_nd" "verification/seahorn/seahorn_views_nd.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
add_case "views_nd_ops" "verification/seahorn/seahorn_views_nd_ops.cpp" "sea bpf" "--inline --with-arith-overflow=true --bmc=opsem --bound=6"
add_case "views_nd_offset" "verification/seahorn/seahorn_views_nd_offset.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
add_case "gemm_checks_args" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=0"
add_case "noalias" "verification/seahorn/seahorn_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
add_case "ktensor_bounds" "verification/seahorn/seahorn_ktensor_bounds.cpp" "sea bpf" "--bmc=opsem --bound=9"
add_case "sparse_spmv" "verification/seahorn/seahorn_sparse_spmv.cpp" "sea bpf" "--bound=9" "-fno-builtin"
add_case "views_noalias_3d" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=1"
add_case "sparse" "verification/seahorn/seahorn_sparse.cpp" "sea bpf" "--bmc=opsem --bound=8"
add_case "nd_broadcast" "verification/seahorn/seahorn_nd_broadcast.cpp" "sea bpf" "--inline --with-arith-overflow=true --bmc=opsem --bound=6"
add_case "views_noalias_2d" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=0"
add_case "self_adjoint_view" "verification/seahorn/seahorn_self_adjoint_view.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
add_case "views_noalias_nd" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=2"
add_case "triangular_view" "verification/seahorn/seahorn_triangular_view.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
add_case "gemm_checks_offset" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=2"
add_case "ktensor_lu" "verification/seahorn/seahorn_ktensor_lu.cpp" "sea bpf" "--bmc=opsem --bound=9"
add_case "views" "verification/seahorn/seahorn_views.cpp" "sea pf" ""
add_case "diagonal_view" "verification/seahorn/seahorn_diagonal_view.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6"
add_case "views_bv" "verification/seahorn/seahorn_views_bv.cpp" "sea bpf" ""
add_case "views_noalias_reversed" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=5"
add_case "views_noalias_disjoint" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=3"
add_case "kcore" "verification/seahorn/seahorn_kcore.cpp" "sea pf" ""
add_case "kcore_overlap" "verification/seahorn/seahorn_kcore_overlap.cpp" "sea pf" ""
add_case "views_noalias_signed" "verification/seahorn/seahorn_views_noalias.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_VIEWS_NOALIAS_CASE=4"
add_case "kmem" "verification/seahorn/seahorn_kmem.cpp" "sea pf" ""
add_case "gemm_checks_layout" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=1"
add_case "gemm_checks_align" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=3"
add_case "gemm_checks_tail_small" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=4"
add_case "gemm_checks_planar" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=5"
add_case "gemm_checks_parallel_scratch" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=6"
add_case "gemm_checks_parallel_tiles" "verification/seahorn/seahorn_gemm_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_GEMM_CHECKS_CASE=7"
add_case "matrix_free_checks_loop_scratch" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=2"
add_case "matrix_free_checks_coloring" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=0"
add_case "matrix_free_checks_bounds" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=1"
add_case "matrix_free_checks_color_partition" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=3"
add_case "matrix_free_checks_incidence" "verification/seahorn/seahorn_matrix_free_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_MF_CHECKS_CASE=4"
add_case "batched_soa_runtime_lu_layout" "verification/seahorn/seahorn_batched_soa_runtime.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_BSOA_CHECKS_CASE=0"
add_case "batched_soa_runtime_scratch_layout" "verification/seahorn/seahorn_batched_soa_runtime.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_BSOA_CHECKS_CASE=1"
add_case "batched_soa_runtime_bounds" "verification/seahorn/seahorn_batched_soa_runtime.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_BSOA_CHECKS_CASE=2"
add_case "batched_soa_runtime_singularity" "verification/seahorn/seahorn_batched_soa_runtime.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_BSOA_CHECKS_CASE=3"
add_case "workstream_checks_scratch" "verification/seahorn/seahorn_workstream_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_WS_CHECKS_CASE=0"
add_case "workstream_checks_window" "verification/seahorn/seahorn_workstream_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_WS_CHECKS_CASE=1"
add_case "workstream_checks_ring_slot" "verification/seahorn/seahorn_workstream_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_WS_CHECKS_CASE=2"
add_case "workstream_checks_batch_range" "verification/seahorn/seahorn_workstream_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_WS_CHECKS_CASE=3"
add_case "dg_sumfact_checks_geom" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_DG_SUMFACT_CASE=0"
add_case "dg_sumfact_checks_even_odd" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_DG_SUMFACT_CASE=1"
add_case "dg_sumfact_checks_contract_face" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_DG_SUMFACT_CASE=2"
add_case "dg_sumfact_checks_centrosym" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_DG_SUMFACT_CASE=3"
add_case "contract_nd_checks_coalesce" "verification/seahorn/seahorn_contract_nd_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_CND_CHECKS_CASE=0"
add_case "contract_nd_checks_matrix_layout" "verification/seahorn/seahorn_contract_nd_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_CND_CHECKS_CASE=1"
add_case "contract_nd_checks_overflow" "verification/seahorn/seahorn_contract_nd_checks.cpp" "sea bpf" "--with-arith-overflow=true --bmc=opsem --bound=6" "-DKEISAN_CND_CHECKS_CASE=2"

TOTAL_CASES="${#CASE_NAMES[@]}"
FAILED_NAMES=()

reap_one() {
  local done_pid=""
  local case_rc=0
  local idx name out_file

  wait -n -p done_pid "${!PID_TO_IDX[@]}" || case_rc=$?
  if [[ -z "${done_pid}" ]]; then
    return 0
  fi

  idx="${PID_TO_IDX[${done_pid}]}"
  unset 'PID_TO_IDX[${done_pid}]'
  name="${CASE_NAMES[${idx}]}"
  out_file="${TMP_DIR}/${idx}.out"

  if [[ -f "${out_file}" ]]; then
    cat "${out_file}"
  else
    printf '  FAIL (%s): rc=%s (no buffered output)\n' "${name}" "${case_rc}"
  fi

  if [[ "${case_rc}" -ne 0 ]]; then
    FAILED_NAMES+=("${name}")
  fi
}

echo "[seahorn] Running ${TOTAL_CASES} SeaHorn verification suites (mode=${SEAHORN_MODE}, jobs=${SEAHORN_JOBS}, timeout=${SEAHORN_TIMEOUT}s, runtime=${CONTAINER_RT})..."

for (( i = 0; i < TOTAL_CASES; i++ )); do
  while (( ${#PID_TO_IDX[@]} >= SEAHORN_JOBS )); do
    reap_one
  done

  echo "[seahorn] Starting ${CASE_NAMES[i]} (${CASE_MODES[i]})..."
  run_case "${i}" "${CASE_NAMES[i]}" "${CASE_SRCS[i]}" "${CASE_MODES[i]}" "${CASE_EXTRAS[i]}" "${CASE_CXX_EXTRAS[i]}" &
  PID_TO_IDX["$!"]="${i}"
done

while (( ${#PID_TO_IDX[@]} > 0 )); do
  reap_one
done

if (( ${#FAILED_NAMES[@]} > 0 )); then
  echo "[seahorn] ${#FAILED_NAMES[@]}/${TOTAL_CASES} SeaHorn verification suites failed: ${FAILED_NAMES[*]}"
  exit 1
fi

echo "[seahorn] All ${TOTAL_CASES} SeaHorn verification suites passed (unsat + non-vacuous sat)."
