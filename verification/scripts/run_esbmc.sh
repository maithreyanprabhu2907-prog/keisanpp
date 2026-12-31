#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${ROOT_DIR}/verification/reports"
SHIM_SRC="${ROOT_DIR}/verification/esbmc/esbmc_shim.cpp"
mkdir -p "${OUT_DIR}"

if [[ ! -f "${SHIM_SRC}" ]]; then
  echo "ESBMC shim not found at ${SHIM_SRC}" >&2
  exit 2
fi

ESBMC_BIN="${KEISAN_ESBMC_BIN:-}"
if [[ -z "${ESBMC_BIN}" ]]; then
  if command -v esbmc >/dev/null 2>&1; then
    ESBMC_BIN="$(command -v esbmc)"
  else
    echo "esbmc not found in PATH and KEISAN_ESBMC_BIN is unset; ESBMC checks uncovered" >&2
    exit 2
  fi
fi

if [[ ! -x "${ESBMC_BIN}" ]]; then
  echo "ESBMC binary '${ESBMC_BIN}' does not exist or is not executable." >&2
  exit 2
fi

ESBMC_TIMEOUT="${KEISAN_ESBMC_TIMEOUT:-90}"
if ! [[ "${ESBMC_TIMEOUT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid KEISAN_ESBMC_TIMEOUT='${ESBMC_TIMEOUT}'; expected a positive integer (seconds)." >&2
  exit 2
fi

# Default concurrency capped safely at 4 to match SeaHorn host budget.
if [[ -n "${KEISAN_ESBMC_JOBS:-}" ]]; then
  ESBMC_JOBS="${KEISAN_ESBMC_JOBS}"
else
  _detected_cpus="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
  if ! [[ "${_detected_cpus}" =~ ^[1-9][0-9]*$ ]]; then
    _detected_cpus=1
  fi
  ESBMC_JOBS="${_detected_cpus}"
  if (( ESBMC_JOBS > 4 )); then
    ESBMC_JOBS=4
  fi
fi

if ! [[ "${ESBMC_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid KEISAN_ESBMC_JOBS='${ESBMC_JOBS}'; expected a positive integer." >&2
  exit 2
fi

CASE_FILTER="${KEISAN_ESBMC_CASE_FILTER:-}"

RUN_PREFIX="keisan-esbmc-$$"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${RUN_PREFIX}.XXXXXX")"
CLEANING_UP=0
declare -A PID_TO_IDX=()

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
CASE_UNWINDS=()
CASE_CXX_EXTRAS=()

add_case() {
  local name="$1"
  local src="$2"
  local unwind="$3"
  local cxx_extra="${4:-}"

  if [[ -n "${CASE_FILTER}" ]] && ! [[ "${name}" =~ ${CASE_FILTER} ]]; then
    return 0
  fi

  CASE_NAMES+=("${name}")
  CASE_SRCS+=("${src}")
  CASE_UNWINDS+=("${unwind}")
  CASE_CXX_EXTRAS+=("${cxx_extra}")
}

run_case() {
  local idx="$1"
  local name="$2"
  local src="$3"
  local unwind="$4"
  local cxx_extra="$5"

  local out_file="${TMP_DIR}/${idx}.out"
  local status_file="${TMP_DIR}/${idx}.status"
  local safe_log="${TMP_DIR}/${idx}.safe.log"
  local vac_log="${TMP_DIR}/${idx}.vac.log"
  local log_file="${OUT_DIR}/esbmc_${name}.log"
  local t0 t1 t2 safe_elapsed vac_elapsed total_elapsed
  local safe_rc=0 vac_rc=0
  local safe_ok=0 vac_ok=0
  local -a extra_flags=()

  if [[ -n "${cxx_extra}" ]]; then
    # Split space-delimited preprocessor defines (e.g. -DKEISAN_*=N) without eval.
    read -r -a extra_flags <<< "${cxx_extra}"
  fi

  local -a base_flags=(
    --bitwuzla
    --std c++20
    --no-unwinding-assertions
    --unwind "${unwind}"
    --quiet
    -DKEISAN_NO_EXCEPTIONS
    -I"${ROOT_DIR}/include"
  )

  t0="$(date +%s.%N)"
  timeout "${ESBMC_TIMEOUT}" "${ESBMC_BIN}" \
    "${base_flags[@]}" \
    "${extra_flags[@]}" \
    "${SHIM_SRC}" \
    "${ROOT_DIR}/${src}" \
    > "${safe_log}" 2>&1 || safe_rc=$?
  t1="$(date +%s.%N)"

  timeout "${ESBMC_TIMEOUT}" "${ESBMC_BIN}" \
    "${base_flags[@]}" \
    -DKEISAN_VACUITY_CHECK \
    "${extra_flags[@]}" \
    "${SHIM_SRC}" \
    "${ROOT_DIR}/${src}" \
    > "${vac_log}" 2>&1 || vac_rc=$?
  t2="$(date +%s.%N)"

  safe_elapsed="$(awk "BEGIN {printf \"%.3f\", ${t1} - ${t0}}")"
  vac_elapsed="$(awk "BEGIN {printf \"%.3f\", ${t2} - ${t1}}")"
  total_elapsed="$(awk "BEGIN {printf \"%.3f\", ${t2} - ${t0}}")"

  {
    cat "${safe_log}"
    printf '\n---VACUITY---\n'
    cat "${vac_log}"
  } > "${log_file}"

  if [[ "${safe_rc}" -eq 0 ]] && grep -q 'VERIFICATION SUCCESSFUL' "${safe_log}"; then
    safe_ok=1
  fi
  # Guard against timeout exit codes (124/137) masquerading as non-vacuity failure.
  if [[ "${vac_rc}" -ne 0 && "${vac_rc}" -ne 124 && "${vac_rc}" -ne 137 ]] && \
     grep -q 'VERIFICATION FAILED' "${vac_log}"; then
    vac_ok=1
  fi

  if (( safe_ok && vac_ok )); then
    printf '  PASS (%s): safe=%ss vac=%ss total=%ss (unwind=%s)\n' \
      "${name}" "${safe_elapsed}" "${vac_elapsed}" "${total_elapsed}" "${unwind}" > "${out_file}"
    printf 'PASS\t%s\t%s\t%s\t%s\t%s\n' \
      "${name}" "${safe_elapsed}" "${vac_elapsed}" "${total_elapsed}" "${unwind}" > "${status_file}"
    return 0
  else
    {
      printf '  FAIL (%s): safe_rc=%s(ok=%s,%ss) vac_rc=%s(ok=%s,%ss) total=%ss (see %s)\n' \
        "${name}" "${safe_rc}" "${safe_ok}" "${safe_elapsed}" \
        "${vac_rc}" "${vac_ok}" "${vac_elapsed}" "${total_elapsed}" "${log_file}"
      cat "${log_file}"
    } > "${out_file}"
    printf 'FAIL\t%s\t%s\t%s\t%s\t%s\n' \
      "${name}" "${safe_elapsed}" "${vac_elapsed}" "${total_elapsed}" "${unwind}" > "${status_file}"
    return 1
  fi
}

# Keep this case list synchronized with the esbmc-covered filter in verification/scripts/run_seahorn.sh.
#
# §3.3 pure leaf checks (28 cases, --unwind 6 matching SeaHorn --bound=6):
#   gemm_checks (8)
add_case "gemm_checks_args" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=0"
add_case "gemm_checks_layout" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=1"
add_case "gemm_checks_offset" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=2"
add_case "gemm_checks_align" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=3"
add_case "gemm_checks_tail_small" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=4"
add_case "gemm_checks_planar" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=5"
add_case "gemm_checks_parallel_scratch" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=6"
add_case "gemm_checks_parallel_tiles" "verification/seahorn/seahorn_gemm_checks.cpp" 6 "-DKEISAN_GEMM_CHECKS_CASE=7"
#   matrix_free_checks (5)
add_case "matrix_free_checks_coloring" "verification/seahorn/seahorn_matrix_free_checks.cpp" 6 "-DKEISAN_MF_CHECKS_CASE=0"
add_case "matrix_free_checks_bounds" "verification/seahorn/seahorn_matrix_free_checks.cpp" 6 "-DKEISAN_MF_CHECKS_CASE=1"
add_case "matrix_free_checks_loop_scratch" "verification/seahorn/seahorn_matrix_free_checks.cpp" 6 "-DKEISAN_MF_CHECKS_CASE=2"
add_case "matrix_free_checks_color_partition" "verification/seahorn/seahorn_matrix_free_checks.cpp" 6 "-DKEISAN_MF_CHECKS_CASE=3"
add_case "matrix_free_checks_incidence" "verification/seahorn/seahorn_matrix_free_checks.cpp" 6 "-DKEISAN_MF_CHECKS_CASE=4"
#   batched_soa_runtime (4)
add_case "batched_soa_runtime_lu_layout" "verification/seahorn/seahorn_batched_soa_runtime.cpp" 6 "-DKEISAN_BSOA_CHECKS_CASE=0"
add_case "batched_soa_runtime_scratch_layout" "verification/seahorn/seahorn_batched_soa_runtime.cpp" 6 "-DKEISAN_BSOA_CHECKS_CASE=1"
add_case "batched_soa_runtime_bounds" "verification/seahorn/seahorn_batched_soa_runtime.cpp" 6 "-DKEISAN_BSOA_CHECKS_CASE=2"
add_case "batched_soa_runtime_singularity" "verification/seahorn/seahorn_batched_soa_runtime.cpp" 6 "-DKEISAN_BSOA_CHECKS_CASE=3"
#   workstream_checks (4)
add_case "workstream_checks_scratch" "verification/seahorn/seahorn_workstream_checks.cpp" 6 "-DKEISAN_WS_CHECKS_CASE=0"
add_case "workstream_checks_window" "verification/seahorn/seahorn_workstream_checks.cpp" 6 "-DKEISAN_WS_CHECKS_CASE=1"
add_case "workstream_checks_ring_slot" "verification/seahorn/seahorn_workstream_checks.cpp" 6 "-DKEISAN_WS_CHECKS_CASE=2"
add_case "workstream_checks_batch_range" "verification/seahorn/seahorn_workstream_checks.cpp" 6 "-DKEISAN_WS_CHECKS_CASE=3"
#   dg_sumfact_checks (4)
add_case "dg_sumfact_checks_geom" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" 6 "-DKEISAN_DG_SUMFACT_CASE=0"
add_case "dg_sumfact_checks_even_odd" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" 6 "-DKEISAN_DG_SUMFACT_CASE=1"
add_case "dg_sumfact_checks_contract_face" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" 6 "-DKEISAN_DG_SUMFACT_CASE=2"
add_case "dg_sumfact_checks_centrosym" "verification/seahorn/seahorn_dg_sumfact_checks.cpp" 6 "-DKEISAN_DG_SUMFACT_CASE=3"
#   contract_nd_checks (3)
add_case "contract_nd_checks_coalesce" "verification/seahorn/seahorn_contract_nd_checks.cpp" 6 "-DKEISAN_CND_CHECKS_CASE=0"
add_case "contract_nd_checks_matrix_layout" "verification/seahorn/seahorn_contract_nd_checks.cpp" 6 "-DKEISAN_CND_CHECKS_CASE=1"
add_case "contract_nd_checks_overflow" "verification/seahorn/seahorn_contract_nd_checks.cpp" 6 "-DKEISAN_CND_CHECKS_CASE=2"

# Decoupled view/noalias leaf checks (12 cases, --unwind 10):
add_case "views_nd" "verification/seahorn/seahorn_views_nd.cpp" 10
add_case "views_nd_ops" "verification/seahorn/seahorn_views_nd_ops.cpp" 10
add_case "views_nd_offset" "verification/seahorn/seahorn_views_nd_offset.cpp" 10
add_case "nd_broadcast" "verification/seahorn/seahorn_nd_broadcast.cpp" 10
add_case "views_noalias_2d" "verification/seahorn/seahorn_views_noalias.cpp" 10 "-DKEISAN_VIEWS_NOALIAS_CASE=0"
add_case "views_noalias_3d" "verification/seahorn/seahorn_views_noalias.cpp" 10 "-DKEISAN_VIEWS_NOALIAS_CASE=1"
add_case "views_noalias_nd" "verification/seahorn/seahorn_views_noalias.cpp" 10 "-DKEISAN_VIEWS_NOALIAS_CASE=2"
add_case "views_noalias_disjoint" "verification/seahorn/seahorn_views_noalias.cpp" 10 "-DKEISAN_VIEWS_NOALIAS_CASE=3"
add_case "views_noalias_signed" "verification/seahorn/seahorn_views_noalias.cpp" 10 "-DKEISAN_VIEWS_NOALIAS_CASE=4"
add_case "self_adjoint_view" "verification/seahorn/seahorn_self_adjoint_view.cpp" 10
add_case "diagonal_view" "verification/seahorn/seahorn_diagonal_view.cpp" 10 "-DKEISAN_ESBMC_ND_BOOL_INT"
add_case "triangular_view" "verification/seahorn/seahorn_triangular_view.cpp" 10 "-DKEISAN_ESBMC_ND_BOOL_INT"

# Kept in run_seahorn.sh non-esbmc (11 cases total: 4 sea pf + 7 sea bpf):
#   Unbounded CHC proofs (sea pf): views, kcore, kcore_overlap, kmem
#   Intentionally kept in SeaHorn for solver speed (Bitwuzla timed out at 90s / ran 79.4s):
#     views_bv, views_noalias_reversed
#   kcore.hpp-dependent harnesses (ESBMC /esbmc-vfs/cpp lacks aligned nothrow operator new
#   via mem/allocator.hpp and std::bool_constant via core/assign.hpp):
#     noalias, sparse, sparse_spmv, ktensor_bounds, ktensor_lu

TOTAL_CASES="${#CASE_NAMES[@]}"
if (( TOTAL_CASES == 0 )); then
  echo "[esbmc] No cases matched KEISAN_ESBMC_CASE_FILTER='${CASE_FILTER}'." >&2
  exit 2
fi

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

echo "[esbmc] Running ${TOTAL_CASES} ESBMC+Bitwuzla verification cases (jobs=${ESBMC_JOBS}, timeout=${ESBMC_TIMEOUT}s, bin=${ESBMC_BIN})..."
SUITE_T0="$(date +%s.%N)"

for (( i = 0; i < TOTAL_CASES; i++ )); do
  while (( ${#PID_TO_IDX[@]} >= ESBMC_JOBS )); do
    reap_one
  done

  echo "[esbmc] Starting ${CASE_NAMES[i]} (unwind=${CASE_UNWINDS[i]})..."
  run_case "${i}" "${CASE_NAMES[i]}" "${CASE_SRCS[i]}" "${CASE_UNWINDS[i]}" "${CASE_CXX_EXTRAS[i]}" &
  PID_TO_IDX["$!"]="${i}"
done

while (( ${#PID_TO_IDX[@]} > 0 )); do
  reap_one
done

SUITE_T1="$(date +%s.%N)"
SUITE_ELAPSED="$(awk "BEGIN {printf \"%.3f\", ${SUITE_T1} - ${SUITE_T0}}")"
PASS_COUNT=$(( TOTAL_CASES - ${#FAILED_NAMES[@]} ))

echo ""
echo "[esbmc] Summary (${PASS_COUNT}/${TOTAL_CASES} passed, total wall time ${SUITE_ELAPSED}s):"
printf '  %-38s %-6s %9s %9s %9s %6s\n' "CASE" "RESULT" "SAFE(s)" "VAC(s)" "TOTAL(s)" "UNWIND"
for (( i = 0; i < TOTAL_CASES; i++ )); do
  status_file="${TMP_DIR}/${i}.status"
  if [[ -f "${status_file}" ]]; then
    IFS=$'\t' read -r st nm se ve te uw < "${status_file}"
    printf '  %-38s %-6s %9s %9s %9s %6s\n' "${nm}" "${st}" "${se}" "${ve}" "${te}" "${uw}"
  else
    printf '  %-38s %-6s %9s %9s %9s %6s\n' "${CASE_NAMES[i]}" "FAIL" "-" "-" "-" "${CASE_UNWINDS[i]}"
  fi
done

if (( ${#FAILED_NAMES[@]} > 0 )); then
  echo "[esbmc] ${#FAILED_NAMES[@]}/${TOTAL_CASES} ESBMC verification cases failed: ${FAILED_NAMES[*]}"
  exit 1
fi

echo "[esbmc] All ${TOTAL_CASES} ESBMC+Bitwuzla verification cases passed (safety + non-vacuity) in ${SUITE_ELAPSED}s."
