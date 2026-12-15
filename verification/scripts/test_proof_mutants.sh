#!/usr/bin/env bash
set -euo pipefail

# Negative / mutation sanity checks for formal verification gates.
# Proves that SeaHorn, Alive2, and Lean 4 actually reject injected defects
# rather than passing vacuously. Runs in /tmp without modifying tracked files.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="${HOME}/.local/bin:${HOME}/.elan/bin:${PATH}"

SEAHORN_IMG="${KEISAN_SEAHORN_IMAGE:-docker.io/seahorn/seahorn-llvm14@sha256:c5c595f833045d5d46bd9b7822810def65a16e97099330e4983978fce5df1d44}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[mutants] 1. SeaHorn kmem off-by-one mutant (must return sat)..."
sed 's/sassert(plan.next_offset <= capacity);/sassert(plan.next_offset < capacity);/' \
  "${ROOT_DIR}/verification/seahorn/seahorn_kmem.cpp" > "${TMP_DIR}/mutant_kmem.cpp"
if ! podman run --rm -i -v "${ROOT_DIR}:/work:ro" -w /tmp "${SEAHORN_IMG}" \
  bash -lc "clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -fno-exceptions -I/work/include -x c++ - -o /tmp/m_kmem.bc && sea pf /tmp/m_kmem.bc" \
  < "${TMP_DIR}/mutant_kmem.cpp" | grep -qE "^sat$"; then
  echo "[mutants] FAIL: SeaHorn failed to catch kmem capacity off-by-one mutant!" >&2
  exit 1
fi
echo "  PASS: SeaHorn caught kmem off-by-one mutant (sat)."

echo "[mutants] 2. SeaHorn sparse bounds mutant (must return sat)..."
sed 's/sassert(static_cast<std::size_t>(col_idx\[k\]) < cols);/sassert(static_cast<std::size_t>(col_idx[k]) + 1 < cols);/' \
  "${ROOT_DIR}/verification/seahorn/seahorn_sparse.cpp" > "${TMP_DIR}/mutant_sparse.cpp"
if cmp -s "${ROOT_DIR}/verification/seahorn/seahorn_sparse.cpp" "${TMP_DIR}/mutant_sparse.cpp"; then
  echo "[mutants] FAIL: sed did not mutate seahorn_sparse.cpp!" >&2
  exit 1
fi
if ! podman run --rm -i -v "${ROOT_DIR}:/work:ro" -w /tmp "${SEAHORN_IMG}" \
  bash -lc "clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -fno-exceptions -I/work/include -x c++ - -o /tmp/m_sparse.bc && sea bpf --bmc=opsem --bound=8 /tmp/m_sparse.bc" \
  < "${TMP_DIR}/mutant_sparse.cpp" | grep -qE "^sat$"; then
  echo "[mutants] FAIL: SeaHorn failed to catch sparse col_idx mutant!" >&2
  exit 1
fi
echo "  PASS: SeaHorn caught sparse col_idx mutant (sat)."

echo "[mutants] 3. Alive2 swapped-lane mutant (must report incorrect transformation)..."
sed 's/return out\[0\];/return out[1];/' \
  "${ROOT_DIR}/verification/alive2/ksimd_equiv.cpp" > "${TMP_DIR}/mutant_ksimd.cpp"
clang++ -std=c++20 -O2 -emit-llvm -S -fno-fast-math -ffp-contract=off -fno-strict-aliasing \
  -mavx2 -mfma -DKEISAN_NO_STD_SIMD -I"${ROOT_DIR}/include" \
  "${TMP_DIR}/mutant_ksimd.cpp" -o "${TMP_DIR}/mutant_ksimd.ll"
set +e
alive-tv --smt-to=30000 "${TMP_DIR}/mutant_ksimd.ll" > "${TMP_DIR}/mutant_alive2.log" 2>&1
set -e
if ! grep -q "1 incorrect transformations" "${TMP_DIR}/mutant_alive2.log"; then
  echo "[mutants] FAIL: Alive2 failed to catch swapped-lane mutant!" >&2
  cat "${TMP_DIR}/mutant_alive2.log" >&2
  exit 1
fi
echo "  PASS: Alive2 caught swapped-lane mutant (1 incorrect transformations)."

echo "[mutants] 4. Lean 4 broken-invariant mutant (must reject proof)..."
if (cd "${ROOT_DIR}/verification/lean" && lake env lean --stdin <<'EOF'
theorem broken_csr_bound (r rows : Nat) (h : r <= rows) : r < rows := by omega
EOF
) > "${TMP_DIR}/mutant_lean.log" 2>&1; then
  echo "[mutants] FAIL: Lean 4 unexpectedly accepted broken theorem!" >&2
  exit 1
fi
echo "  PASS: Lean 4 rejected broken-invariant mutant."

echo "[mutants] All 4 proof-level mutation sanity checks passed."
