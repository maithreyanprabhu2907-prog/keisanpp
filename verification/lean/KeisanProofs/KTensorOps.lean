namespace KeisanProofs

private theorem pairIdx_in_bounds (a b A B : Nat) (ha : a < A) (hb : b < B) :
    a * B + b < A * B := by
  have h1 : a + 1 ≤ A := ha
  have h2 : (a + 1) * B ≤ A * B := Nat.mul_le_mul_right B h1
  rw [Nat.add_mul, Nat.one_mul] at h2
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hb (a * B)) h2

private theorem pairIdx_inj (a₁ b₁ a₂ b₂ B : Nat) (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (heq : a₁ * B + b₁ = a₂ * B + b₂) :
    a₁ = a₂ ∧ b₁ = b₂ := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le b₁) hb₁
  have hdiv : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) heq
  have hmod : (a₁ * B + b₁) % B = (a₂ * B + b₂) % B := congrArg (· % B) heq
  rw [Nat.mul_comm a₁ B, Nat.mul_comm a₂ B] at hdiv hmod
  rw [Nat.mul_add_div hB, Nat.div_eq_of_lt hb₁, Nat.add_zero,
      Nat.mul_add_div hB, Nat.div_eq_of_lt hb₂, Nat.add_zero] at hdiv
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hb₁,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hb₂] at hmod
  exact ⟨hdiv, hmod⟩

/-- `matvec` flattened row-major index is always within `rows * cols` (`include/keisan/ktensor.hpp`). -/
theorem matvec_index_in_bounds (r c rows cols : Nat) (hr : r < rows) (hc : c < cols) :
    r * cols + c < rows * cols :=
  pairIdx_in_bounds r c rows cols hr hc

/-- Flattened 4D index for `contract_axis_batched` (`include/keisan/ktensor.hpp:1942-2330`). -/
def linearIdx4 (nz ny nx b z y x : Nat) : Nat :=
  ((b * nz + z) * ny + y) * nx + x

theorem contract_axis_bijection (batch nz ny nx : Nat) :
    (∀ b z y x, b < batch → z < nz → y < ny → x < nx →
      linearIdx4 nz ny nx b z y x < batch * nz * ny * nx) ∧
    (∀ b₁ z₁ y₁ x₁ b₂ z₂ y₂ x₂,
      z₁ < nz → y₁ < ny → x₁ < nx →
      z₂ < nz → y₂ < ny → x₂ < nx →
      linearIdx4 nz ny nx b₁ z₁ y₁ x₁ = linearIdx4 nz ny nx b₂ z₂ y₂ x₂ →
      b₁ = b₂ ∧ z₁ = z₂ ∧ y₁ = y₂ ∧ x₁ = x₂) := by
  constructor
  · intro b z y x hb hz hy hx
    unfold linearIdx4
    have hbz : b * nz + z < batch * nz := pairIdx_in_bounds b z batch nz hb hz
    have hbzy : (b * nz + z) * ny + y < batch * nz * ny := pairIdx_in_bounds (b * nz + z) y (batch * nz) ny hbz hy
    exact pairIdx_in_bounds ((b * nz + z) * ny + y) x (batch * nz * ny) nx hbzy hx
  · intro b₁ z₁ y₁ x₁ b₂ z₂ y₂ x₂ hz₁ hy₁ hx₁ hz₂ hy₂ hx₂ heq
    unfold linearIdx4 at heq
    obtain ⟨hbzy, hx⟩ := pairIdx_inj _ x₁ _ x₂ nx hx₁ hx₂ heq
    obtain ⟨hbz, hy⟩ := pairIdx_inj _ y₁ _ y₂ ny hy₁ hy₂ hbzy
    obtain ⟨hb, hz⟩ := pairIdx_inj b₁ z₁ b₂ z₂ nz hz₁ hz₂ hbz
    exact ⟨hb, hz, hy, hx⟩

/-- AoS and SoA index maps (`include/keisan/ktensor.hpp:2808-3025`). -/
def aosIdx (_numTuples tupleSize i k : Nat) : Nat :=
  i * tupleSize + k

def soaIdx (numTuples _tupleSize i k : Nat) : Nat :=
  k * numTuples + i

theorem aos_soa_in_bounds (numTuples tupleSize i k : Nat)
    (hi : i < numTuples) (hk : k < tupleSize) :
    aosIdx numTuples tupleSize i k < numTuples * tupleSize ∧
    soaIdx numTuples tupleSize i k < numTuples * tupleSize := by
  refine ⟨pairIdx_in_bounds i k numTuples tupleSize hi hk, ?_⟩
  rw [Nat.mul_comm numTuples tupleSize]
  exact pairIdx_in_bounds k i tupleSize numTuples hk hi

theorem aos_soa_bijection (numTuples tupleSize : Nat) :
    (∀ i₁ k₁ i₂ k₂, k₁ < tupleSize → k₂ < tupleSize →
      aosIdx numTuples tupleSize i₁ k₁ = aosIdx numTuples tupleSize i₂ k₂ →
      i₁ = i₂ ∧ k₁ = k₂) ∧
    (∀ i₁ k₁ i₂ k₂, i₁ < numTuples → i₂ < numTuples →
      soaIdx numTuples tupleSize i₁ k₁ = soaIdx numTuples tupleSize i₂ k₂ →
      i₁ = i₂ ∧ k₁ = k₂) := by
  constructor
  · intro i₁ k₁ i₂ k₂ hk₁ hk₂ heq
    exact pairIdx_inj i₁ k₁ i₂ k₂ tupleSize hk₁ hk₂ heq
  · intro i₁ k₁ i₂ k₂ hi₁ hi₂ heq
    have h := pairIdx_inj k₁ i₁ k₂ i₂ numTuples hi₁ hi₂ heq
    exact ⟨h.2, h.1⟩

/-- Model of `keisan::BatchSolveResult` (`include/keisan/ktensor.hpp:753-756`). -/
structure BatchSolveResult where
  ok : Bool
  failedBatchIndex : Nat
  deriving DecidableEq, Repr

/-- Per-lane commit in `try_lu_factor_batched_soa_impl` (`include/keisan/ktensor.hpp:1594-1608`). -/
def commitLane {α : Type} (singular : Bool) (oldVal newVal : α) : α :=
  if singular then oldVal else newVal

theorem lu_singular_no_write {α : Type} (oldVal newVal : α) :
    commitLane true oldVal newVal = oldVal := rfl

/-- Exact model of `record_fail` in `run_batched_soa_kernel` (`include/keisan/ktensor.hpp:993-998`). -/
def recordFail (acc : BatchSolveResult) (idx : Nat) : BatchSolveResult :=
  if acc.ok then ⟨false, idx⟩ else ⟨false, min acc.failedBatchIndex idx⟩

def scanBatchAux (isSingular : Nat → Bool) : Nat → BatchSolveResult
  | 0 => ⟨true, 0⟩
  | n + 1 =>
    let prev := scanBatchAux isSingular n
    if isSingular n then recordFail prev n else prev

def scanBatch (batchSize : Nat) (isSingular : Nat → Bool) : BatchSolveResult :=
  scanBatchAux isSingular batchSize

private theorem scanBatchAux_spec (isSingular : Nat → Bool) (n : Nat) :
    let res := scanBatchAux isSingular n
    (res.ok = true → ∀ j, j < n → isSingular j = false) ∧
    (res.ok = false → res.failedBatchIndex < n ∧ isSingular res.failedBatchIndex = true ∧
      ∀ j, j < res.failedBatchIndex → isSingular j = false) := by
  induction n with
  | zero =>
    simp [scanBatchAux]
  | succ k ih =>
    dsimp [scanBatchAux]
    obtain ⟨ih_ok, ih_fail⟩ := ih
    cases hsing : isSingular k
    · simp only [Bool.false_eq_true, ↓reduceIte]
      constructor
      · intro hok j hj
        rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hlt | rfl
        · exact ih_ok hok j hlt
        · exact hsing
      · intro hfail
        obtain ⟨hlt, hts, hmin⟩ := ih_fail hfail
        exact ⟨Nat.lt_succ_of_lt hlt, hts, hmin⟩
    · simp only [↓reduceIte]
      cases hprev : (scanBatchAux isSingular k).ok
      · have hfail := ih_fail hprev
        obtain ⟨hlt, hts, hmin⟩ := hfail
        have hmin_le : (scanBatchAux isSingular k).failedBatchIndex ≤ k := Nat.le_of_lt hlt
        have hrec : (recordFail (scanBatchAux isSingular k) k) =
            ⟨false, (scanBatchAux isSingular k).failedBatchIndex⟩ := by
          unfold recordFail
          simp [hprev, Nat.min_eq_left hmin_le]
        rw [hrec]
        constructor
        · intro h; simp at h
        · intro _
          exact ⟨Nat.lt_succ_of_lt hlt, hts, hmin⟩
      · have hrec : (recordFail (scanBatchAux isSingular k) k) = ⟨false, k⟩ := by
          unfold recordFail
          simp [hprev]
        rw [hrec]
        constructor
        · intro h; simp at h
        · intro _
          exact ⟨Nat.lt_succ_self k, hsing, ih_ok hprev⟩

theorem lu_min_failed_index (batchSize : Nat) (isSingular : Nat → Bool) :
    ((scanBatch batchSize isSingular).ok = true → ∀ j, j < batchSize → isSingular j = false) ∧
    ((scanBatch batchSize isSingular).ok = false →
      (scanBatch batchSize isSingular).failedBatchIndex < batchSize ∧
      isSingular (scanBatch batchSize isSingular).failedBatchIndex = true ∧
      ∀ j, j < (scanBatch batchSize isSingular).failedBatchIndex → isSingular j = false) :=
  scanBatchAux_spec isSingular batchSize

end KeisanProofs
