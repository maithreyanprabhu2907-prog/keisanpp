namespace KeisanProofs

/-- Exact model of `check_tensor3d_mdspan_strides` overflow guard (`include/keisan/views.hpp:126-135`). -/
def tensor3dStrideOverflowSafe (ny stride_y max_sz : Nat) : Prop :=
  ny = 0 ∨ stride_y ≤ max_sz / ny

/-- Unbounded theorem closing SeaHorn's Spacer LIA nonlinear gap on `ny * stride_y`. -/
theorem tensor3d_plane_stride_no_overflow
    (ny stride_y max_sz : Nat)
    (h : tensor3dStrideOverflowSafe ny stride_y max_sz) :
    ny * stride_y ≤ max_sz := by
  cases h with
  | inl hzero =>
    subst hzero
    simp
  | inr hdiv =>
    by_cases hny : ny = 0
    · subst hny; simp
    · have hpos : 0 < ny := Nat.pos_of_ne_zero hny
      have hmul : stride_y * ny ≤ (max_sz / ny) * ny := Nat.mul_le_mul_right ny hdiv
      have hle : (max_sz / ny) * ny ≤ max_sz := by
        rw [Nat.mul_comm]
        exact Nat.mul_div_le max_sz ny
      rw [Nat.mul_comm] at hmul
      exact Nat.le_trans hmul hle

/-- Exact model of `check_tensor3d_span_bounds` (`nx * ny * nz <= buffer_size`). -/
theorem tensor3d_span_no_overflow
    (nx ny nz max_sz : Nat)
    (_h1 : nx = 0 ∨ ny ≤ max_sz / nx)
    (h2 : nx * ny = 0 ∨ nz ≤ max_sz / (nx * ny)) :
    nx * ny * nz ≤ max_sz := by
  cases h2 with
  | inl hxy0 =>
    rw [hxy0]
    simp
  | inr hnz =>
    by_cases hxy : nx * ny = 0
    · rw [hxy]; simp
    · have hpos : 0 < nx * ny := Nat.pos_of_ne_zero hxy
      have hmul : nz * (nx * ny) ≤ (max_sz / (nx * ny)) * (nx * ny) :=
        Nat.mul_le_mul_right (nx * ny) hnz
      have hle : (max_sz / (nx * ny)) * (nx * ny) ≤ max_sz := by
        rw [Nat.mul_comm]
        exact Nat.mul_div_le max_sz (nx * ny)
      rw [Nat.mul_comm] at hmul
      exact Nat.le_trans hmul hle

/-- Unbounded CSR `row_ptr` validity invariant (`include/keisan/sparse.hpp:74-93`). -/
def validRowPtr (rows : Nat) (rowPtr : Nat → Nat) : Prop :=
  (rows = 0) ∨ (rowPtr 0 = 0 ∧ ∀ r, r < rows → rowPtr r ≤ rowPtr (r + 1))

/-- Inductive proof: valid CSR `row_ptr` implies every prefix `i ≤ rows` is bounded by `rowPtr rows`. -/
theorem csr_row_ptr_monotone_le
    (rows : Nat) (rowPtr : Nat → Nat)
    (h : validRowPtr rows rowPtr)
    (hrows : 0 < rows) :
    ∀ i j, i ≤ j → j ≤ rows → rowPtr i ≤ rowPtr j := by
  intro i j hij hj
  cases h with
  | inl hz =>
    rw [hz] at hrows
    exact absurd hrows (Nat.lt_irrefl 0)
  | inr hvalid =>
    obtain ⟨_, hstep⟩ := hvalid
    induction j with
    | zero =>
      have hi : i = 0 := Nat.eq_zero_of_le_zero hij
      subst hi
      exact Nat.le_refl _
    | succ k ih =>
      by_cases hik : i ≤ k
      · have hk_lt : k < rows := Nat.lt_of_lt_of_le (Nat.lt_succ_self k) hj
        exact Nat.le_trans (ih hik (Nat.le_of_lt hk_lt)) (hstep k hk_lt)
      · have heq : i = k + 1 := Nat.le_antisymm hij (Nat.lt_of_not_ge hik)
        subst heq
        exact Nat.le_refl _

/-- Unbounded CSR `col_idx` validity (`include/keisan/sparse.hpp:96-113`). -/
def validColIdx (nnz cols : Nat) (colIdx : Nat → Nat) : Prop :=
  ∀ k, k < nnz → colIdx k < cols

/-- Combined unbounded CSR structure theorem: every row slice `[rowPtr r, rowPtr (r+1))`
    indexes valid columns `< cols`. -/
theorem csr_structure_safe
    (rows cols : Nat) (rowPtr colIdx : Nat → Nat)
    (hrp : validRowPtr rows rowPtr)
    (hci : validColIdx (rowPtr rows) cols colIdx)
    (hrows : 0 < rows) :
    ∀ r k, r < rows → rowPtr r ≤ k → k < rowPtr (r + 1) → colIdx k < cols := by
  intro r k hr _ hlt
  have hmono : rowPtr (r + 1) ≤ rowPtr rows :=
    csr_row_ptr_monotone_le rows rowPtr hrp hrows (r + 1) rows hr (Nat.le_refl rows)
  exact hci k (Nat.lt_of_lt_of_le hlt hmono)

end KeisanProofs
