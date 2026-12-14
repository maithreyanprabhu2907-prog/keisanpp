namespace KeisanProofs

/-- Valid SIMD vector widths supported by `keisan::simd::SimdVec<T>` (`include/keisan/ksimd.hpp`). -/
def validSimdWidth (W : Nat) : Prop :=
  W = 1 ∨ W = 2 ∨ W = 4 ∨ W = 8 ∨ W = 16

theorem validSimdWidth_pos {W : Nat} (hW : validSimdWidth W) : 0 < W := by
  rcases hW with rfl | rfl | rfl | rfl | rfl <;> decide

/-- Lane bijection and chunk disjointness for `[0, (batch_size / W) * W)` (`include/keisan/ktensor.hpp:1002-1004`). -/
theorem simd_lane_bijection (batch_size W : Nat) (hW : validSimdWidth W) :
    let num_chunks := batch_size / W
    let simd_end := num_chunks * W
    (∀ i, i < simd_end →
      i / W < num_chunks ∧ i % W < W ∧ (i / W) * W + i % W = i) ∧
    (∀ c₁ l₁ c₂ l₂, l₁ < W → l₂ < W → c₁ * W + l₁ = c₂ * W + l₂ → c₁ = c₂ ∧ l₁ = l₂) := by
  intro num_chunks simd_end
  have hpos : 0 < W := validSimdWidth_pos hW
  constructor
  · intro i hi
    refine ⟨?_, Nat.mod_lt i hpos, ?_⟩
    · exact Nat.div_lt_of_lt_mul (by simpa [simd_end, Nat.mul_comm] using hi)
    · rw [Nat.mul_comm]
      exact Nat.div_add_mod i W
  · intro c₁ l₁ c₂ l₂ hl₁ hl₂ heq
    have hdiv : (c₁ * W + l₁) / W = (c₂ * W + l₂) / W := congrArg (· / W) heq
    have hmod : (c₁ * W + l₁) % W = (c₂ * W + l₂) % W := congrArg (· % W) heq
    rw [Nat.mul_comm c₁ W, Nat.mul_comm c₂ W] at hdiv hmod
    rw [Nat.mul_add_div hpos, Nat.div_eq_of_lt hl₁, Nat.add_zero,
        Nat.mul_add_div hpos, Nat.div_eq_of_lt hl₂, Nat.add_zero] at hdiv
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hl₁,
        Nat.mul_add_mod, Nat.mod_eq_of_lt hl₂] at hmod
    exact ⟨hdiv, hmod⟩

/-- Tail mask predicate for `rem < W` remaining elements (`include/keisan/ksimd.hpp`). -/
def tailMask (rem _W lane : Nat) : Bool :=
  lane < rem

/-- Full coverage and exclusivity between SIMD chunks `[0, simd_end)` and scalar tail `[simd_end, batch_size)`. -/
theorem simd_tail_coverage (batch_size W : Nat) (hW : validSimdWidth W) :
    let num_chunks := batch_size / W
    let simd_end := num_chunks * W
    let rem := batch_size - simd_end
    simd_end ≤ batch_size ∧
    rem < W ∧
    (∀ i, i < batch_size → (i < simd_end ∨ (simd_end ≤ i ∧ i < batch_size)) ∧ ¬(i < simd_end ∧ simd_end ≤ i)) ∧
    (∀ lane, lane < W → (tailMask rem W lane = true ↔ lane < rem)) := by
  intro num_chunks simd_end rem
  have hpos : 0 < W := validSimdWidth_pos hW
  have hle : simd_end ≤ batch_size := by
    dsimp [simd_end, num_chunks]
    rw [Nat.mul_comm]
    exact Nat.mul_div_le batch_size W
  have hrem : rem < W := by
    dsimp [rem, simd_end, num_chunks]
    have hmod : batch_size % W < W := Nat.mod_lt batch_size hpos
    have hsub : batch_size - (batch_size / W) * W = batch_size % W := by
      have hdm : W * (batch_size / W) + batch_size % W = batch_size := Nat.div_add_mod batch_size W
      rw [Nat.mul_comm (batch_size / W) W]
      omega
    omega
  refine ⟨hle, hrem, ?_, ?_⟩
  · intro i hi
    constructor
    · by_cases hlt : i < simd_end
      · exact Or.inl hlt
      · exact Or.inr ⟨Nat.le_of_not_lt hlt, hi⟩
    · intro ⟨h1, h2⟩
      exact Nat.not_lt_of_le h2 h1
  · intro lane _
    simp [tailMask]

end KeisanProofs
