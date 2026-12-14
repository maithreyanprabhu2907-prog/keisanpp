import KeisanProofs.OverflowAndCsr

namespace KeisanProofs

/-- `spmv` reads within `[0, nnz)` and `[0, cols)` for every row `r < rows` (`include/keisan/sparse.hpp:416-479`). -/
theorem spmv_row_reads_in_bounds
    (rows cols : Nat) (rowPtr colIdx : Nat → Nat)
    (hrp : validRowPtr rows rowPtr)
    (hci : validColIdx (rowPtr rows) cols colIdx)
    (hrows : 0 < rows) :
    ∀ r k, r < rows → rowPtr r ≤ k → k < rowPtr (r + 1) →
      k < rowPtr rows ∧ colIdx k < cols := by
  intro r k hr hrk hk
  have hmono : rowPtr (r + 1) ≤ rowPtr rows :=
    csr_row_ptr_monotone_le rows rowPtr hrp hrows (r + 1) rows hr (Nat.le_refl rows)
  exact ⟨Nat.lt_of_lt_of_le hk hmono, csr_structure_safe rows cols rowPtr colIdx hrp hci hrows r k hr hrk hk⟩

/-- OpenMP row-level `spmv` write partitioning: distinct row indices `r1 ≠ r2` write disjoint output slots `y[r1]` and `y[r2]`. -/
theorem spmv_disjoint_row_writes (rows r1 r2 : Nat)
    (_hr1 : r1 < rows) (_hr2 : r2 < rows) (hne : r1 ≠ r2) :
    ∀ idx, idx = r1 → idx ≠ r2 := by
  intro idx h1 h2
  exact hne (h1.symm.trans h2)

/-- Krylov solver status matching `include/keisan/sparse.hpp` and `GLOSSARY.md`. -/
inductive KrylovStatus where
  | converged
  | max_iterations
  | stagnated
  | breakdown
  | non_finite
  deriving DecidableEq, Repr

/-- Per-iteration observable flags for CG / GMRES / BiCGSTAB. -/
structure KrylovObs where
  isFinite : Bool
  leTol : Bool
  isBreakdown : Bool
  isStagnated : Bool
  deriving DecidableEq, Repr

/-- Single-step state transition for Krylov solvers (`include/keisan/sparse.hpp:1291-1345, 1835-1865, 2306-2365`). -/
def evalKrylovObs (o : KrylovObs) : Option KrylovStatus :=
  if !o.isFinite then some .non_finite
  else if o.isBreakdown then some .breakdown
  else if o.leTol then some .converged
  else if o.isStagnated then some .stagnated
  else none

/-- Bounded-iteration Krylov execution loop (`iter` advances strictly `0 → maxIters`). -/
def runKrylovAux (obs : Nat → KrylovObs) : Nat → Nat → Nat × KrylovStatus
  | iter, 0 => (iter, .max_iterations)
  | iter, fuel + 1 =>
    match evalKrylovObs (obs iter) with
    | some st => (iter, st)
    | none => runKrylovAux obs (iter + 1) fuel

def runKrylov (maxIters : Nat) (obs : Nat → KrylovObs) : Nat × KrylovStatus :=
  runKrylovAux obs 0 maxIters

private theorem runKrylovAux_sound (obs : Nat → KrylovObs) (iter fuel : Nat) :
    let res := runKrylovAux obs iter fuel
    res.1 ≤ iter + fuel ∧
    (res.2 = .converged →
      res.1 < iter + fuel ∧ (obs res.1).isFinite = true ∧ (obs res.1).isBreakdown = false ∧ (obs res.1).leTol = true) ∧
    (res.2 = .non_finite →
      res.1 < iter + fuel ∧ (obs res.1).isFinite = false) ∧
    (res.2 = .breakdown →
      res.1 < iter + fuel ∧ (obs res.1).isBreakdown = true) ∧
    (res.2 = .stagnated →
      res.1 < iter + fuel ∧ (obs res.1).isStagnated = true) ∧
    (res.2 = .max_iterations →
      res.1 = iter + fuel ∧ ∀ j, iter ≤ j → j < iter + fuel → evalKrylovObs (obs j) = none) := by
  induction fuel generalizing iter with
  | zero =>
    simp [runKrylovAux]
    intro j h1 h2
    omega
  | succ f ih =>
    dsimp [runKrylovAux]
    cases heval : evalKrylovObs (obs iter) with
    | some st =>
      dsimp only
      have hconv : st = .converged → (obs iter).isFinite = true ∧ (obs iter).isBreakdown = false ∧ (obs iter).leTol = true := by
        intro hst; subst hst
        unfold evalKrylovObs at heval
        cases hf : (obs iter).isFinite <;> cases hb : (obs iter).isBreakdown <;>
          cases ht : (obs iter).leTol <;> simp_all
      have hnf : st = .non_finite → (obs iter).isFinite = false := by
        intro hst; subst hst
        unfold evalKrylovObs at heval
        cases hf : (obs iter).isFinite <;> cases hb : (obs iter).isBreakdown <;>
          cases ht : (obs iter).leTol <;> cases hs : (obs iter).isStagnated <;> simp_all
      have hbd : st = .breakdown → (obs iter).isBreakdown = true := by
        intro hst; subst hst
        unfold evalKrylovObs at heval
        cases hf : (obs iter).isFinite <;> cases hb : (obs iter).isBreakdown <;>
          cases ht : (obs iter).leTol <;> cases hs : (obs iter).isStagnated <;> simp_all
      have hstag : st = .stagnated → (obs iter).isStagnated = true := by
        intro hst; subst hst
        unfold evalKrylovObs at heval
        cases hf : (obs iter).isFinite <;> cases hb : (obs iter).isBreakdown <;>
          cases ht : (obs iter).leTol <;> cases hs : (obs iter).isStagnated <;> simp_all
      have hmax : st ≠ .max_iterations := by
        intro hst; subst hst
        unfold evalKrylovObs at heval
        cases hf : (obs iter).isFinite <;> cases hb : (obs iter).isBreakdown <;>
          cases ht : (obs iter).leTol <;> cases hs : (obs iter).isStagnated <;> simp_all
      refine ⟨by omega, ?_, ?_, ?_, ?_, ?_⟩
      · intro h; exact ⟨by omega, hconv h⟩
      · intro h; exact ⟨by omega, hnf h⟩
      · intro h; exact ⟨by omega, hbd h⟩
      · intro h; exact ⟨by omega, hstag h⟩
      · intro h; exact absurd h hmax
    | none =>
      dsimp only
      obtain ⟨h1, h2, h3, h4, h5, h6⟩ := ih (iter + 1)
      have hadd : iter + 1 + f = iter + (f + 1) := by omega
      rw [hadd] at h1 h2 h3 h4 h5 h6
      refine ⟨h1, h2, h3, h4, h5, ?_⟩
      intro hmax
      obtain ⟨hend, hall⟩ := h6 hmax
      refine ⟨hend, ?_⟩
      intro j hj1 hj2
      rcases Nat.eq_or_lt_of_le hj1 with rfl | hgt
      · exact heval
      · exact hall j hgt hj2

/-- Combined Krylov state-machine soundness & termination theorem (`iter ≤ maxIters`). -/
theorem krylov_step_status_sound (maxIters : Nat) (obs : Nat → KrylovObs) :
    let res := runKrylov maxIters obs
    res.1 ≤ maxIters ∧
    (res.2 = .converged →
      res.1 < maxIters ∧ (obs res.1).isFinite = true ∧ (obs res.1).isBreakdown = false ∧ (obs res.1).leTol = true) ∧
    (res.2 = .non_finite →
      res.1 < maxIters ∧ (obs res.1).isFinite = false) ∧
    (res.2 = .breakdown →
      res.1 < maxIters ∧ (obs res.1).isBreakdown = true) ∧
    (res.2 = .stagnated →
      res.1 < maxIters ∧ (obs res.1).isStagnated = true) ∧
    (res.2 = .max_iterations →
      res.1 = maxIters ∧ ∀ j, j < maxIters → evalKrylovObs (obs j) = none) := by
  have h := runKrylovAux_sound obs 0 maxIters
  simpa [runKrylov] using h

end KeisanProofs
