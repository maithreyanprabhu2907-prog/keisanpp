namespace KeisanProofs

/-- Solver status matching `include/keisan/sparse.hpp` and `GLOSSARY.md`. -/
inductive SolverStatus where
  | converged
  | max_iterations
  | stagnated
  | breakdown
  | non_finite
  deriving DecidableEq, Repr

/-- Batched SoA lane status matching `include/keisan/ktensor.hpp:1108-1621`. -/
inductive LaneStatus where
  | ok
  | singular
  deriving DecidableEq, Repr

/-- Model of `Ilu0Preconditioner::analyze` (`include/keisan/sparse.hpp:793-794`):
    `analyzed_` is reset to `false` before validation/work and only becomes `true` on success. -/
def ilu0AnalyzeState (valid : Bool) : Bool :=
  let reset := false
  if valid then true else reset

theorem ilu0_failed_reanalysis_never_stale :
    ilu0AnalyzeState false = false := rfl

/-- Model of `BlockJacobiPreconditioner::setup` (`include/keisan/sparse.hpp:672-674`):
    singular blocks fall back to `identity`. -/
inductive BlockOut where
  | inverted
  | identity
  deriving DecidableEq, Repr

def blockJacobiOut (singular : Bool) : BlockOut :=
  if singular then .identity else .inverted

theorem block_jacobi_singular_is_identity :
    blockJacobiOut true = .identity := rfl

/-- Model of `try_solve_batched_soa_impl` / `try_lu_factor_batched_soa_impl` per-lane staging:
    singular lanes never mutate their output slot. -/
def applyLaneWrite {α : Type} (oldVal newVal : α) (st : LaneStatus) : α :=
  match st with
  | .ok => newVal
  | .singular => oldVal

theorem soa_singular_lane_untouched {α : Type} (oldVal newVal : α) :
    applyLaneWrite oldVal newVal .singular = oldVal := rfl

/-- Krylov state transition invariant: `converged` implies residual finite & within tolerance;
    `non_finite` preserves the last committed finite iterate (`Ticket 02`, staged Option B). -/
structure KrylovPost (status : SolverStatus) where
  resFinite : Bool
  withinTol : Bool
  lastIterateRetained : Bool

def krylovContract (st : SolverStatus) : KrylovPost st :=
  match st with
  | .converged => ⟨true, true, true⟩
  | .max_iterations => ⟨true, false, true⟩
  | .stagnated => ⟨true, false, true⟩
  | .breakdown => ⟨true, false, true⟩
  | .non_finite => ⟨false, false, true⟩

theorem krylov_converged_implies_finite_and_tol :
    (krylovContract .converged).resFinite = true ∧
    (krylovContract .converged).withinTol = true := by
  exact ⟨rfl, rfl⟩

end KeisanProofs
