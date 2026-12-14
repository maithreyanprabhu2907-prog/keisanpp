namespace KeisanProofs

/-- Exact model of `keisan::detail::OverlapKind` (`include/keisan/kcore.hpp:1163`). -/
inductive OverlapKind where
  | none
  | exact
  | partialOverlap
  deriving DecidableEq, Repr

/-- Exact model of `keisan::detail::combine_overlap` (`include/keisan/kcore.hpp:1165-1169`). -/
def combineOverlap (a b : OverlapKind) : OverlapKind :=
  match a, b with
  | .partialOverlap, _ => .partialOverlap
  | _, .partialOverlap => .partialOverlap
  | .exact, _ => .exact
  | _, .exact => .exact
  | .none, .none => .none

theorem combineOverlap_comm (a b : OverlapKind) :
    combineOverlap a b = combineOverlap b a := by
  cases a <;> cases b <;> rfl

theorem combineOverlap_assoc (a b c : OverlapKind) :
    combineOverlap (combineOverlap a b) c = combineOverlap a (combineOverlap b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem combineOverlap_idem (a : OverlapKind) :
    combineOverlap a a = a := by
  cases a <;> rfl

theorem combineOverlap_none_left (a : OverlapKind) :
    combineOverlap .none a = a := by
  cases a <;> rfl

theorem combineOverlap_partial_left (a : OverlapKind) :
    combineOverlap .partialOverlap a = .partialOverlap := by
  cases a <;> rfl

/-- Memory range descriptor for expression leaves and destination buffer. -/
structure MemRange where
  beginAddr : Nat
  endAddr : Nat
  elemSize : Nat
  stride : Nat
  deriving DecidableEq, Repr

/-- Non-empty half-open interval overlap (`include/keisan/kcore.hpp:1184, 1205`). -/
def rangesOverlap (a b : MemRange) : Bool :=
  a.beginAddr < b.endAddr && b.beginAddr < a.endAddr

/-- Leaf overlap classification (`include/keisan/kcore.hpp:1185-1188, 1206-1209`). -/
def classifyRange (src dst : MemRange) : OverlapKind :=
  if !rangesOverlap src dst then
    .none
  else if src.beginAddr == dst.beginAddr && src.stride == dst.stride && src.elemSize == dst.elemSize then
    .exact
  else
    .partialOverlap

/-- Inductive model of `keisan::detail` expression AST (`BinExpr`/`UnaryExpr`/`TernaryExpr`/leaves). -/
inductive CoreExpr (α : Type) where
  | scalar (val : α)
  | vecRef (r : MemRange) (read : Nat → α)
  | ownedVec (read : Nat → α)
  | strided (r : MemRange) (read : Nat → α)
  | unary (op : α → α) (arg : CoreExpr α)
  | binary (op : α → α → α) (lhs rhs : CoreExpr α)
  | ternary (op : α → α → α → α) (a b c : CoreExpr α)

/-- Index-wise expression evaluation (`evalExpr e i` depends only on leaves at index `i`). -/
def evalExpr {α : Type} : CoreExpr α → Nat → α
  | .scalar v, _ => v
  | .vecRef _ read, i => read i
  | .ownedVec read, i => read i
  | .strided _ read, i => read i
  | .unary op arg, i => op (evalExpr arg i)
  | .binary op l r, i => op (evalExpr l i) (evalExpr r i)
  | .ternary op a b c, i => op (evalExpr a i) (evalExpr b i) (evalExpr c i)

/-- Exact model of `classify_overlap` (`include/keisan/kcore.hpp:1172-1231`). -/
def classifyOverlap {α : Type} (e : CoreExpr α) (dst : MemRange) : OverlapKind :=
  match e with
  | .scalar _ => .none
  | .vecRef r _ => classifyRange r dst
  | .ownedVec _ => .none
  | .strided r _ => classifyRange r dst
  | .unary _ arg => classifyOverlap arg dst
  | .binary _ lhs rhs => combineOverlap (classifyOverlap lhs dst) (classifyOverlap rhs dst)
  | .ternary _ a b c =>
    combineOverlap (combineOverlap (classifyOverlap a dst) (classifyOverlap b dst)) (classifyOverlap c dst)

/-- Every borrowed leaf (`vecRef`/`strided`) in `e` is disjoint from `dst`. -/
def allLeavesDisjoint {α : Type} (e : CoreExpr α) (dst : MemRange) : Prop :=
  match e with
  | .scalar _ => True
  | .vecRef r _ => rangesOverlap r dst = false
  | .ownedVec _ => True
  | .strided r _ => rangesOverlap r dst = false
  | .unary _ arg => allLeavesDisjoint arg dst
  | .binary _ lhs rhs => allLeavesDisjoint lhs dst ∧ allLeavesDisjoint rhs dst
  | .ternary _ a b c => allLeavesDisjoint a dst ∧ allLeavesDisjoint b dst ∧ allLeavesDisjoint c dst

/-- Every borrowed leaf (`vecRef`/`strided`) in `e` is disjoint or exact-aligned with `dst` (no cross-index RAW hazard). -/
def allLeavesInPlaceSafe {α : Type} (e : CoreExpr α) (dst : MemRange) : Prop :=
  match e with
  | .scalar _ => True
  | .vecRef r _ =>
    rangesOverlap r dst = false ∨
      (r.beginAddr = dst.beginAddr ∧ r.stride = dst.stride ∧ r.elemSize = dst.elemSize)
  | .ownedVec _ => True
  | .strided r _ =>
    rangesOverlap r dst = false ∨
      (r.beginAddr = dst.beginAddr ∧ r.stride = dst.stride ∧ r.elemSize = dst.elemSize)
  | .unary _ arg => allLeavesInPlaceSafe arg dst
  | .binary _ lhs rhs => allLeavesInPlaceSafe lhs dst ∧ allLeavesInPlaceSafe rhs dst
  | .ternary _ a b c => allLeavesInPlaceSafe a dst ∧ allLeavesInPlaceSafe b dst ∧ allLeavesInPlaceSafe c dst

private theorem combineOverlap_eq_none {a b : OverlapKind} :
    combineOverlap a b = .none → a = .none ∧ b = .none := by
  cases a <;> cases b <;> simp [combineOverlap]

private theorem combineOverlap_ne_partial {a b : OverlapKind} :
    combineOverlap a b ≠ .partialOverlap → a ≠ .partialOverlap ∧ b ≠ .partialOverlap := by
  cases a <;> cases b <;> simp [combineOverlap]

private theorem classifyRange_eq_none {r dst : MemRange} :
    classifyRange r dst = .none → rangesOverlap r dst = false := by
  unfold classifyRange
  cases h : rangesOverlap r dst <;> simp [h]
  split <;> simp

private theorem classifyRange_ne_partial {r dst : MemRange} :
    classifyRange r dst ≠ .partialOverlap →
      rangesOverlap r dst = false ∨
        (r.beginAddr = dst.beginAddr ∧ r.stride = dst.stride ∧ r.elemSize = dst.elemSize) := by
  unfold classifyRange
  cases h : rangesOverlap r dst
  · intro _; left; rfl
  · simp [h, Bool.and_eq_true, beq_iff_eq]

/-- If `classifyOverlap e dst = .none`, no borrowed leaf in `e` overlaps `dst`. -/
theorem classifyOverlap_none_disjoint {α : Type} (e : CoreExpr α) (dst : MemRange)
    (h : classifyOverlap e dst = .none) :
    allLeavesDisjoint e dst := by
  induction e with
  | scalar _ => trivial
  | vecRef r _ => exact classifyRange_eq_none h
  | ownedVec _ => trivial
  | strided r _ => exact classifyRange_eq_none h
  | unary _ arg ih => exact ih h
  | binary _ lhs rhs ihl ihr =>
    obtain ⟨hl, hr⟩ := combineOverlap_eq_none h
    exact ⟨ihl hl, ihr hr⟩
  | ternary _ a b c iha ihb ihc =>
    obtain ⟨hab, hc⟩ := combineOverlap_eq_none h
    obtain ⟨ha, hb⟩ := combineOverlap_eq_none hab
    exact ⟨iha ha, ihb hb, ihc hc⟩

/-- If `classifyOverlap e dst ≠ .partial`, in-place evaluation at index `i` has no cross-index RAW hazard
    (justifying `assign_fixed_extent_impl` skipping the scratch buffer at `kcore.hpp:1505-1535`). -/
theorem classifyOverlap_not_partial_in_place_safe {α : Type} (e : CoreExpr α) (dst : MemRange)
    (h : classifyOverlap e dst ≠ .partialOverlap) :
    allLeavesInPlaceSafe e dst := by
  induction e with
  | scalar _ => trivial
  | vecRef r _ => exact classifyRange_ne_partial h
  | ownedVec _ => trivial
  | strided r _ => exact classifyRange_ne_partial h
  | unary _ arg ih => exact ih h
  | binary _ lhs rhs ihl ihr =>
    obtain ⟨hl, hr⟩ := combineOverlap_ne_partial h
    exact ⟨ihl hl, ihr hr⟩
  | ternary _ a b c iha ihb ihc =>
    obtain ⟨hab, hc⟩ := combineOverlap_ne_partial h
    obtain ⟨ha, hb⟩ := combineOverlap_ne_partial hab
    exact ⟨iha ha, ihb hb, ihc hc⟩

end KeisanProofs
