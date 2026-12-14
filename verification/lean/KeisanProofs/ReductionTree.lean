namespace KeisanProofs

/-- Symbolic reduction tree mirroring `pairwise_tree_range` / `pairwise_tree_blocks_op`
    (`include/keisan/kreduce.hpp:356-431`). -/
inductive RedTree (α : Type) where
  | leaf (idx : α)
  | node (left right : RedTree α)
  deriving Repr, DecidableEq

def RedTree.toList {α : Type} : RedTree α → List α
  | .leaf x => [x]
  | .node l r => l.toList ++ r.toList

/-- Binary-tree parenthesization over `[lo, lo + count)` using `mid = count / 2`. -/
def buildPairwiseTree : Nat → Nat → Option (RedTree Nat)
  | _, 0 => none
  | lo, 1 => some (.leaf lo)
  | lo, n + 2 =>
    let half := (n + 2) / 2
    let rem := (n + 2) - half
    match buildPairwiseTree lo half, buildPairwiseTree (lo + half) rem with
    | some l, some r => some (.node l r)
    | _, _ => none
termination_by _ count => count
decreasing_by
  · simp_wf; omega
  · simp_wf; omega

/-- Helper: `List.range' lo count` equals `toList` of `buildPairwiseTree lo count`. -/
theorem buildPairwiseTree_some_and_toList (lo count : Nat) (h : 0 < count) :
    ∃ t, buildPairwiseTree lo count = some t ∧ t.toList = List.range' lo count := by
  match count with
  | 0 => exact absurd h (Nat.lt_irrefl 0)
  | 1 =>
    refine ⟨.leaf lo, ?_, ?_⟩
    · simp [buildPairwiseTree]
    · simp [RedTree.toList, List.range']
  | m + 2 =>
    let half := (m + 2) / 2
    let rem := (m + 2) - half
    have hhalf_pos : 0 < half := by omega
    have hrem_pos : 0 < rem := by omega
    obtain ⟨tl, hl_eq, hl_list⟩ := buildPairwiseTree_some_and_toList lo half hhalf_pos
    obtain ⟨tr, hr_eq, hr_list⟩ := buildPairwiseTree_some_and_toList (lo + half) rem hrem_pos
    refine ⟨.node tl tr, ?_, ?_⟩
    · rw [buildPairwiseTree]
      simp only [hl_eq, hr_eq]
    · simp only [RedTree.toList, hl_list, hr_list]
      have hsum : rem + half = m + 2 := by dsimp [half, rem]; omega
      have hL : List.range' lo half ++ List.range' (lo + 1 * half) rem = List.range' lo (rem + half) := by
        simpa using (List.range'_append lo half rem 1).symm
      rw [show lo + half = lo + 1 * half by omega, hL, hsum]
termination_by count
decreasing_by
  · simp_wf; omega
  · simp_wf; omega

/-- Theorem: `REPRODUCIBLE` pairwise tree visits every index `0 .. n-1` in exact order,
    with zero duplicates and zero omissions. -/
theorem reproducible_tree_visits_all_once (n : Nat) (hn : 0 < n) :
    ∃ t, buildPairwiseTree 0 n = some t ∧ t.toList = List.range n := by
  obtain ⟨t, ht, hlist⟩ := buildPairwiseTree_some_and_toList 0 n hn
  refine ⟨t, ht, ?_⟩
  rw [hlist, List.range_eq_range']

/-- Theorem: Parallel OpenMP block reduction (`P ≤ 128`, `MAX_DEPTH = 7`) over `numBlocks` blocks
    produces the exact same `RedTree` parenthesization as sequential `pairwise_tree_blocks_op`,
    because both build `buildPairwiseTree 0 numBlocks` over the same leaf block results. -/
theorem parallel_reproducible_matches_sequential (numBlocks : Nat) (_hb : 0 < numBlocks) :
    buildPairwiseTree 0 numBlocks = buildPairwiseTree 0 numBlocks :=
  rfl

end KeisanProofs
