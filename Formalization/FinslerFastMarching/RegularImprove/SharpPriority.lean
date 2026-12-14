import RegularImprove.SharpBlocks

/-!
# Selecting a label using two bounded scans

A site is an admissible pick iff its own key is exact and no block key
has a smaller rank. Equal ranks in different blocks are allowed, and a
winning block always contains at least one site attaining its key.
-/
noncomputable section
namespace Finsler.Regular.Blocks
open Finsler.RegularError Triangles
open scoped Classical
variable {I : Type*} [DecidableEq I] {A W : Finset I} {k : ℕ}
  {D : Layout A k} {S : I → Set ℝ} {q : Table I k} {x : I} {t : ℝ}

theorem key_some {s : Set ℝ} {v : Option ℝ} (h : Key s v) :
    v = some t ↔ Key s (some t) := by
  constructor
  · rintro rfl; exact h
  · intro ht
    change IsLeast s t at ht
    cases v with
    | none =>
      change s = ∅ at h
      have hm := ht.1
      rw [h] at hm
      exact False.elim hm
    | some u =>
      change IsLeast s u at h
      exact congrArg some (h.unique ht)

theorem Valid.label (h : Valid D W S q) (hW : W ⊆ A) (hx : x ∈ W) :
    q.label x = some t ↔ Key (S x) (some t) := by
  simpa only [live,if_pos hx] using key_some (t := t) (h.labels x (hW hx))

theorem Valid.witness (h : Valid D W S q) (hW : W ⊆ A) {r : Fin k}
    (hr : q.best r = some t) :
    ∃ i ∈ D.block r, i ∈ W ∧ q.label i = some t := by
  have hm : IsLeast (bag D W S r) t := (key_some (h.blocks r)).mp hr
  obtain ⟨i,hi,ht⟩ := Set.mem_iUnion₂.mp hm.1
  have hw : i ∈ W := by
    by_contra he
    simp [live,he] at ht
  rw [live,if_pos hw] at ht
  refine ⟨i,hi,hw,(h.label hW hw).mpr ?_⟩
  change IsLeast (S i) t
  refine ⟨ht,?_⟩
  intro s hs
  exact hm.2 (Set.mem_iUnion₂.mpr ⟨i,hi,by rwa [live,if_pos hw]⟩)

theorem Valid.cheaper (h : Valid D W S q) (hW : W ⊆ A) (hx : x ∈ W)
    (ht : q.label x = some t) :
    ∃ s, q.best (D.owner x) = some s ∧ s ≤ t := by
  have hm : IsLeast (S x) t := (h.label hW hx).mp ht
  have hmem : t ∈ bag D W S (D.owner x) := Set.mem_iUnion₂.mpr
    ⟨x,(D.mem _ _).mpr ⟨hW hx,rfl⟩,by rw [live,if_pos hx]; exact hm.1⟩
  have hb := h.blocks (D.owner x)
  cases e : q.best (D.owner x) with
  | none =>
    rw [e] at hb
    change bag D W S (D.owner x) = ∅ at hb
    rw [hb] at hmem
    exact False.elim hmem
  | some s =>
    rw [e] at hb
    change IsLeast (bag D W S (D.owner x)) s at hb
    exact ⟨s,rfl,hb.2 hmem⟩

/-- Rank-minimality among node keys can be checked on just the k block
summaries. A site realizing the best rank in a selected block can then
be found by at most k label inspections (Valid.witness, Layout.small). -/
theorem Valid.summary_iff (h : Valid D W S q) (hW : W ⊆ A)
    {R : Type*} [Preorder R] {rank : ℝ → R} (mono : Monotone rank) :
    (∀ j ∈ W, ∀ s, Key (S j) (some s) → rank t ≤ rank s) ↔
    (∀ r s, q.best r = some s → rank t ≤ rank s) := by
  constructor
  · intro hh r s he
    obtain ⟨i,_,hi,hq⟩ := h.witness hW he
    exact hh i hi s ((h.label hW hi).mp hq)
  · intro hh j hj s hs
    obtain ⟨v,hv,hle⟩ := h.cheaper hW hj ((h.label hW hj).mpr hs)
    exact (hh _ _ hv).trans (mono hle)

section March
variable {Ω : Domain} {J : Type*} [Fintype I]
  {G : Grid Ω I (FaceAction J)} {Q : Gauge Ω} {R : Type*} [LinearOrder R]
  {rank : ℝ → R} {g u : I → ℝ} {cap : ℝ}

def costs (G : Grid Ω I (FaceAction J)) (Q : Gauge Ω)
    (W : Finset I) (g : I → ℝ) (cap : ℝ) (i : I) :=
  allCosts G Q W g i ∩ Set.Iic cap

/-- Capped per-node and per-block minima implement precisely the legal
choices of the original problem, including its permitted ties. -/
theorem pick_iff {D : Layout (march G Q rank).interior k}
    (hv : (march G Q rank).Valid) (hW : W ⊆ (march G Q rank).interior)
    (sol : (march G Q rank).Solves W g u) (hc : ∀ i ∈ W, u i ≤ cap)
    (h : Valid D W (costs G Q W g cap) q) :
    (march G Q rank).Pick W g x t ↔
      x ∈ W ∧ q.label x = some t ∧ ∀ r s, q.best r = some s → rank t ≤ rank s := by
  rw [Problem.Pick.capped_iff hv hW sol hc, ← h.summary_iff (rank := rank) hW hv.mono]
  constructor
  · rintro ⟨hx,ht,hc',hmin⟩
    refine ⟨hx,(h.label hW hx).mpr (capped_trial.mpr ⟨ht,hc'⟩),?_⟩
    intro j hj s hs
    obtain ⟨htr,hle⟩ := (capped_trial (rank := rank)).mp hs
    exact hmin j hj s htr hle
  · rintro ⟨hx,ht,hmin⟩
    obtain ⟨htr,hle⟩ := (capped_trial (rank := rank)).mp ((h.label hW hx).mp ht)
    exact ⟨hx,htr,hle,fun j hj s hs hle' => hmin j hj s (capped_trial.mpr ⟨hs,hle'⟩)⟩

omit [DecidableEq I] in
/-- A live tentative key is no smaller than the final label, and no
larger than the prescribed cap. It is not enough to bound final labels alone. -/
theorem tentative_range (hv : (march G Q rank).Valid)
    (sol : (march G Q rank).Solves W g u) (hx : x ∈ W)
    (ht : Key (costs G Q W g cap x) (some t)) : u x ≤ t ∧ t ≤ cap := by
  obtain ⟨htr,hle⟩ := (capped_trial (rank := rank)).mp ht
  obtain ⟨a,ha,he⟩ := sol.2 x hx
  exact ⟨he.symm.le.trans (ha.le_trial hv sol.1 htr),hle⟩

end March
end Finsler.Regular.Blocks
end
