import Regular.Theorem

/-! # Why one cached tentative label and reverse incidences suffice

Settling x cannot remove previously available costs. Any newly available
cost is on a face incident on x. Consequently it suffices to compute
one restricted minimum per incident face and keep only a single, capped
minimum per pending site. This verifies the update model underlying the
event counts in Regular.Work.
-/
noncomputable section
namespace Finsler.Regular

open Finsler.RegularError

/-- A missing tentative key means no cost in the represented set. -/
def Key (s : Set ℝ) (k : Option ℝ) : Prop :=
  match k with
  | none => s = ∅
  | some t => IsLeast s t

def merge (x y : Option ℝ) : Option ℝ :=
  match x, y with
  | none, b => b
  | a, none => a
  | some a, some b => some (min a b)

theorem key_exists {s : Set ℝ} (hs : IsCompact s) : ∃ k, Key s k := by
  rcases s.eq_empty_or_nonempty with h|h
  · exact ⟨none,h⟩
  · obtain ⟨t,ht⟩ := hs.exists_isLeast h
    exact ⟨some t,ht⟩

theorem Key.combine {s t : Set ℝ} {x y : Option ℝ} (hx : Key s x) (hy : Key t y) :
    Key (s ∪ t) (merge x y) := by
  cases x with
  | none =>
    change s = ∅ at hx
    simpa only [hx,Set.empty_union,merge] using hy
  | some a =>
    cases y with
    | none =>
      change t = ∅ at hy
      simpa only [hy,Set.union_empty,merge] using hx
    | some b =>
      change IsLeast s a at hx
      change IsLeast t b at hy
      change IsLeast (s ∪ t) (min a b)
      constructor
      · rcases le_total a b with h|h
        · rw [min_eq_left h]; exact Or.inl hx.1
        · rw [min_eq_right h]; exact Or.inr hy.1
      · intro z hz
        rcases hz with hs|ht
        · exact (min_le_left _ _).trans (hx.2 hs)
        · exact (min_le_right _ _).trans (hy.2 ht)

/-- A linear pass through a finite list of touched faces, with one constant
time key comparison per face. No comparisons of sets occur in the fold. -/
theorem Key.fold {J : Type*} (l : List J) (s : J → Set ℝ) (k : J → Option ℝ)
    (hk : ∀ f ∈ l, Key (s f) (k f)) :
    Key (⋃ f ∈ l, s f) (l.foldr (fun f acc => merge (k f) acc) none) := by
  induction l with
  | nil => simp [Key]
  | cons f rest ih =>
    have hunion : (⋃ z ∈ f :: rest, s z) = s f ∪ ⋃ z ∈ rest, s z := by
      ext x
      simp only [Set.mem_iUnion₂, List.mem_cons, Set.mem_union]
      constructor
      · rintro ⟨j,(rfl|hj),h⟩
        · exact Or.inl h
        · exact Or.inr ⟨j,hj,h⟩
      · rintro (h|⟨j,hj,h⟩)
        · exact ⟨f,Or.inl rfl,h⟩
        · exact ⟨j,Or.inr hj,h⟩
    rw [hunion,List.foldr_cons]
    exact (hk f (List.mem_cons_self ..)).combine
      (ih (fun j hj => hk j (List.mem_cons_of_mem _ hj)))

namespace Problem
variable {I A C R : Type*} [LinearOrder C] [LinearOrder R]
variable {P : Problem I A C R} {W : Finset I} {g u : I → C} {i : I} {t : C}

/-- At every state of a correct run, an array stopping at the certified cap
preserves all allowed priority choices, including ties. -/
theorem Pick.capped_iff (hv : P.Valid) (hW : W ⊆ P.interior) (sol : P.Solves W g u)
    {cap : C} (hc : ∀ j ∈ W, u j ≤ cap) :
    P.Pick W g i t ↔ i ∈ W ∧ P.Trial W g i t ∧ t ≤ cap ∧
      ∀ j ∈ W, ∀ s, P.Trial W g j s → s ≤ cap → P.rank t ≤ P.rank s := by
  constructor
  · intro pick
    exact ⟨pick.1,pick.2.1,(pick.exact_value hv hW sol).symm.le.trans (hc i pick.1),
      fun j hj s hs _ => pick.2.2 j hj s hs⟩
  · rintro ⟨hi,ht,hle,h⟩
    refine ⟨hi,ht,?_⟩
    intro j hj s hs
    rcases le_total s cap with h'|h'
    · exact h j hj s hs h'
    · exact hv.mono (hle.trans h')

end Problem

namespace Triangles
variable {D : Domain} {I J : Type*} [Fintype I] [DecidableEq I]
variable {G : Grid D I (FaceAction J)} {Q : Gauge D} (T : Triangles G Q)
variable {i x : I} {W : Finset I} {g : I → ℝ}

def allCosts (G : Grid D I (FaceAction J)) (Q : Gauge D)
    (W : Finset I) (g : I → ℝ) (i : I) : Set ℝ :=
  {d | ∃ a, (march G Q id).Enabled W i a ∧ G.trial Q i a g = d}

def touched (i x : I) : Finset J :=
  (T.faces i).filter fun f => x ∈ neighbors G i f

omit [DecidableEq I] in
theorem capped_trial {cap t : ℝ} {R : Type*} {rank : ℝ → R} :
    Key (allCosts G Q W g i ∩ Set.Iic cap) (some t) ↔
    (march G Q rank).Trial W g i t ∧ t ≤ cap := by
  constructor
  · rintro ⟨⟨⟨a,ha,he⟩,ht⟩,h⟩
    refine ⟨⟨a,⟨ha,?_⟩,he⟩,ht⟩
    intro b hb
    change G.trial Q i a g ≤ G.trial Q i b g
    rw [he]
    rcases le_total (G.trial Q i b g) cap with hl|hl
    · exact h ⟨⟨b,hb,rfl⟩,hl⟩
    · exact le_trans ht hl
  · rintro ⟨⟨a,ha,he⟩,ht⟩
    refine ⟨⟨⟨a,ha.1,he⟩,ht⟩,?_⟩
    rintro _ ⟨⟨b,hb,rfl⟩,_⟩
    exact he.symm.le.trans (ha.2 b hb)

include T in
theorem costs_change (hi : G.active i) (hx : x ∈ W) (t : ℝ) :
    allCosts G Q (W.erase x) (Function.update g x t) i = allCosts G Q W g i ∪
      ⋃ f ∈ T.touched i x, cache (G := G) (Q := Q) (W.erase x) (Function.update g x t) i f := by
  ext d
  constructor
  · rintro ⟨⟨f,p⟩,he,rfl⟩
    obtain ⟨hf,hp⟩ := (T.enabled_iff hi (W.erase x) p).mp he
    have he' : G.trial Q i (f,p) (Function.update g x t) ∈
        cache (G := G) (Q := Q) (W.erase x) (Function.update g x t) i f := ⟨p,hp,rfl⟩
    by_cases hit : x ∈ neighbors G i f
    · exact Or.inr (Set.mem_iUnion₂.mpr ⟨f,Finset.mem_filter.mpr ⟨hf,hit⟩,he'⟩)
    · rw [T.cache_stable hi hf hit] at he'
      obtain ⟨q,hq,eq⟩ := he'
      exact Or.inl ⟨(f,q), (T.enabled_iff hi W q).mpr ⟨hf,hq⟩,eq⟩
  · rintro (hold|hc)
    · obtain ⟨a,ha,eq⟩ := hold
      have he : (march G Q id).Enabled (W.erase x) i a :=
        ⟨ha.1,fun j hj hj' => ha.2 j hj (Finset.mem_of_mem_erase hj')⟩
      have val := ha.agree (T.valid (exact_priority T.gap_pos))
        (u := Function.update g x t) (g := g) (by
          intro j hj
          exact Function.update_of_ne (fun (e : j = x) => hj (e.symm ▸ hx)) _ _)
      exact ⟨a,he,val.trans eq⟩
    · obtain ⟨f,hf,p,hp,eq⟩ := Set.mem_iUnion₂.mp hc
      exact ⟨(f,p),(T.enabled_iff hi _ p).mpr ⟨(Finset.mem_filter.mp hf).1,hp⟩,eq⟩

omit [Fintype I] [DecidableEq I] in
/-- Each touched face admits an exact capped key. -/
theorem face_key (hi : G.active i) {f : J} (hf : f ∈ T.faces i)
    (W : Finset I) (g : I → ℝ) (cap : ℝ) :
    ∃ k, Key (cache (G := G) (Q := Q) W g i f ∩ Set.Iic cap) k :=
  key_exists (((compact_weightsOn W i f).image
    (T.continuous_trial hi hf g)).inter_right isClosed_Iic)

/-- The cached-key update suffices. The old and new keys are individual
numbers or empty; all newly minimized records are at incident faces only.
Together with capped_trial and Pick.capped_iff this connects the event
count to the exact algorithm. -/
theorem update_key (hi : G.active i) (hx : x ∈ W) (t cap : ℝ)
    (old : Option ℝ) (key : J → Option ℝ)
    (hOld : Key (allCosts G Q W g i ∩ Set.Iic cap) old)
    (hNew : ∀ f ∈ T.touched i x, Key (cache (G := G) (Q := Q)
      (W.erase x) (Function.update g x t) i f ∩ Set.Iic cap) (key f)) :
    Key (allCosts G Q (W.erase x) (Function.update g x t) i ∩ Set.Iic cap)
      (merge old ((T.touched i x).toList.foldr (fun f acc => merge (key f) acc) none)) := by
  rw [T.costs_change hi hx t,Set.union_inter_distrib_right]
  let s (f) := cache (G := G) (Q := Q) (W.erase x) (Function.update g x t) i f
  have e : (⋃ f ∈ T.touched i x, s f) ∩ Set.Iic cap =
      ⋃ f ∈ (T.touched i x).toList, s f ∩ Set.Iic cap := by
    ext d
    simp only [Set.mem_inter_iff,Set.mem_iUnion₂,Finset.mem_toList,Set.mem_Iic]
    constructor
    · rintro ⟨⟨j,hj,h⟩,ha⟩
      exact ⟨j,hj,h,ha⟩
    · rintro ⟨j,hj,h,ha⟩
      exact ⟨⟨j,hj,h⟩,ha⟩
  rw [e]
  exact hOld.combine (Key.fold _ _ _ (fun f hf => hNew f (Finset.mem_toList.mp hf)))

end Triangles
end Finsler.Regular
end
