import Regular.Cache

/-!
# A two-level alternative to a long bucket scan

Number the interior sites in blocks of at most k sites, with at most k
blocks. Keep a tentative key per site and the minimum key of each block.
A new incident candidate can only decrease a key, so it requires one
merge at each level. On extraction, only the extracted block needs a
rescan. These are concrete operations on keys; sets of attainable costs
are specifications, never operands of the queue operations.

The count later is a direct-address oracle event count. These functions
do not assert that Lean's functional update has a RAM array's access time.
-/

noncomputable section
namespace Finsler.Regular.Blocks
open scoped Classical
variable {I : Type*} [DecidableEq I] {A W : Finset I} {k : ℕ}

/-- Direct-address layout of the already supplied interior indices. -/
structure Layout (A : Finset I) (k : ℕ) where
  owner : I → Fin k
  block : Fin k → Finset I
  mem : ∀ i r, i ∈ block r ↔ i ∈ A ∧ owner i = r
  small : ∀ r, (block r).card ≤ k

def width (n : ℕ) := ⌊Real.sqrt n⌋₊ + 1

theorem width_big (n : ℕ) : n ≤ width n * width n := by
  have hx : Real.sqrt n ≤ (width n : ℝ) := by
    unfold width
    rw [Nat.cast_add,Nat.cast_one]
    exact (Nat.lt_floor_add_one _).le
  have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) hx 2
  rw [Real.sq_sqrt (Nat.cast_nonneg _),sq] at h
  exact_mod_cast h

theorem width_small (n : ℕ) : (width n : ℝ) ≤ Real.sqrt n + 1 := by
  unfold width
  rw [Nat.cast_add,Nat.cast_one]
  exact add_le_add (Nat.floor_le (Real.sqrt_nonneg _)) le_rfl

theorem layout (A : Finset I) : Nonempty (Layout A (width A.card)) := by
  let k := width A.card
  have hk : 0 < k := Nat.succ_pos _
  have hn : Fintype.card A ≤ Fintype.card (Fin k × Fin k) := by
    rw [Fintype.card_coe,Fintype.card_prod,Fintype.card_fin]
    exact width_big A.card
  obtain ⟨f⟩ := Function.Embedding.nonempty_of_card_le hn
  let owner : I → Fin k := fun i => if h : i ∈ A then (f ⟨i,h⟩).1 else ⟨0,hk⟩
  let block := fun r => A.filter (fun i => owner i = r)
  refine ⟨⟨owner,block,fun _ _ => Finset.mem_filter,?_⟩⟩
  intro r
  have hi (i : block r) : i.val ∈ A := (Finset.mem_filter.mp i.property).1
  have he (i : block r) : (f ⟨i.val,hi i⟩).1 = r := by
    simpa only [owner,dif_pos (hi i)] using (Finset.mem_filter.mp i.property).2
  let pos : block r → Fin k := fun i => (f ⟨i.val,hi i⟩).2
  have hinj : Function.Injective pos := by
    intro i j h
    have hf : f ⟨i.val,hi i⟩ = f ⟨j.val,hi j⟩ := Prod.ext ((he i).trans (he j).symm) h
    exact Subtype.ext (congrArg (fun x : A => x.val) (f.injective hf))
  simpa only [Fintype.card_coe,Fintype.card_fin] using Fintype.card_le_of_injective pos hinj

/-- Keys are absent at settled or not-yet-reached sites. -/
structure Table (I : Type*) (k : ℕ) where
  label : I → Option ℝ
  best : Fin k → Option ℝ

variable (D : Layout A k)

def rebuild (q : I → Option ℝ) (r : Fin k) : Option ℝ :=
  (D.block r).toList.foldr (fun i acc => merge (q i) acc) none

def remove (q : Table I k) (x : I) : Table I k :=
  let label := Function.update q.label x none
  ⟨label,Function.update q.best (D.owner x) (rebuild D label (D.owner x))⟩

def decrease (q : Table I k) (x : I) (v : Option ℝ) : Table I k :=
  ⟨Function.update q.label x (merge (q.label x) v),
    Function.update q.best (D.owner x) (merge (q.best (D.owner x)) v)⟩

def live (W : Finset I) (S : I → Set ℝ) (i : I) : Set ℝ :=
  if i ∈ W then S i else ∅

def bag (W : Finset I) (S : I → Set ℝ) (r : Fin k) : Set ℝ :=
  ⋃ i ∈ D.block r, live W S i

structure Valid (W : Finset I) (S : I → Set ℝ) (q : Table I k) : Prop where
  labels : ∀ i ∈ A, Key (live W S i) (q.label i)
  blocks : ∀ r, Key (bag D W S r) (q.best r)

variable {D} {S : I → Set ℝ} {q : Table I k}

lemma rebuild_ok (D : Layout A k) {u : I → Option ℝ}
    (hu : ∀ i ∈ A, Key (live W S i) (u i)) (r : Fin k) :
    Key (bag D W S r) (rebuild D u r) := by
  have h := Key.fold (D.block r).toList (live W S) u
    (fun i hi => hu i ((D.mem i r).mp (Finset.mem_toList.mp hi)).1)
  simpa only [Finset.mem_toList,bag,rebuild] using h

theorem initialize_table (D : Layout A k) {u : I → Option ℝ}
    (hu : ∀ i ∈ A, Key (live W S i) (u i)) :
    Valid D W S ⟨u,rebuild D u⟩ :=
  ⟨hu,rebuild_ok D hu⟩

theorem Valid.remove (h : Valid D W S q) (x : I) :
    Valid D (W.erase x) S (remove D q x) := by
  have hl : ∀ i ∈ A, Key (live (W.erase x) S i) (Function.update q.label x none i) := by
    intro i hi
    by_cases he : i = x
    · subst i; simp [live,Key]
    · rw [Function.update_of_ne he]
      simpa only [live,Finset.mem_erase,and_iff_right he] using h.labels i hi
  refine ⟨hl,?_⟩
  intro r
  by_cases he : r = D.owner x
  · subst r
    simp only [Blocks.remove,Function.update_self]
    exact rebuild_ok D hl _
  · have hb : bag D (W.erase x) S r = bag D W S r := by
      apply Set.iUnion_congr
      intro i
      apply Set.iUnion_congr
      intro hi
      have hne : i ≠ x := by
        rintro rfl
        exact he ((D.mem _ _).mp hi).2.symm
      simp only [live,Finset.mem_erase,and_iff_right hne]
    rw [hb]
    simp only [Blocks.remove,Function.update_of_ne he]
    exact h.blocks r

theorem Valid.decrease (h : Valid D W S q) {x : I} (hx : x ∈ W) (ha : x ∈ A)
    {s : Set ℝ} {v : Option ℝ} (hv : Key s v) :
    Valid D W (Function.update S x (S x ∪ s)) (decrease D q x v) := by
  let V := Function.update S x (S x ∪ s)
  have hx' : live W V x = live W S x ∪ s := by simp [live,V,hx]
  have he (i : I) (hi : i ≠ x) : live W V i = live W S i := by
    simp only [live,V,Function.update_of_ne hi]
  refine ⟨?_,?_⟩
  · intro i hi
    by_cases hix : i = x
    · subst i
      change Key (live W V x) _
      rw [hx']
      simp only [Blocks.decrease,Function.update_self]
      exact (h.labels _ ha).combine hv
    · change Key (live W V i) _
      rw [he i hix]
      simp only [Blocks.decrease,Function.update_of_ne hix]
      exact h.labels i hi
  · intro r
    by_cases hr : r = D.owner x
    · subst r
      have hmem : x ∈ D.block (D.owner x) := (D.mem _ _).mpr ⟨ha,rfl⟩
      have hb : bag D W V (D.owner x) = bag D W S (D.owner x) ∪ s := by
        ext t
        simp only [bag,Set.mem_iUnion₂,Set.mem_union]
        constructor
        · rintro ⟨i,hi,ht⟩
          by_cases hix : i = x
          · subst i
            rw [hx'] at ht
            exact ht.imp (fun h' => ⟨_,hmem,h'⟩) id
          · exact Or.inl ⟨i,hi,by rwa [he i hix] at ht⟩
        · rintro (⟨i,hi,ht⟩|ht)
          · refine ⟨i,hi,?_⟩
            by_cases hix : i = x
            · subst i; rw [hx']; exact Or.inl ht
            · rwa [he i hix]
          · exact ⟨x,hmem,by rw [hx']; exact Or.inr ht⟩
      change Key (bag D W V _) _
      rw [hb]
      simp only [Blocks.decrease,Function.update_self]
      exact (h.blocks _).combine hv
    · have hb : bag D W V r = bag D W S r := by
        apply Set.iUnion_congr
        intro i
        apply Set.iUnion_congr
        intro hi
        exact he i (by rintro rfl; exact hr ((D.mem _ _).mp hi).2.symm)
      change Key (bag D W V _) _
      rw [hb]
      simp only [Blocks.decrease,Function.update_of_ne hr]
      exact h.blocks _

end Finsler.Regular.Blocks
end
