import RegularImprove.SharpPriority

/-!
# A list of reverse face notifications suffices

No scan over blocks or sites is used for a decrease. The actual fold
uses only the supplied work list and one face key per entry; the expanded
sets of attainable values below are used exclusively in the proof.
-/
noncomputable section
namespace Finsler.Regular.Blocks
open Finsler.RegularError Triangles
open scoped Classical
variable {I J : Type*} [DecidableEq I] {A W : Finset I} {k : ℕ}
  {D : Layout A k} {S : I → Set ℝ} {q : Table I k}

def empty (I : Type*) (k : ℕ) : Table I k := ⟨fun _ => none,fun _ => none⟩

theorem empty_valid (D : Layout A k) (W : Finset I) :
    Valid D W (fun _ => ∅) (empty I k) := by
  constructor
  · intro i _; simp [empty,Key,live]
  · intro r; simp [empty,Key,bag,live]

theorem Valid.transfer (h : Valid D W S q) {S' : I → Set ℝ} (he : ∀ i ∈ W, S i = S' i) :
    Valid D W S' q := by
  have heq : live W S = live W S' := by
    funext i
    by_cases hi : i ∈ W
    · simp only [live,if_pos hi,he i hi]
    · simp only [live,if_neg hi]
  constructor
  · intro i hi; rw [← heq]; exact h.labels _ hi
  · intro r; unfold bag; rw [← heq]; exact h.blocks _

def feed (D : Layout A k) (W : Finset I) (l : List (I × J)) (v : I × J → Option ℝ)
    (q : Table I k) : Table I k :=
  l.foldr (fun e a => if e.1 ∈ W then decrease D a e.1 (v e) else a) q

def expanded (S : I → Set ℝ) (l : List (I × J)) (s : I × J → Set ℝ) (i : I) :=
  S i ∪ {t | ∃ f, (i,f) ∈ l ∧ t ∈ s (i,f)}

theorem feed_ok (h : Valid D W S q) (hW : W ⊆ A)
    (l : List (I × J)) (s : I × J → Set ℝ) (v : I × J → Option ℝ)
    (hv : ∀ e ∈ l, Key (s e) (v e)) :
    Valid D W (expanded S l s) (feed D W l v q) := by
  induction l with
  | nil =>
    simp only [feed,List.foldr_nil]
    exact h.transfer (by intro i _; simp [expanded])
  | cons e l ih =>
    have htail := ih (fun e he => hv e (List.mem_cons_of_mem _ he))
    have hother (i : I) (hi : i ≠ e.1) : expanded S l s i = expanded S (e :: l) s i := by
      have hne (f : J) : (i,f) ≠ e := fun he => hi (congrArg Prod.fst he)
      simp only [expanded,List.mem_cons, hne, false_or]
    rw [feed,List.foldr_cons]
    by_cases hx : e.1 ∈ W
    · rw [if_pos hx]
      apply (htail.decrease hx (hW hx) (hv e (List.mem_cons_self ..))).transfer
      intro i _
      by_cases hi : i = e.1
      · subst i
        rw [Function.update_self]
        ext t
        simp only [expanded,Set.mem_union,Set.mem_setOf_eq,List.mem_cons]
        constructor
        · rintro ((h'|⟨f,hf,ht⟩)|hv')
          · exact Or.inl h'
          · exact Or.inr ⟨f,Or.inr hf,ht⟩
          · exact Or.inr ⟨e.2,Or.inl rfl,hv'⟩
        · rintro (h'|⟨f,(hf|hf),ht⟩)
          · exact Or.inl (Or.inl h')
          · rw [hf] at ht; exact Or.inr ht
          · exact Or.inl (Or.inr ⟨f,hf,ht⟩)
      · rw [Function.update_of_ne hi]; exact hother i hi
    · rw [if_neg hx]
      exact htail.transfer (fun i hi => hother _ (by rintro rfl; exact hx hi))

/-- Generate once from the supplied face lists, or use the reverse
incidence list for one accepted site. -/
def batch (A : Finset I) (faces : I → Finset J) :=
  A.biUnion (fun i => (faces i).image (Prod.mk i))

theorem mem_batch {faces : I → Finset J} {i : I} {f : J} :
    (i,f) ∈ batch A faces ↔ i ∈ A ∧ f ∈ faces i := by
  simp [batch]

theorem batch_card (A : Finset I) (faces : I → Finset J) :
    (batch A faces).card ≤ ∑ i ∈ A, (faces i).card := by
  apply le_trans Finset.card_biUnion_le
  exact Finset.sum_le_sum (fun i _ => Finset.card_image_le)

theorem expanded_batch {i : I} (hi : i ∈ A) (faces : I → Finset J) (s : I × J → Set ℝ) :
    expanded S (batch A faces).toList s i = S i ∪ ⋃ f ∈ faces i, s (i,f) := by
  ext t
  simp [expanded,batch,hi]

end Finsler.Regular.Blocks
end
