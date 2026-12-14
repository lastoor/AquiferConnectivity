import RegularImprove.SharpBatch

/-!
# Initial and incremental block updates for actual triangular actions

The work-list specifications are the face list and the reverse incidence
list; constructing those lists is not charged as a marching operation.
The only numerical oracle in a feed is an exact minimum on the currently
accepted part of one face, returned as none if empty or above the cap.
-/
noncomputable section
namespace Finsler.Regular.Blocks
open Finsler.RegularError Triangles
open scoped Classical
variable {I J R : Type*} [DecidableEq I] [Fintype I] {A W : Finset I} {k : ℕ}
  {Ω : Domain} {G : Grid Ω I (FaceAction J)} {Q : Gauge Ω}
  {rank : ℝ → R} (T : Triangles G Q)
  {D : Layout (march G Q rank).interior k} {q : Table I k}
  {x : I} {g : I → ℝ} {cap : ℝ}

def charges (G : Grid Ω I (FaceAction J)) (Q : Gauge Ω)
    (W : Finset I) (g : I → ℝ) (cap : ℝ) (e : I × J) :=
  cache (G := G) (Q := Q) W g e.1 e.2 ∩ Set.Iic cap

def oracle (W : Finset I) (g : I → ℝ) (cap : ℝ) (e : I × J) : Option ℝ :=
  if h : G.active e.1 ∧ e.2 ∈ T.faces e.1 then
    Classical.choose (T.face_key h.1 h.2 W g cap) else none

omit [Fintype I] [DecidableEq I] in
theorem oracle_ok {i : I} {f : J} (hi : G.active i) (hf : f ∈ T.faces i) :
    Key (charges G Q W g cap (i,f)) (oracle T W g cap (i,f)) := by
  rw [oracle,dif_pos (show G.active (i,f).1 ∧ (i,f).2 ∈ T.faces (i,f).1 from ⟨hi,hf⟩)]
  exact Classical.choose_spec (T.face_key hi hf W g cap)

def start (D : Layout (march G Q rank).interior k) (g : I → ℝ) (cap : ℝ) : Table I k :=
  let A := (march G Q rank).interior
  feed D A (batch A T.faces).toList (oracle T A g cap) (empty I k)

def advance (D : Layout (march G Q rank).interior k) (W : Finset I)
    (g : I → ℝ) (cap : ℝ) (q : Table I k) (x : I) (t : ℝ) : Table I k :=
  let l := batch (march G Q rank).interior (fun i => T.touched i x)
  feed D (W.erase x) l.toList
    (oracle T (W.erase x) (Function.update g x t) cap) (remove D q x)

omit [Fintype I] in
theorem first_size (A : Finset I) : (batch A T.faces).toList.length ≤ T.faceCount A := by
  rw [Finset.length_toList]
  exact batch_card _ _

omit [Fintype I] in
theorem reverse_size (A : Finset I) (x : I) :
    (batch A (fun i => T.touched i x)).toList.length ≤ T.visits A x := by
  rw [Finset.length_toList]
  apply (batch_card _ _).trans
  unfold touched visits
  simp only [Finset.sum_boole,Nat.cast_id]
  exact le_rfl

omit [DecidableEq I] in
theorem all_charges {i : I} (hi : G.active i) :
    (⋃ f ∈ T.faces i, charges G Q W g cap (i,f)) = costs G Q W g cap i := by
  ext t
  simp only [Set.mem_iUnion₂,charges,Set.mem_inter_iff,costs]
  constructor
  · rintro ⟨f,hf,⟨p,hp,he⟩,ht⟩
    exact ⟨⟨(f,p),(T.enabled_iff hi _ _).mpr ⟨hf,hp⟩,he⟩,ht⟩
  · rintro ⟨⟨⟨f,p⟩,ha,he⟩,ht⟩
    obtain ⟨hf,hp⟩ := (T.enabled_iff hi _ _).mp ha
    exact ⟨f,hf,⟨p,hp,he⟩,ht⟩

theorem start_valid (D : Layout (march G Q rank).interior k) (g : I → ℝ) (cap : ℝ) :
    Valid D (march G Q rank).interior (costs G Q (march G Q rank).interior g cap)
      (start T D g cap) := by
  let A := (march G Q rank).interior
  let s := charges G Q A g cap
  have hh (e : I × J) (he : e ∈ (batch A T.faces).toList) :
      Key (s e) (oracle T A g cap e) := by
    obtain ⟨i,f⟩ := e
    obtain ⟨hi,hf⟩ := mem_batch.mp (Finset.mem_toList.mp he)
    exact oracle_ok T (mem_interior.mp hi) hf
  apply (feed_ok (empty_valid D A) (Finset.Subset.refl _) _ s _ hh).transfer
  intro i hi
  rw [expanded_batch hi, Set.empty_union]
  exact all_charges T (mem_interior.mp hi)

theorem advance_valid (hW : W ⊆ (march G Q rank).interior) (hx : x ∈ W) (t : ℝ)
    (h : Valid D W (costs G Q W g cap) q) :
    Valid D (W.erase x) (costs G Q (W.erase x) (Function.update g x t) cap)
      (advance T D W g cap q x t) := by
  let A := (march G Q rank).interior
  let U := W.erase x
  let g' := Function.update g x t
  let s := charges G Q U g' cap
  let faces := fun i => T.touched i x
  have hh (e : I × J) (he : e ∈ (batch A faces).toList) :
      Key (s e) (oracle T U g' cap e) := by
    obtain ⟨i,f⟩ := e
    obtain ⟨hi,hf⟩ := mem_batch.mp (Finset.mem_toList.mp he)
    exact oracle_ok T (mem_interior.mp hi) (Finset.mem_filter.mp hf).1
  have hu : U ⊆ A := Finset.Subset.trans (Finset.erase_subset x W) hW
  apply (feed_ok (h.remove x) hu _ s _ hh).transfer
  intro i hi
  have hai : G.active i := mem_interior.mp (hu hi)
  rw [expanded_batch (hu hi)]
  unfold costs
  rw [T.costs_change hai hx t,Set.union_inter_distrib_right]
  simp only [s,charges,faces,U,g',Set.iUnion_inter]

end Finsler.Regular.Blocks
end
