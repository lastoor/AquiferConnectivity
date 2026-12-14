import Geometry.AdaptiveCount

/-! # A finite multiscale cover

Include the four level-0 squares and the four children of each failed
square; retain the certified members.  Overlap is harmless. This definition
is for an existence/count theorem, not an implementation that visits only
the records used in the proof.
-/
namespace Finsler.Geometry.Cube.Adaptive
noncomputable section
open scoped Classical
variable {J j : ℕ} {F : E → ℝ} {m M : ℝ} {i : Fin 3} {b : Bool}

abbrev Cell := Σ j : ℕ, UnitCell (2^j)
abbrev Digit := Fin 2
def down (l : Fin (2*2^j)) (r : Digit) : Fin (2*2^(j+1)) :=
  ⟨2*l.val+r.val, by have h := l.isLt; have hr := r.isLt; rw [pow_succ]; omega⟩
def subcell (c : UnitCell (2^j)) (r : Digit × Digit) : UnitCell (2^(j+1)) :=
  (down c.1 r.1, down c.2 r.2)
def base : Finset Cell :=
  (Finset.univ : Finset (UnitCell (2^0))).image (fun c => ⟨0,c⟩)
def family (j : ℕ) (c : UnitCell (2^j)) : Finset Cell :=
  (Finset.univ : Finset (Digit × Digit)).image (fun r => ⟨j+1,subcell c r⟩)
def pool (F : E → ℝ) (i : Fin 3) (b : Bool) (J : ℕ) : Finset Cell :=
  base ∪ (Finset.range J).biUnion (fun j => (fails F i b (2^j)).biUnion (family j))
def keep (F : E → ℝ) (i : Fin 3) (b : Bool) (J : ℕ) : Finset Cell :=
  (pool F i b J).filter (fun a => Good F i b a.2)

lemma base_mem (F : E → ℝ) (i : Fin 3) (b : Bool) (J : ℕ) (c : UnitCell (2^0)) :
    (⟨0,c⟩ : Cell) ∈ pool F i b J :=
  Finset.mem_union_left _ (Finset.mem_image.mpr ⟨c,Finset.mem_univ _,rfl⟩)

lemma subcell_mem {c : UnitCell (2^j)} (hj : j < J) (hf : ¬Good F i b c)
    (r : Digit × Digit) : (⟨j+1,subcell c r⟩ : Cell) ∈ pool F i b J :=
  Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨j,Finset.mem_range.mpr hj,
    Finset.mem_biUnion.mpr ⟨c,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hf⟩,
      Finset.mem_image.mpr ⟨r,Finset.mem_univ _,rfl⟩⟩⟩)

lemma level_le {a : Cell} (ha : a ∈ pool F i b J) : a.1 ≤ J := by
  rcases Finset.mem_union.mp ha with h|h
  · obtain ⟨c,_,rfl⟩ := Finset.mem_image.mp h
    exact Nat.zero_le _
  · obtain ⟨k,hk,hc⟩ := Finset.mem_biUnion.mp h
    obtain ⟨c,_,hr⟩ := Finset.mem_biUnion.mp hc
    obtain ⟨r,_,rfl⟩ := Finset.mem_image.mp hr
    exact Finset.mem_range.mp hk

theorem pool_count (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    (i : Fin 3) (b : Bool) : (pool F i b J).card ≤ 1156 * 2^J := by
  have hbase : base.card ≤ 4 :=
    le_trans Finset.card_image_le (by simp [UnitCell,Fintype.card_prod])
  have hfamily (k : ℕ) (c : UnitCell (2^k)) : (family k c).card ≤ 4 :=
    le_trans Finset.card_image_le (by simp [Digit,Fintype.card_prod])
  have hlevel (k : ℕ) (hk : k ∈ Finset.range J) :
      ((fails F i b (2^k)).biUnion (family k)).card ≤ 384*(2^k*(1+J-k)) := by
    apply le_trans Finset.card_biUnion_le
    apply le_trans (Finset.sum_le_sum (fun c _ => hfamily k c))
    rw [Finset.sum_const,smul_eq_mul]
    have hle := failed_count G hJ (Finset.mem_range.mp hk).le i b
    have hn : J-k ≤ 1+J-k := by omega
    calc
      _ ≤ 96 * 2^k * (J-k) * 4 := Nat.mul_le_mul_right _ hle
      _ ≤ 96 * 2^k * (1+J-k) * 4 :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hn)
      _ = _ := by ring
  unfold pool
  apply le_trans (Finset.card_union_le _ _)
  apply le_trans (Nat.add_le_add hbase (le_trans Finset.card_biUnion_le
    (Finset.sum_le_sum hlevel)))
  rw [← Finset.mul_sum]
  have hsum := Finsler.StencilCount.dyadic_sum J
  have hpos : 0 < 2^J := by positivity
  omega

theorem keep_count (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    (i : Fin 3) (b : Bool) : (keep F i b J).card ≤ 1156 * 2^J :=
  le_trans (Finset.card_filter_le _ _) (pool_count G hJ i b)

def Contains {N : ℕ} (c : UnitCell N) (x y : ℝ) : Prop :=
  ∃ (u v : ℝ), (0 ≤ u ∧ u ≤ 1) ∧ (0 ≤ v ∧ v ≤ 1) ∧ coord c.1 u = x ∧ coord c.2 v = y

lemma descend (l : Fin (2*2^j)) {u : ℝ} (hu : 0 ≤ u ∧ u ≤ 1) :
    ∃ (r : Digit) (v : ℝ), (0 ≤ v ∧ v ≤ 1) ∧ coord (down l r) v = coord l u := by
  have split : ∃ r : Digit, 0 ≤ 2*u - r.val ∧ 2*u - r.val ≤ 1 := by
    rcases le_total (2*u) 1 with h|h
    · exact ⟨0, by norm_num; linarith [hu.1], by norm_num; linarith⟩
    · exact ⟨1, by norm_num; linarith, by norm_num; linarith [hu.2]⟩
  obtain ⟨r,hr⟩ := split
  refine ⟨r, 2*u-r.val,hr,?_⟩
  simp only [coord,down,pow_succ]
  push_cast
  ring

lemma contained_child (c : UnitCell (2^j)) {x y : ℝ} (hc : Contains c x y) :
    ∃ r, Contains (subcell c r) x y := by
  obtain ⟨u,v,hu,hv,rfl,rfl⟩ := hc
  obtain ⟨a,u',hu',e⟩ := descend c.1 hu
  obtain ⟨b',v',hv',e'⟩ := descend c.2 hv
  exact ⟨(a,b'),u',v',hu',hv',e,e'⟩

/-- Every chart point has a retained square; the proof follows one
descendant chain until a passing cell is reached. -/
theorem keep_cover (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    (i : Fin 3) (b : Bool) {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    ∃ a ∈ keep F i b J, Contains a.2 x y := by
  by_contra! h
  have hstep (j : ℕ) (hj : j ≤ J) :
      ∃ c : UnitCell (2^j), (⟨j,c⟩ : Cell) ∈ pool F i b J ∧ Contains c x y := by
    induction j with
    | zero =>
      obtain ⟨l,u,hu,ex⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hx
      obtain ⟨k,v,hv,ey⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hy
      exact ⟨(l,k),base_mem F i b J _,u,v,hu,hv,ex,ey⟩
    | succ j ih =>
      obtain ⟨c,hm,hc⟩ := ih (by omega)
      have hf : ¬Good F i b c := fun hg => h ⟨j,c⟩ (Finset.mem_filter.mpr ⟨hm,hg⟩) hc
      obtain ⟨r,hr⟩ := contained_child c hc
      exact ⟨subcell c r,subcell_mem hj hf r,hr⟩
  obtain ⟨c,hm,hc⟩ := hstep J le_rfl
  have hh : 24*M ≤ m*((2^J:ℕ):ℝ) := by push_cast; exact hJ
  exact h ⟨J,c⟩ (Finset.mem_filter.mpr ⟨hm,fine_good G (by positivity) hh i b c⟩) hc

end
end Finsler.Geometry.Cube.Adaptive
