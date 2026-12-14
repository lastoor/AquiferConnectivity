import RegularImprove.SharpStop

/-! # Counting cells that actually fail both cheap stopping tests

Failures still imply rejection by the old four-probe rule, hence the same
one-dimensional packing argument applies. The center threshold supplies
a cutoff at less than 3κ and bounds the number of occupied cost bins.
The independent quadratic count adds the entire tree through this depth;
it does not require the absence of overlaps.
-/
noncomputable section
namespace Finsler.Regular.Hybrid
open Finsler.Geometry Finsler.Geometry.Cube Finsler.Geometry.Cube.Adaptive
open scoped Classical InnerProductSpace
variable {N J j : ℕ} {F : E → ℝ} {m M : ℝ} {i : Fin 3} {b : Bool}

def rejects (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (N : ℕ) :=
  (Finset.univ : Finset (UnitCell N)).filter (fun c => ¬ Pass F m M i b c)

theorem rejected_count (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (hj : j ≤ J) (i : Fin 3) (b : Bool) :
    (rejects F m M i b (2^j)).card ≤ 96 * 2^j * (1+J-j) := by
  let C := rejects F m M i b (2^j)
  have hfail (c : C) : ¬ Pass F m M i b c.val := (Finset.mem_filter.mp c.property).2
  have hbad (c : C) : ¬ Good F i b c.val := fun h => hfail c (Or.inl h)
  choose a ha using fun c : C => bad_dir (hbad c)
  have hheight (c : C) : F (center i b c.val) < m * 2^(1+J-j) := by
    have he : F (center i b c.val) * ((2^j:ℕ):ℝ) < 9*M/4 :=
      lt_of_not_ge (fun h => hfail c (Or.inr (Or.inl h)))
    push_cast at he
    apply lt_of_mul_lt_mul_right _ (by positivity : 0 ≤ (2:ℝ)^j)
    rw [mul_assoc m, pow_sub_mul_pow _ (by omega : j ≤ 1+J),pow_add,pow_one]
    linarith only [he,hJ,G.upper_pos]
  choose r hr using fun c : C => bin G.positive (ctr_lo G _ _ _ _) (hheight c)
  let K := (Bool × Bool) × Fin (2*2^j) × Fin 3 × Fin (4*(1+J-j))
  let key : C → K := fun c => (a c, row (a c).1 c.val,
    ⟨(along (a c).1 c.val).val%3, Nat.mod_lt _ (by decide)⟩,r c)
  have hinj : Function.Injective key := by
    intro c d he
    have ea : a c = a d := congrArg Prod.fst he
    have erow : row (a c).1 c.val = row (a d).1 d.val := congrArg (fun z => z.2.1) he
    have em : (along (a c).1 c.val).val%3 = (along (a d).1 d.val).val%3 :=
      congrArg (fun z => z.2.2.1.val) he
    have er : r c = r d := congrArg (fun z => z.2.2.2) he
    have hc := ha c
    have hrc := hr c
    rw [ea] at hc erow em
    rw [er] at hrc
    have hcd : ¬3 ≤ sign (a d).2 * ((along (a d).1 d.val).val - ((along (a d).1 c.val).val:ℝ)) := by
      intro hd
      have h := separate G (by positivity) hc erow hd
      unfold center at h
      have hrd := (hr d).2
      rw [pow_succ] at hrd
      linarith only [h,hrd,hrc.1]
    have hdc : ¬3 ≤ sign (a d).2 * ((along (a d).1 c.val).val - ((along (a d).1 d.val).val:ℝ)) := by
      intro hd
      have h := separate G (by positivity) (ha d) erow.symm hd
      unfold center at h
      rw [pow_succ] at hrc
      linarith only [h,hrc.2,(hr d).1]
    have eal : along (a d).1 c.val = along (a d).1 d.val := by
      apply Fin.ext
      let x := (along (a d).1 c.val).val
      let y := (along (a d).1 d.val).val
      change ¬3 ≤ sign (a d).2 * ((y:ℝ) - x) at hcd
      change ¬3 ≤ sign (a d).2 * ((x:ℝ) - y) at hdc
      change x%3 = y%3 at em
      change x = y
      have hx : ¬ x+3 ≤ y := by
        intro hh
        have hh' : (x:ℝ)+3 ≤ y := by exact_mod_cast hh
        cases et : (a d).2 <;> simp [sign,et] at hcd hdc <;> linarith
      have hy : ¬ y+3 ≤ x := by
        intro hh
        have hh' : (y:ℝ)+3 ≤ x := by exact_mod_cast hh
        cases et : (a d).2 <;> simp [sign,et] at hcd hdc <;> linarith
      omega
    apply Subtype.ext
    cases et : (a d).1 <;> simp [row,along,et] at eal erow
    · exact Prod.ext erow eal
    · exact Prod.ext eal erow
  have hle := Fintype.card_le_of_injective key hinj
  rw [Fintype.card_coe] at hle
  apply le_trans hle
  simp [K,Fintype.card_prod]
  exact le_of_eq (by ring)


def frontier (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (J : ℕ) : Finset Cell :=
  base ∪ (Finset.range J).biUnion (fun j => (rejects F m M i b (2^j)).biUnion (family j))

def leaves (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (J : ℕ) : Finset Cell :=
  (frontier F m M i b J).filter (fun a => Pass F m M i b a.2)

lemma root_mem (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (J : ℕ) (c : UnitCell (2^0)) :
    (⟨0,c⟩ : Cell) ∈ frontier F m M i b J :=
  Finset.mem_union_left _ (Finset.mem_image.mpr ⟨c,Finset.mem_univ _,rfl⟩)

lemma child_mem {c : UnitCell (2^j)} (hj : j < J) (hf : ¬Pass F m M i b c)
    (r : Digit × Digit) : (⟨j+1,subcell c r⟩ : Cell) ∈ frontier F m M i b J :=
  Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨j,Finset.mem_range.mpr hj,
    Finset.mem_biUnion.mpr ⟨c,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hf⟩,
      Finset.mem_image.mpr ⟨r,Finset.mem_univ _,rfl⟩⟩⟩)

lemma depth_le {a : Cell} (ha : a ∈ frontier F m M i b J) : a.1 ≤ J := by
  rcases Finset.mem_union.mp ha with h|h
  · obtain ⟨c,_,rfl⟩ := Finset.mem_image.mp h
    exact Nat.zero_le _
  · obtain ⟨k,hk,hc⟩ := Finset.mem_biUnion.mp h
    obtain ⟨c,_,hr⟩ := Finset.mem_biUnion.mp hc
    obtain ⟨r,_,rfl⟩ := Finset.mem_image.mp hr
    exact Finset.mem_range.mp hk

theorem frontier_count (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (i : Fin 3) (b : Bool) : (frontier F m M i b J).card ≤ 1156 * 2^J := by
  have hbase : base.card ≤ 4 :=
    le_trans Finset.card_image_le (by simp [UnitCell,Fintype.card_prod])
  have hfamily (k : ℕ) (c : UnitCell (2^k)) : (family k c).card ≤ 4 :=
    le_trans Finset.card_image_le (by simp [Digit,Fintype.card_prod])
  have hlevel (k : ℕ) (hk : k ∈ Finset.range J) :
      ((rejects F m M i b (2^k)).biUnion (family k)).card ≤ 384*(2^k*(1+J-k)) := by
    apply le_trans Finset.card_biUnion_le
    apply le_trans (Finset.sum_le_sum (fun c _ => hfamily k c))
    rw [Finset.sum_const,smul_eq_mul]
    have hle := rejected_count G hJ (Finset.mem_range.mp hk).le i b
    exact (Nat.mul_le_mul_right 4 hle).trans (le_of_eq (by ring))
  unfold frontier
  apply le_trans (Finset.card_union_le _ _)
  apply le_trans (Nat.add_le_add hbase (le_trans Finset.card_biUnion_le
    (Finset.sum_le_sum hlevel)))
  rw [← Finset.mul_sum]
  have hsum := Finsler.StencilCount.dyadic_sum J
  have hpos : 0 < 2^J := by positivity
  omega

theorem leaves_count (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (i : Fin 3) (b : Bool) : (leaves F m M i b J).card ≤ 1156 * 2^J :=
  le_trans (Finset.card_filter_le _ _) (frontier_count G hJ i b)

theorem frontier_size (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (J : ℕ) :
    3 * (frontier F m M i b J).card ≤ 16 * (2^J)^2 := by
  have hbase : base.card ≤ 4 :=
    le_trans Finset.card_image_le (by simp [UnitCell,Fintype.card_prod])
  have hf (k : ℕ) (c : UnitCell (2^k)) : (family k c).card ≤ 4 :=
    le_trans Finset.card_image_le (by simp [Digit,Fintype.card_prod])
  have hl (k : ℕ) (_ : k ∈ Finset.range J) :
      ((rejects F m M i b (2^k)).biUnion (family k)).card ≤ 16*(2^k)^2 := by
    apply le_trans Finset.card_biUnion_le
    apply le_trans (Finset.sum_le_sum (fun c _ => hf k c))
    rw [Finset.sum_const,smul_eq_mul]
    have hc : (rejects F m M i b (2^k)).card ≤ 2*2^k * (2*2^k) :=
      Finset.card_filter_le _ _ |>.trans (by simp [UnitCell,Fintype.card_prod])
    exact (Nat.mul_le_mul_right 4 hc).trans (le_of_eq (by ring))
  have hx (n : ℕ) : 3 * (4 + ∑ k ∈ Finset.range n, 16*(2^k)^2) + 4 = 16 * (2^n)^2 := by
    induction n with
    | zero => norm_num
    | succ n ih =>
      rw [Finset.sum_range_succ,pow_succ (2:ℕ) n]
      rw [show 3 * (4 + ((∑ k ∈ Finset.range n, 16*(2^k)^2) + 16*(2^n)^2)) + 4 =
            3 * (4 + ∑ k ∈ Finset.range n, 16*(2^k)^2) + 4 + 3 * (16*(2^n)^2) by ring,ih]
      ring
  apply le_trans (Nat.mul_le_mul_left _ (le_trans (Finset.card_union_le _ _)
    (Nat.add_le_add hbase (le_trans Finset.card_biUnion_le (Finset.sum_le_sum hl)))))
  rw [← hx J]
  omega

/-- Every chart point has a retained square; the proof follows one
descendant chain until a passing cell is reached. -/
theorem leaf_cover (F : E → ℝ) (hJ : 3*M/2 ≤ m*2^J)
    (i : Fin 3) (b : Bool) {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    ∃ a ∈ leaves F m M i b J, Contains a.2 x y := by
  by_contra! h
  have hstep (j : ℕ) (hj : j ≤ J) :
      ∃ c : UnitCell (2^j), (⟨j,c⟩ : Cell) ∈ frontier F m M i b J ∧ Contains c x y := by
    induction j with
    | zero =>
      obtain ⟨l,u,hu,ex⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hx
      obtain ⟨k,v,hv,ey⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hy
      exact ⟨(l,k),root_mem F m M i b J _,u,v,hu,hv,ex,ey⟩
    | succ j ih =>
      obtain ⟨c,hm,hc⟩ := ih (by omega)
      have hf : ¬Pass F m M i b c := fun hg => h ⟨j,c⟩ (Finset.mem_filter.mpr ⟨hm,hg⟩) hc
      obtain ⟨r,hr⟩ := contained_child c hc
      exact ⟨subcell c r,child_mem hj hf r,hr⟩
  obtain ⟨c,hm,hc⟩ := hstep J le_rfl
  have hh : 3*M/2 ≤ m*((2^J:ℕ):ℝ) := by push_cast; exact hJ
  exact h ⟨J,c⟩ (Finset.mem_filter.mpr ⟨hm,Or.inr (Or.inr hh)⟩) hc

end Finsler.Regular.Hybrid
end
