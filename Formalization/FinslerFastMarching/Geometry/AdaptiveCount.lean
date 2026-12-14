import Geometry.Probe
import StencilCount.Scales

/-! # Linear count for failed dyadic cells by one-dimensional packing -/
namespace Finsler.Geometry.Cube.Adaptive
noncomputable section
open scoped Classical
variable {N J j : ℕ} {F : E → ℝ} {m M : ℝ} {i : Fin 3} {b : Bool}
def center (i : Fin 3) (b : Bool) (c : UnitCell N) := chart i b (ctr c.1) (ctr c.2)
def BadDir (F : E → ℝ) (i : Fin 3) (b : Bool) (c : UnitCell N) (ax dir : Bool) : Prop :=
  5 * F (center i b c) / 4 < F (probe i b (ctr c.1) (ctr c.2) ax (sign dir * step N))

lemma bad_dir {c : UnitCell N} (h : ¬Good F i b c) : ∃ a : Bool × Bool, BadDir F i b c a.1 a.2 := by
  unfold Good at h
  push_neg at h
  obtain ⟨ax,dir,he⟩ := h
  exact ⟨(ax,dir),he⟩

lemma failed_size (G : GaugeBounds F m M) (hN : 0 < N) {c : UnitCell N}
    (h : ¬Good F i b c) : F (center i b c) * N < 24 * M := by
  obtain ⟨⟨ax,dir⟩,hbad⟩ := bad_dir h
  let a := sign dir * step N
  have ha : |a| ≤ step N := by
    rw [show a = sign dir * step N by rfl, abs_mul, sign_abs, one_mul,
      abs_of_pos (by unfold step; positivity : 0 < step N)]
  have hs : 0 ≤ step N := by unfold step; positivity
  have he : ‖probe i b (ctr c.1) (ctr c.2) ax a - center i b c‖ ≤ Real.sqrt 3 * step N := by
    unfold center probe
    cases ax <;> simp only [Bool.false_eq_true,if_false,if_true] <;>
      apply chart_dist hs <;> simp [ha,hs]
  have hu := G.shift (probe i b (ctr c.1) (ctr c.2) ax a) (center i b c)
  have hsq : Real.sqrt 3 ≤ 2 := Real.sqrt_le_iff.mpr (by norm_num)
  have he' := le_trans he (mul_le_mul_of_nonneg_right hsq hs)
  change 5 * F (center i b c) / 4 < F (probe i b (ctr c.1) (ctr c.2) ax a) at hbad
  have hle : F (center i b c) < 8 * M * step N := by
    linarith only [hbad,hu,mul_le_mul_of_nonneg_left he' G.upper_pos.le]
  rw [step, ← mul_div_assoc] at hle
  convert (lt_div_iff₀ (by positivity : 0 < (N:ℝ))).mp hle using 1
  ring

lemma fine_good (G : GaugeBounds F m M) (hN : 0 < N) (h : 24*M ≤ m*N)
    (i : Fin 3) (b : Bool) (c : UnitCell N) : Good F i b c := by
  by_contra hb
  have he := failed_size G hN hb
  have hlo : m ≤ F (center i b c) := ctr_lo G _ _ _ _
  exact (not_lt.mpr (le_trans h (mul_le_mul_of_nonneg_right hlo (Nat.cast_nonneg N)))) he

lemma bin {L : ℕ} {a : ℝ} (hm : 0 < m) (hlo : m ≤ a) (hhi : a < m * 2^L) :
    ∃ r : Fin (4*L), m * (5/4:ℝ)^r.val ≤ a ∧ a < m * (5/4:ℝ)^(r.val+1) := by
  obtain ⟨r,hl,hu⟩ := exists_nat_pow_near ((one_le_div hm).mpr hlo) (by norm_num : (1:ℝ) < 5/4)
  have he : m * (5/4:ℝ)^r ≤ a := by rw [mul_comm]; exact (le_div_iff₀ hm).mp hl
  have hlt : r < 4*L := by
    by_contra! hg
    have hpow : (2:ℝ)^L ≤ (5/4:ℝ)^r := by
      apply le_trans _ (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 5/4) hg)
      rw [pow_mul]
      exact pow_le_pow_left₀ (by norm_num) (by norm_num) _
    exact (not_lt.mpr (le_trans (mul_le_mul_of_nonneg_left hpow hm.le) he)) hhi
  refine ⟨⟨r,hlt⟩,he,?_⟩
  rw [mul_comm m]
  exact (div_lt_iff₀ hm).mp hu

def along (ax : Bool) (c : UnitCell N) : Fin (2*N) := if ax then c.1 else c.2
def row (ax : Bool) (c : UnitCell N) : Fin (2*N) := if ax then c.2 else c.1

/-- A probe lies on a segment to any center at least three positions forward. -/
lemma segment_probe {ax dir : Bool} {c c' : UnitCell N} (_hN : 0 < N)
    (hrow : row ax c = row ax c')
    (hd : 3 ≤ sign dir * ((along ax c').val - ((along ax c).val:ℝ))) :
    ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧
      probe i b (ctr c.1) (ctr c.2) ax (sign dir * step N) =
        (1-t) • center i b c + t • center i b c' := by
  let a := (along ax c').val - ((along ax c).val:ℝ)
  let t : ℝ := 3 / (sign dir * a)
  have ha : 0 < sign dir * a := lt_of_lt_of_le (by norm_num) hd
  have ht : t * a = sign dir * 3 := by
    have he : t * (sign dir * a) = 3 := div_mul_cancel₀ _ ha.ne'
    calc
      _ = (sign dir * sign dir) * (t*a) := by rw [sign_sq, one_mul]
      _ = sign dir * (t * (sign dir * a)) := by ring
      _ = _ := by rw [he]
  have he : ctr (along ax c) + sign dir * step N =
      (1-t)*ctr (along ax c) + t*ctr (along ax c') := by
    unfold a at ht
    unfold ctr coord step
    linear_combination -((N:ℝ)⁻¹) * ht
  refine ⟨t, div_nonneg (by norm_num) ha.le, (div_le_iff₀ ha).mpr (by rw [one_mul]; exact hd), ?_⟩
  unfold center
  rw [← chart_mix]
  cases ax <;> simp only [row,along,probe,Bool.false_eq_true,if_false,if_true] at hrow he ⊢
  · rw [he,hrow, show (1-t)*ctr c'.1 + t*ctr c'.1 = ctr c'.1 by ring]
  · rw [he,hrow, show (1-t)*ctr c'.2 + t*ctr c'.2 = ctr c'.2 by ring]

lemma separate {ax dir : Bool} {c c' : UnitCell N} (G : GaugeBounds F m M) (hN : 0 < N)
    (hbad : BadDir F i b c ax dir) (hrow : row ax c = row ax c')
    (hd : 3 ≤ sign dir * ((along ax c').val - ((along ax c).val:ℝ))) :
    5 * F (center i b c) / 4 < F (center i b c') := by
  by_contra! h
  obtain ⟨t,ht,ht',he⟩ := segment_probe (i := i) (b := b) hN hrow hd
  unfold BadDir at hbad
  rw [he] at hbad
  have hlo : m ≤ F (center i b c) := ctr_lo G _ _ _ _
  exact (not_lt.mpr (segment G (by linarith [G.positive]) h ht ht')) hbad

def fails (F : E → ℝ) (i : Fin 3) (b : Bool) (N : ℕ) :=
  (Finset.univ : Finset (UnitCell N)).filter (fun c => ¬Good F i b c)

theorem failed_count (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    (hj : j ≤ J) (i : Fin 3) (b : Bool) :
    (fails F i b (2^j)).card ≤ 96 * 2^j * (J-j) := by
  let C := fails F i b (2^j)
  have hbad (c : C) : ¬Good F i b c.val := (Finset.mem_filter.mp c.property).2
  choose a ha using fun c : C => bad_dir (hbad c)
  have hheight (c : C) : F (center i b c.val) < m * 2^(J-j) := by
    have he := failed_size G (by positivity) (hbad c)
    push_cast at he
    apply lt_of_mul_lt_mul_right _ (by positivity : 0 ≤ (2:ℝ)^j)
    rw [mul_assoc m, pow_sub_mul_pow _ hj]
    exact lt_of_lt_of_le he hJ
  choose r hr using fun c : C => bin G.positive (ctr_lo G _ _ _ _) (hheight c)
  let K := (Bool × Bool) × Fin (2*2^j) × Fin 3 × Fin (4*(J-j))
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

end
end Finsler.Geometry.Cube.Adaptive
