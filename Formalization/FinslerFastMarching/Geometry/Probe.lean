import Geometry.Integer
import Mathlib.Tactic.LinearCombination

/-! # Adaptive charts by four cardinal probes

A diamond alternative to the enlarged-square criterion.  Testing points
three cell widths from the center along the two coordinate lines contains
the whole triple square in their convex hull.  Convexity along probe lines
will also permit direct counting, without estimating curve perimeters.
-/
namespace Finsler.Geometry.Cube.Adaptive
noncomputable section
open scoped InnerProductSpace
variable {N : ℕ} {F : E → ℝ} {m M : ℝ}
abbrev UnitCell (N : ℕ) := Fin (2*N) × Fin (2*N)
def ctr (l : Fin (2*N)) : ℝ := coord l (1/2)
def step (N : ℕ) : ℝ := 3 / (N:ℝ)
def probe (i : Fin 3) (b : Bool) (x y : ℝ) (ax : Bool) (t : ℝ) : E :=
  if ax then chart i b (x+t) y else chart i b x (y+t)
def Good (F : E → ℝ) (i : Fin 3) (b : Bool) (c : UnitCell N) : Prop :=
  ∀ ax dir, F (probe i b (ctr c.1) (ctr c.2) ax (sign dir * step N)) ≤
    5 * F (chart i b (ctr c.1) (ctr c.2)) / 4

lemma chart_mix (i : Fin 3) (b : Bool) (x y u v a : ℝ) :
    chart i b ((1-a)*x+a*u) ((1-a)*y+a*v) =
      (1-a) • chart i b x y + a • chart i b u v := by
  apply swap_ext i
  intro j
  simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, chart_apply]
  fin_cases j <;> simp ; ring

lemma segment (G : GaugeBounds F m M) {x y : E} {r a : ℝ}
    (hx : F x ≤ r) (hy : F y ≤ r) (ha : 0 ≤ a) (hb : a ≤ 1) :
    F ((1-a) • x + a • y) ≤ r := by
  have hn : 0 ≤ 1-a := sub_nonneg.mpr hb
  apply le_trans (G.sub _ _)
  rw [G.hom _ hn,G.hom _ ha]
  linarith only [mul_le_mul_of_nonneg_left hx hn, mul_le_mul_of_nonneg_left hy ha]

lemma probe_mix (i : Fin 3) (b : Bool) (x y : ℝ) (ax : Bool) (u v a : ℝ) :
    probe i b x y ax ((1-a)*u+a*v) =
      (1-a) • probe i b x y ax u + a • probe i b x y ax v := by
  cases ax <;> simp only [probe, Bool.false_eq_true, if_false, if_true] <;>
    rw [← chart_mix] <;> ring_nf

lemma probe_inner (G : GaugeBounds F m M) {i : Fin 3} {b ax : Bool} {x y a r t : ℝ}
    (h : ∀ dir, F (probe i b x y ax (sign dir * a)) ≤ r)
    (ha : 0 < a) (ht : |t| ≤ a) : F (probe i b x y ax t) ≤ r := by
  let q := (t+a)/(2*a)
  obtain ⟨h1,h2⟩ := abs_le.mp ht
  have hn : 0 ≤ q := div_nonneg (by linarith) (by linarith)
  have he : q ≤ 1 := (div_le_iff₀ (by linarith : 0 < 2*a)).mpr (by linarith)
  have hq := segment G (h false) (h true) hn he
  rw [← probe_mix] at hq
  have et : (1-q) * (sign false * a) + q * (sign true * a) = t := by
    norm_num [sign,q]
    field_simp
    ring
  rwa [et] at hq

lemma probe_box (G : GaugeBounds F m M) {i : Fin 3} {b : Bool}
    {x y u v r a : ℝ} (ha : 0 < a)
    (ht : ∀ ax dir, F (probe i b x y ax (sign dir * a)) ≤ r)
    (hu : |u-x| ≤ a/2) (hv : |v-y| ≤ a/2) :
    F (chart i b u v) ≤ r := by
  have hx := probe_inner G (ht true) ha
    (show |2*(u-x)| ≤ a by rw [abs_mul,abs_of_pos (by norm_num : (0:ℝ) < 2)]; linarith)
  have hy := probe_inner G (ht false) ha
    (show |2*(v-y)| ≤ a by rw [abs_mul,abs_of_pos (by norm_num : (0:ℝ) < 2)]; linarith)
  have hs := segment G hx hy (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num)
  simp only [probe, Bool.false_eq_true, if_false, if_true] at hs
  rw [← chart_mix, show (1-1/2)*(x+2*(u-x))+1/2*x = u by ring,
    show (1-1/2)*y+1/2*(y+2*(v-y)) = v by ring] at hs
  exact hs

lemma chart_reflect (i : Fin 3) (b : Bool) (x y u v : ℝ) :
    (2:ℝ) • chart i b x y - chart i b u v = chart i b (2*x-u) (2*y-v) := by
  apply swap_ext i
  intro j
  simp only [PiLp.sub_apply,PiLp.smul_apply,smul_eq_mul,chart_apply]
  fin_cases j <;> simp ; ring

lemma chart_bary (i : Fin 3) (b : Bool) (x y : Fin 3 → ℝ) {p : Fin 3 → ℝ}
    (hp : Simplex p) :
    bary (fun j => chart i b (x j) (y j)) p = chart i b (bary x p) (bary y p) := by
  have hsum := hp.2
  rw [Fin.sum_univ_three] at hsum
  apply swap_ext i
  intro j
  simp only [bary,Fin.sum_univ_three,PiLp.add_apply,PiLp.smul_apply,smul_eq_mul,chart_apply]
  fin_cases j <;> simp
  linear_combination sign b * hsum

lemma coord_ctr (hN : 0 < N) (l : Fin (2*N)) {u : ℝ} (hu : 0 ≤ u ∧ u ≤ 1) :
    |coord l u - ctr l| ≤ step N/6 := by
  have hn : 0 < (N:ℝ) := by exact_mod_cast hN
  rw [ctr, coord, coord, sub_sub_sub_cancel_right, ← sub_div, add_sub_add_left_eq_sub,
      abs_div, abs_of_pos hn, step, show 3/(N:ℝ)/6 = (1/2)/(N:ℝ) by ring]
  exact div_le_div_of_nonneg_right (abs_le.mpr ⟨by linarith [hu.1],by linarith [hu.2]⟩) hn.le

lemma ctr_lo (G : GaugeBounds F m M) (i : Fin 3) (b : Bool) (x y : ℝ) :
    m ≤ F (chart i b x y) := by
  have h := real_inner_le_norm (normal i b) (chart i b x y)
  rw [normal_unit,normal_chart,one_mul] at h
  exact le_trans (le_mul_of_one_le_right G.positive.le h) (G.lo _)

theorem good_margin (G : GaugeBounds F m M) (hN : 0 < N) {i : Fin 3} {b : Bool}
    {c : UnitCell N} (hg : Good F i b c) (upper : Bool) :
    ChartMargin F (point (N := N) (i,b,c.1,c.2,upper)) (m/4) := by
  intro q hq j
  let x := fun k => coord c.1 (ξ upper k)
  let y := fun k => coord c.2 (υ upper k)
  have hs : 0 < step N := by unfold step; positivity
  have hx : ∀ k, |x k - ctr c.1| ≤ step N/6 :=
    fun k => coord_ctr hN c.1 (corner_unit upper k).1
  have hy : ∀ k, |y k - ctr c.2| ≤ step N/6 :=
    fun k => coord_ctr hN c.2 (corner_unit upper k).2
  have hm {v : Fin 3 → ℝ} {u : ℝ} (hv : ∀ k, |v k - u| ≤ step N/6) :
      |bary v q - u| ≤ step N/6 := by
    simp only [← Real.norm_eq_abs] at hv ⊢
    exact bary_near hq hv
  have hmx := abs_le.mp (hm hx)
  have hmy := abs_le.mp (hm hy)
  have hjx := abs_le.mp (hx j)
  have hjy := abs_le.mp (hy j)
  let z := chart i b (bary x q) (bary y q)
  let a := chart i b (ctr c.1) (ctr c.2)
  have hr : F ((2:ℝ) • a - z) ≤ 5 * F a / 4 := by
    unfold a z
    rw [chart_reflect]
    exact probe_box G hs hg (abs_le.mpr ⟨by linarith,by linarith⟩)
      (abs_le.mpr ⟨by linarith,by linarith⟩)
  have hu : F ((2:ℝ) • z - chart i b (x j) (y j)) ≤ 5 * F a / 4 := by
    unfold a z
    rw [chart_reflect]
    exact probe_box G hs hg (abs_le.mpr ⟨by linarith,by linarith⟩)
      (abs_le.mpr ⟨by linarith,by linarith⟩)
  have hb := G.sub z ((2:ℝ) • a - z)
  rw [add_sub_cancel, G.hom 2 (by norm_num)] at hb
  let r := fun k => chart i b (x k) (y k)
  change m/4 ≤ 2 * F (bary r q) - F ((2:ℝ) • bary r q - chart i b (x j) (y j))
  have he : bary r q = z := chart_bary i b x y hq
  rw [he]
  have hlo : m ≤ F a := ctr_lo G _ _ _ _
  linarith only [hlo,hb,hr,hu]

end
end Finsler.Geometry.Cube.Adaptive
