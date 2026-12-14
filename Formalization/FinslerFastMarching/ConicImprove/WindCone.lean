import ConicImprove.Wind
import Mathlib.Tactic.LinearCombination

/-!
# The physical cone is derived from a navigation ball

At progress `s ≥ 0`, the longitudinal wind is `β/(1+s)` and the
available isotropic speed is `1/(1+s)`. A duration `d` for a nonzero
displacement `(q,v)` is feasible iff its average velocity lies in that
wind-translated ball. This is a pointwise tangent-space calculation,
not an assumption about straight paths in a variable medium.

For every `β ≥ 1`, including critical wind, the same stable root
`A/(P+√D)` is the least feasible time. The real formulas below are
only used on their indicated domains. `Strict` means that a ray hits
the **interior**; the fastest velocity on such a ray is on the surface.
-/

noncomputable section
namespace Conic.Wind
open Set

def speedTest (s β q : ℝ) (v : E) := ((1+s)*q - β)^2 + ((1+s)*‖v‖)^2

def Feasible (s β q : ℝ) (v : E) (d : ℝ) : Prop :=
  0 < d ∧ speedTest s β (q/d) (d⁻¹ • v) ≤ 1

def Penetrates (s β q : ℝ) (v : E) (d : ℝ) : Prop :=
  0 < d ∧ speedTest s β (q/d) (d⁻¹ • v) < 1

def Cone (β q : ℝ) (v : E) := 0 < q ∧ (β^2-1) * ‖v‖^2 ≤ q^2
def Strict (β q : ℝ) (v : E) := 0 < q ∧ (β^2-1) * ‖v‖^2 < q^2

def mass (s q : ℝ) (v : E) := (1+s)^2 * (q^2 + ‖v‖^2)
def drift (s β q : ℝ) := (1+s)*β*q
def disc (s β q : ℝ) (v : E) :=
  drift s β q ^ 2 - (β^2-1) * mass s q v
def root (s β q : ℝ) (v : E) :=
  mass s q v / (drift s β q + Real.sqrt (disc s β q v))

variable {s β q d : ℝ} {v : E}

theorem speedTest_ball (hs : 0 ≤ s) (β q : ℝ) (v : E) :
    speedTest s β q v ≤ 1 ↔
      (q - β/(1+s))^2 + ‖v‖^2 ≤ (1/(1+s))^2 := by
  have hh : 0 < 1+s := by linarith
  rw [← mul_le_mul_iff_of_pos_left (sq_pos_of_pos hh) (b := (q - β/(1+s))^2 + ‖v‖^2)]
  unfold speedTest
  field_simp
  constructor <;> intro h <;> linarith only [h]

private def testQuad (s β q : ℝ) (v : E) (d : ℝ) :=
  mass s q v - 2 * drift s β q * d + (β^2-1)*d^2

private theorem scaled (s β q : ℝ) (v : E) (hd : 0 < d) :
    (speedTest s β (q/d) (d⁻¹ • v) - 1) * d^2 = testQuad s β q v d := by
  unfold speedTest testQuad mass drift
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hd)]
  field_simp
  ring

private theorem scaled_le (hd : 0 < d) :
    speedTest s β (q/d) (d⁻¹ • v) ≤ 1 ↔ testQuad s β q v d ≤ 0 := by
  rw [← scaled s β q v hd, show (0:ℝ) = 0*d^2 from (zero_mul _).symm,
    mul_le_mul_iff_of_pos_right (sq_pos_of_pos hd), sub_nonpos]

private theorem scaled_lt (hd : 0 < d) :
    speedTest s β (q/d) (d⁻¹ • v) < 1 ↔ testQuad s β q v d < 0 := by
  rw [← scaled s β q v hd, show (0:ℝ) = 0*d^2 from (zero_mul _).symm,
    mul_lt_mul_iff_of_pos_right (sq_pos_of_pos hd), sub_neg]

theorem discriminant (s β q : ℝ) (v : E) :
    disc s β q v = (1+s)^2 * (q^2 - (β^2-1)*‖v‖^2) := by
  unfold disc drift mass
  ring

private theorem factor (s β q : ℝ) (v : E) (d : ℝ) :
    mass s q v * testQuad s β q v d =
      (mass s q v - drift s β q * d)^2 - disc s β q v * d^2 := by
  unfold testQuad disc
  ring

theorem mass_pos (hs : 0 ≤ s) (hn : q ≠ 0 ∨ v ≠ 0) : 0 < mass s q v := by
  unfold mass
  rcases hn with h | h
  · exact mul_pos (by positivity) (add_pos_of_pos_of_nonneg (sq_pos_of_ne_zero h) (sq_nonneg _))
  · exact mul_pos (by positivity) (add_pos_of_nonneg_of_pos (sq_nonneg _)
      (sq_pos_of_pos (norm_pos_iff.mpr h)))

private theorem forward (hs : 0 ≤ s) (hb : 1 ≤ β) (hn : q ≠ 0 ∨ v ≠ 0)
    (hf : Feasible s β q v d) : 0 < q := by
  have e := (scaled_le hf.1).mp hf.2
  have b : 0 ≤ β^2 - 1 := by nlinarith
  have h : 0 < 2 * drift s β q * d := by
    unfold testQuad at e
    linarith only [e, mass_pos hs hn, mul_nonneg b (sq_nonneg d)]
  by_contra! hq
  have hp : 0 ≤ (1+s)*β := mul_nonneg (by linarith) (by linarith)
  have h0 := mul_nonpos_of_nonneg_of_nonpos hp hq
  exact (not_le.mpr h) (mul_nonpos_of_nonpos_of_nonneg
    (mul_nonpos_of_nonneg_of_nonpos (by norm_num) h0) hf.1.le)

theorem root_least (hs : 0 ≤ s) (hb : 1 ≤ β) (hc : Cone β q v) :
    IsLeast {d | Feasible s β q v d} (root s β q v) := by
  have hq := hc.1
  have hb' : 0 < β := by linarith
  have ha := mass_pos (v := v) hs (Or.inl hq.ne')
  have hp : 0 < drift s β q := by unfold drift; positivity
  have hD : 0 ≤ disc s β q v := by
    rw [discriminant]
    exact mul_nonneg (sq_nonneg _) (sub_nonneg.mpr hc.2)
  have hr := Real.sqrt_nonneg (disc s β q v)
  have hpr := add_pos_of_pos_of_nonneg hp hr
  have hd : 0 < root s β q v := div_pos ha hpr
  constructor
  · refine ⟨hd, (scaled_le hd).mpr ?_⟩
    have hx : mass s q v - drift s β q * root s β q v =
        Real.sqrt (disc s β q v) * root s β q v := by
      have e : root s β q v * (drift s β q + Real.sqrt (disc s β q v)) = mass s q v :=
        div_mul_cancel₀ _ hpr.ne'
      linarith only [e]
    refine nonpos_of_mul_nonpos_right ?_ ha
    rw [factor, hx, mul_pow, Real.sq_sqrt hD, sub_self]
  · rintro t ⟨ht,hf⟩
    have e := mul_nonpos_of_nonneg_of_nonpos ha.le ((scaled_le ht).mp hf)
    rw [factor] at e
    have ht' : mass s q v - drift s β q * t ≤ Real.sqrt (disc s β q v) * t := by
      apply le_of_sq_le_sq _ (mul_nonneg hr ht.le)
      rw [mul_pow, Real.sq_sqrt hD]
      exact sub_nonpos.mp e
    exact (div_le_iff₀ hpr).mpr (by linarith only [ht'])

theorem cone_iff (hs : 0 ≤ s) (hb : 1 ≤ β) (hn : q ≠ 0 ∨ v ≠ 0) :
    Cone β q v ↔ ∃ d, Feasible s β q v d := by
  constructor
  · intro hc
    exact ⟨_, (root_least hs hb hc).1⟩
  · rintro ⟨t, hf⟩
    have e := mul_nonpos_of_nonneg_of_nonpos (mass_pos hs hn).le ((scaled_le hf.1).mp hf.2)
    rw [factor, discriminant] at e
    have h : 0 ≤ (1+s)^2 * (q^2 - (β^2-1)*‖v‖^2) * t^2 :=
      (sq_nonneg _).trans (sub_nonpos.mp e)
    refine ⟨forward hs hb hn hf, sub_nonneg.mp ?_⟩
    exact (mul_nonneg_iff_of_pos_left (show 0 < (1+s)^2 by positivity)).mp
      ((mul_nonneg_iff_of_pos_right (sq_pos_of_pos hf.1)).mp h)

theorem strict_iff (hs : 0 ≤ s) (hb : 1 ≤ β) :
    Strict β q v ↔ ∃ d, Penetrates s β q v d := by
  constructor
  · rintro ⟨hq,hv⟩
    have hb' : 0 < β := by linarith
    have ha := mass_pos (v := v) hs (Or.inl hq.ne')
    have hp : 0 < drift s β q := by unfold drift; positivity
    let t := mass s q v / drift s β q
    have ht : 0 < t := div_pos ha hp
    refine ⟨t, ht, (scaled_lt ht).mpr (neg_of_mul_neg_right ?_ ha.le)⟩
    have he : drift s β q * t = mass s q v := mul_div_cancel₀ _ hp.ne'
    rw [factor, he, sub_self, zero_pow (by decide : 2 ≠ 0), zero_sub, neg_lt_zero, discriminant]
    exact mul_pos (mul_pos (by positivity) (sub_pos.mpr hv)) (sq_pos_of_pos ht)
  · rintro ⟨t, ht, hf⟩
    have hn : q ≠ 0 ∨ v ≠ 0 := by
      by_cases hq : q = 0
      · right
        intro hv
        rw [hq, hv] at hf
        simp [speedTest] at hf
        linarith [le_abs_self β]
      · exact Or.inl hq
    have e := mul_neg_of_pos_of_neg (mass_pos hs hn) ((scaled_lt ht).mp hf)
    rw [factor, discriminant] at e
    have h : 0 < (1+s)^2 * (q^2 - (β^2-1)*‖v‖^2) * t^2 :=
      lt_of_le_of_lt (sq_nonneg _) (sub_neg.mp e)
    exact ⟨forward hs hb hn ⟨ht,hf.le⟩, sub_pos.mp
      ((mul_pos_iff_of_pos_left (show 0 < (1+s)^2 by positivity)).mp
        ((mul_pos_iff_of_pos_right (sq_pos_of_pos ht)).mp h))⟩


/-- Positive one-homogeneity, including the critical limit. -/
theorem root_homogeneous (s β q : ℝ) (v : E) {c : ℝ} (hc : 0 < c) :
    root s β (c*q) (c • v) = c * root s β q v := by
  have hm : mass s (c*q) (c • v) = c^2 * mass s q v := by
    unfold mass
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hc]
    ring
  have hp : drift s β (c*q) = c * drift s β q := by unfold drift; ring
  have hd : disc s β (c*q) (c • v) = c^2 * disc s β q v := by
    unfold disc
    rw [hp, hm]
    ring
  unfold root
  rw [hd, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hc.le, hm, hp, ← mul_add,
    pow_two, mul_assoc, mul_div_mul_left _ _ hc.ne', mul_div_assoc]

/-- The strong-wind physical cone, not a label attached to an arbitrary
control set. The rim is reachable but not strictly admissible. -/
theorem strong_cone :
    Cone (Real.sqrt 2) q v ↔ 0 < q ∧ ‖v‖ ≤ q := by
  unfold Cone
  rw [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2), show (2:ℝ)-1 = 1 by norm_num, one_mul]
  exact and_congr_right fun hq => sq_le_sq₀ (norm_nonneg _) hq.le

theorem strong_strict : Strict (Real.sqrt 2) q v ↔ ‖v‖ < q := by
  unfold Strict
  rw [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2), show (2:ℝ)-1 = 1 by norm_num, one_mul]
  constructor
  · exact fun ⟨hq,h⟩ => (sq_lt_sq₀ (norm_nonneg _) hq.le).mp h
  · intro h
    have hq := (norm_nonneg _).trans_lt h
    exact ⟨hq, (sq_lt_sq₀ (norm_nonneg _) hq.le).mpr h⟩

theorem strong_root (hs : 0 ≤ s) (hq : 0 < q) (hv : ‖v‖ ≤ q) :
    root s (Real.sqrt 2) q v = fast s q v := by
  have hh : 0 < 1+s := by linarith
  have hD : 0 ≤ q^2 - ‖v‖^2 := sub_nonneg.mpr (pow_le_pow_left₀ (norm_nonneg _) hv 2)
  have hr : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hd : Real.sqrt (disc s (Real.sqrt 2) q v) =
      (1+s) * Real.sqrt (q^2 - ‖v‖^2) := by
    rw [discriminant, hr, show (2:ℝ)-1 = 1 by norm_num, one_mul, Real.sqrt_mul (sq_nonneg _),
      Real.sqrt_sq hh.le]
  rw [root, hd, drift, div_eq_iff (by positivity), fast, mass]
  linear_combination -(1+s)^2*q^2*hr + (1+s)^2*(Real.sq_sqrt hD)

theorem strong_least (hs : 0 ≤ s) (hq : 0 < q) (hv : ‖v‖ ≤ q) :
    IsLeast {d | Feasible s (Real.sqrt 2) q v d} (fast s q v) := by
  rw [← strong_root hs hq hv]
  exact root_least hs root_bounds.1.le (strong_cone.mpr ⟨hq,hv⟩)

/-- Exactly the controls passed to the strict continuum theorem. -/
theorem allow_iff (hs : 0 ≤ s) (a : A) :
    allow a ↔ ∃ t, Penetrates s (Real.sqrt 2) 1 a.val t := by
  rw [← strict_iff hs root_bounds.1.le, strong_strict]
  rfl

theorem normalized_least (hs : 0 ≤ s) (a : A) :
    IsLeast {d | Feasible s (Real.sqrt 2) 1 a.val d} (fee s a) := by
  rw [← fast_one]
  exact strong_least hs zero_lt_one a.2

theorem all_normalized (hs : 0 ≤ s) (v : E) :
    (∃ t, Feasible s (Real.sqrt 2) 1 v t) ↔ ∃ a : A, a.val = v := by
  rw [← cone_iff hs root_bounds.1.le (Or.inl one_ne_zero), strong_cone]
  constructor
  · exact fun h => ⟨⟨v,h.2⟩,rfl⟩
  · rintro ⟨a,rfl⟩
    exact ⟨zero_lt_one,a.2⟩

theorem sideways_forbidden (hs : 0 ≤ s) (hv : v ≠ 0) :
    ¬ ∃ t, Feasible s (Real.sqrt 2) 0 v t := by
  rw [← cone_iff hs root_bounds.1.le (Or.inr hv), strong_cone]
  simp

theorem backward_forbidden (hs : 0 ≤ s) (hq : q < 0) (v : E) :
    ¬ ∃ t, Feasible s (Real.sqrt 2) q v t := by
  rw [← cone_iff hs root_bounds.1.le (Or.inl hq.ne), strong_cone]
  exact fun h => (not_lt_of_ge hq.le) h.1

theorem grazing_unique (hs : 0 ≤ s) (hq : 0 < q) (hv : ‖v‖ = q)
    (hf : Feasible s (Real.sqrt 2) q v d) : d = (1+s) * Real.sqrt 2 * q := by
  have hm := mass_pos (v := v) hs (Or.inl hq.ne')
  have h := mul_nonpos_of_nonneg_of_nonpos hm.le ((scaled_le hf.1).mp hf.2)
  rw [factor, discriminant, Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2), hv,
    show (2:ℝ)-1 = 1 by norm_num, one_mul, sub_self, mul_zero, zero_mul, sub_zero] at h
  have he := sub_eq_zero.mp (sq_eq_zero_iff.mp ((sq_nonneg _).antisymm' h))
  apply mul_left_cancel₀ (show drift s (Real.sqrt 2) q ≠ 0 by unfold drift; positivity)
  rw [← he, mass, drift, hv]
  linear_combination -(1+s)^2*q^2*(Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2))

/-- Critical wind has unbounded normalized controls, unlike the compact
disk for `β=√2`. This conclusion alone does not truncate their domain. -/
theorem critical_strict : Strict 1 q v ↔ 0 < q := by
  simp only [Strict, one_pow, sub_self, zero_mul]
  exact ⟨And.left, fun h => ⟨h,sq_pos_of_pos h⟩⟩

theorem critical_root (hs : 0 ≤ s) (hq : 0 < q) (v : E) :
    root s 1 q v = (1+s)*(q^2 + ‖v‖^2)/(2*q) := by
  have hp : 0 < drift s 1 q := by unfold drift; positivity
  have hd : disc s 1 q v = drift s 1 q ^ 2 := by simp [disc]
  rw [root, hd, Real.sqrt_sq hp.le]
  have hh : 0 < 1+s := by linarith
  rw [mass, drift]
  field_simp
  ring

theorem critical_least (hs : 0 ≤ s) (hq : 0 < q) (v : E) :
    IsLeast {d | Feasible s 1 q v d} ((1+s)*(q^2 + ‖v‖^2)/(2*q)) := by
  rw [← critical_root hs hq]
  exact root_least hs le_rfl ⟨hq,by simp [sq_nonneg]⟩

end Conic.Wind
