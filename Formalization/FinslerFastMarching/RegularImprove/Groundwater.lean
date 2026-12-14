import Regular.Data

/-!
# A velocity-aligned, heterogeneous Randers gauge in three dimensions

The input is a Lipschitz vector field, not a gauge with its convexity or
spatial estimates supplied as hypotheses. The lower speed bound is required
on the whole closed domain: neither a zero velocity nor jumps are covered.
-/
noncomputable section
namespace Finsler.Groundwater
open Finsler.RegularError Finsler.Regular
open scoped InnerProductSpace

/-- β is the upstream/downstream ratio and b the transverse/downstream ratio. -/
structure Shape where
  β : ℝ
  b : ℝ
  upstream : 1 ≤ β
  transverse : (β + 1) / 2 ≤ b

/-- Unit directions and positive scalings are deduced from this record. -/
structure Flow where
  Ω : Set E
  nonempty : Ω.Nonempty
  bounded : Bornology.IsBounded Ω
  isOpen : IsOpen Ω
  convex : Convex ℝ Ω
  V : E → E
  lo : ℝ
  hi : ℝ
  D : ℝ
  positive : 0 < lo
  Dnn : 0 ≤ D
  speed : ∀ x ∈ closure Ω, lo ≤ ‖V x‖ ∧ ‖V x‖ ≤ hi
  variation : ∀ x ∈ closure Ω, ∀ y ∈ closure Ω, ‖V x - V y‖ ≤ D * ‖x-y‖

def project (e v : E) := ⟪e,v⟫_ℝ • e

theorem residual_sq {f : E} (hf : ‖f‖ = 1) (v : E) :
    ‖v - project f v‖ ^ 2 = ‖v‖ ^ 2 - ⟪f,v⟫_ℝ ^ 2 := by
  rw [norm_sub_sq_real, project, real_inner_smul_right, real_inner_comm v f, norm_smul,
    Real.norm_eq_abs, hf, mul_one, sq_abs]
  ring

/-- The moving rank-one orthogonal projector has Lipschitz constant one,
rather than the two obtained by expanding its tensor product naively. -/
theorem project_lipschitz {e f : E} (he : ‖e‖ = 1) (hf : ‖f‖ = 1) (v : E) :
    ‖project e v - project f v‖ ≤ ‖e-f‖ * ‖v‖ := by
  have p := abs_real_inner_le_norm (e-f) (v-project f v)
  have h := (sq_le_sq₀ (abs_nonneg _) (by positivity)).mpr p
  rw [sq_abs, inner_sub_left, inner_sub_right, inner_sub_right, project, real_inner_smul_right,
    real_inner_smul_right, real_inner_self_eq_norm_sq, hf, mul_pow, ← project, residual_sq hf] at h
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [norm_sub_sq_real, project, project, norm_smul, norm_smul, Real.norm_eq_abs,
    Real.norm_eq_abs, he, hf, mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left,
    real_inner_smul_right, mul_pow, norm_sub_sq_real, he, hf]
  rw [norm_sub_sq_real, he, hf] at h
  linarith only [h, sq_nonneg ((1-⟪e,f⟫_ℝ)*⟪f,v⟫_ℝ)]

namespace Shape
variable (S : Shape)

def a := (S.β+1)/2
def c := (S.β-1)/2
theorem c_nn : 0 ≤ S.c := by unfold c; linarith [S.upstream]
theorem a_one : 1 ≤ S.a := by unfold a; linarith [S.upstream]
theorem a_pos : 0 < S.a := lt_of_lt_of_le zero_lt_one S.a_one
theorem a_le : S.a ≤ S.b := S.transverse
theorem b_pos : 0 < S.b := lt_of_lt_of_le S.a_pos S.a_le
theorem a_sub_c : S.a - S.c = 1 := by unfold a c; ring
theorem a_add_c : S.a + S.c = S.β := by unfold a c; ring

/-- Square root of the metric tensor, written without choosing transverse axes. -/
def A (e v : E) := S.b • v + (S.a-S.b) • project e v

/-- Dimensionless directional cost; divide by speed to obtain time. -/
def cost (e v : E) := ‖S.A e v‖ - S.c * ⟪e,v⟫_ℝ

theorem A_sq {e : E} (he : ‖e‖ = 1) (v : E) :
    ‖S.A e v‖^2 = S.b^2 * ‖v‖^2 - (S.b^2-S.a^2) * ⟪e,v⟫_ℝ^2 := by
  unfold A project
  rw [norm_add_sq_real, real_inner_smul_left, real_inner_smul_right, real_inner_smul_right,
    real_inner_comm v e, norm_smul, norm_smul, norm_smul, he]
  simp only [Real.norm_eq_abs, mul_pow, sq_abs]
  ring

theorem cost_formula {e : E} (he : ‖e‖ = 1) (v : E) :
    S.cost e v = Real.sqrt (S.a^2 * ⟪e,v⟫_ℝ^2 + S.b^2 * ‖v - ⟪e,v⟫_ℝ • e‖^2)
      - S.c * ⟪e,v⟫_ℝ := by
  unfold cost
  rw [← project, residual_sq he, ← Real.sqrt_sq (norm_nonneg (S.A e v)), S.A_sq he]
  congr 2
  ring

theorem A_bounds {e : E} (he : ‖e‖ = 1) (v : E) :
    S.a * ‖v‖ ≤ ‖S.A e v‖ ∧ ‖S.A e v‖ ≤ S.b * ‖v‖ := by
  have ha := S.a_pos
  have hb := S.b_pos
  have hd : 0 ≤ S.b^2-S.a^2 :=
    sub_nonneg.mpr ((sq_le_sq₀ ha.le hb.le).mpr S.a_le)
  constructor
  · apply (sq_le_sq₀ (by positivity) (norm_nonneg _)).mp
    rw [S.A_sq he]
    linarith only [mul_nonneg hd (show 0 ≤ ‖v‖^2-⟪e,v⟫_ℝ^2 from
      (residual_sq he v) ▸ sq_nonneg ‖v-project e v‖)]
  · apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
    rw [S.A_sq he, mul_pow]
    exact sub_le_self _ (mul_nonneg hd (sq_nonneg _))

theorem crude {e : E} (he : ‖e‖ = 1) (v : E) :
    ‖v‖ ≤ S.cost e v ∧ S.cost e v ≤ (S.b+S.c) * ‖v‖ := by
  have p := abs_real_inner_le_norm e v
  rw [he, one_mul] at p
  unfold cost
  constructor
  · linarith only [(S.A_bounds he v).1, mul_le_mul_of_nonneg_left (abs_le.mp p).2 S.c_nn,
      congrArg (fun t => t * ‖v‖) S.a_sub_c]
  · linarith only [(S.A_bounds he v).2, mul_le_mul_of_nonneg_left (abs_le.mp p).1 S.c_nn]

theorem A_add (e v w : E) : S.A e (v+w) = S.A e v + S.A e w := by
  simp only [A, project, inner_add_right, add_smul, smul_add]
  abel

theorem A_smul (e v : E) (t : ℝ) : S.A e (t • v) = t • S.A e v := by
  simp only [A, project, real_inner_smul_right, smul_add, smul_smul]
  module

theorem cost_hom (e v : E) {t : ℝ} (ht : 0 ≤ t) : S.cost e (t • v) = t * S.cost e v := by
  rw [cost, cost, S.A_smul, real_inner_smul_right, norm_smul, Real.norm_of_nonneg ht]
  ring

theorem cost_subadd (e v w : E) : S.cost e (v+w) ≤ S.cost e v + S.cost e w := by
  simp only [cost, S.A_add, inner_add_right]
  linarith only [norm_add_le (S.A e v) (S.A e w)]

theorem cost_lipschitz {e f : E} (he : ‖e‖ = 1) (hf : ‖f‖ = 1) (v : E) :
    |S.cost e v - S.cost f v| ≤ (S.b-1) * ‖e-f‖ * ‖v‖ := by
  have h := abs_norm_sub_norm_le (S.A e v) (S.A f v)
  rw [show S.A e v - S.A f v = (S.a-S.b) • (project e v - project f v) by
        unfold A; rw [smul_sub]; abel, norm_smul, Real.norm_eq_abs,
      abs_of_nonpos (sub_nonpos.mpr S.a_le)] at h
  have hA := h.trans (mul_le_mul_of_nonneg_left (project_lipschitz he hf v)
    (neg_nonneg.mpr (sub_nonpos.mpr S.a_le)))
  have hd := abs_real_inner_le_norm (e-f) v
  rw [inner_sub_left] at hd
  have hc := mul_le_mul_of_nonneg_left hd S.c_nn
  rw [← abs_of_nonneg S.c_nn, ← abs_mul] at hc
  rw [abs_of_nonneg S.c_nn] at hc
  unfold cost
  apply abs_le.mpr
  constructor <;> linarith only [(abs_le.mp hA).1,(abs_le.mp hA).2,(abs_le.mp hc).1,
    (abs_le.mp hc).2,congrArg (fun t => t * ‖e-f‖ * ‖v‖) S.a_sub_c]

/-- A bound valid also in the nearly isotropic limit. For the 10× setting
the second entry improves 14.5 to √(4000/31), accounting for oblique motion. -/
def peak := if S.a < S.b then
    min (S.b+S.c) (Real.sqrt (S.b^2 * (1+S.c^2/(S.b^2-S.a^2))))
  else S.b+S.c

theorem peak_one : 1 ≤ S.peak := by
  have hb := S.a_one.trans S.a_le
  unfold peak
  split
  next h =>
    have hp : 0 < S.b^2-S.a^2 := by nlinarith [S.a_pos]
    refine le_min (by linarith [S.c_nn]) ?_
    apply Real.le_sqrt_of_sq_le
    exact le_trans ((sq_le_sq₀ (by norm_num) S.b_pos.le).mpr hb)
      (le_mul_of_one_le_right (sq_nonneg _) (le_add_of_nonneg_right (by positivity)))
  next => linarith [S.c_nn]

theorem peak_pos : 0 < S.peak := lt_of_lt_of_le zero_lt_one S.peak_one

theorem cost_peak {e : E} (he : ‖e‖ = 1) (v : E) :
    S.cost e v ≤ S.peak * ‖v‖ := by
  unfold peak
  split
  next h =>
    have hp : 0 < S.b^2-S.a^2 := by nlinarith [S.a_pos]
    rw [min_mul_of_nonneg _ _ (norm_nonneg v)]
    refine le_min (S.crude he v).2 ?_
    apply (sq_le_sq₀ ((norm_nonneg _).trans (S.crude he v).1) (by positivity)).mp
    rw [mul_pow, Real.sq_sqrt (by positivity), cost]
    apply le_of_mul_le_mul_left _ hp
    have hfrac : (S.b^2-S.a^2) * (1+S.c^2/(S.b^2-S.a^2)) = S.b^2-S.a^2+S.c^2 := by
      field_simp
    linarith only [congrArg (fun z => S.b^2 * ‖v‖^2 * z) hfrac,
      congrArg (fun z => (S.b^2-S.a^2+S.c^2) * z) (S.A_sq he v),
      sq_nonneg (S.c * ‖S.A e v‖ + (S.b^2-S.a^2) * ⟪e,v⟫_ℝ)]
  next => exact (S.crude he v).2

/-- Simultaneous variation of speed and orientation. -/
def rate := Real.sqrt (S.peak^2 + (S.b-1)^2)

theorem rate_nn : 0 ≤ S.rate := Real.sqrt_nonneg _

theorem coupled {e f : E} (he : ‖e‖ = 1) (hf : ‖f‖ = 1) {s t : ℝ}
    (hs : 0 < s) (hst : s ≤ t) :
    (t-s) * S.peak + (S.b-1) * (s * ‖e-f‖) ≤ S.rate * ‖s • e - t • f‖ := by
  have ht := hs.trans_le hst
  have hsquare : (t-s)^2 + (s*‖e-f‖)^2 ≤ ‖s • e - t • f‖^2 := by
    have hid : ‖s • e - t • f‖^2 = (t-s)^2 + s*t*‖e-f‖^2 := by
      rw [norm_sub_sq_real, norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right,
        norm_smul, norm_smul, Real.norm_of_nonneg hs.le, Real.norm_of_nonneg ht.le, he, hf]
      ring
    rw [hid, mul_pow]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_right
      (by nlinarith : s^2 ≤ s*t) (sq_nonneg _))
  have hts := sub_nonneg.mpr hst
  have hpeak := S.peak_pos
  have hangle := sub_nonneg.mpr (S.a_one.trans S.a_le)
  have hrate := S.rate_nn
  apply (sq_le_sq₀ (by positivity) (by positivity)).mp
  rw [mul_pow, rate, Real.sq_sqrt (by positivity)]
  linarith only [mul_le_mul_of_nonneg_left hsquare
    (by positivity : 0 ≤ S.peak^2+(S.b-1)^2),
    sq_nonneg ((t-s)*(S.b-1)-S.peak*(s*‖e-f‖))]

theorem scaled_le {e f : E} (he : ‖e‖ = 1) (hf : ‖f‖ = 1) {s t : ℝ}
    (hs : 0 < s) (hst : s ≤ t) (v : E) :
    |S.cost e v / s - S.cost f v / t| ≤ S.rate * ‖s • e - t • f‖ * ‖v‖ / (s*t) := by
  have ht := hs.trans_le hst
  rw [div_sub_div _ _ hs.ne' ht.ne', abs_div, abs_of_pos (mul_pos hs ht)]
  apply div_le_div_of_nonneg_right _ (mul_pos hs ht).le
  have hsplit : S.cost e v * t - s * S.cost f v =
      (t-s) * S.cost e v + s * (S.cost e v - S.cost f v) := by ring
  rw [hsplit]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr hst),
    abs_of_nonneg ((norm_nonneg _).trans (S.crude he v).1), abs_of_pos hs]
  linarith only [mul_le_mul_of_nonneg_right (S.coupled he hf hs hst) (norm_nonneg v),
    mul_le_mul_of_nonneg_left (S.cost_peak he v) (sub_nonneg.mpr hst),
    mul_le_mul_of_nonneg_left (S.cost_lipschitz he hf v) hs.le]

theorem scaled {e f : E} (he : ‖e‖ = 1) (hf : ‖f‖ = 1) {s t : ℝ}
    (hs : 0 < s) (ht : 0 < t) (v : E) :
    |S.cost e v / s - S.cost f v / t| ≤ S.rate * ‖s • e - t • f‖ * ‖v‖ / (s*t) := by
  rcases le_total s t with h | h
  · exact S.scaled_le he hf hs h v
  · rw [abs_sub_comm, norm_sub_rev, mul_comm s t]
    exact S.scaled_le hf he ht h v

end Shape

/-- 10 d/s upstream and sideways; 1 d/s downstream. -/
def ten : Shape := ⟨10, 10, by norm_num, by norm_num⟩

theorem ten_peak : ten.peak = Real.sqrt (4000/31) := by
  norm_num [Shape.peak, Shape.a, Shape.c, ten]
  rw [← Real.sqrt_div (by norm_num : (0:ℝ) ≤ 4000)]
  rw [Real.sqrt_le_iff]
  norm_num

theorem ten_rate : ten.rate = Real.sqrt (6511/31) := by
  rw [Shape.rate, ten_peak, Real.sq_sqrt (by norm_num)]
  norm_num [ten]

namespace Flow
variable (W : Flow) (S : Shape)

def e (x : E) := ‖W.V x‖⁻¹ • W.V x
def F (x v : E) := S.cost (W.e x) v / ‖W.V x‖

theorem lo_hi : W.lo ≤ W.hi := by
  obtain ⟨x,hx⟩ := W.nonempty
  have h := W.speed x (subset_closure hx)
  exact h.1.trans h.2

theorem hi_pos : 0 < W.hi := W.positive.trans_le W.lo_hi

theorem speed_pos {x : E} (hx : x ∈ closure W.Ω) : 0 < ‖W.V x‖ :=
  W.positive.trans_le (W.speed x hx).1

theorem unit {x : E} (hx : x ∈ closure W.Ω) : ‖W.e x‖ = 1 := by
  rw [e, norm_smul, Real.norm_of_nonneg (by positivity), inv_mul_cancel₀ (W.speed_pos hx).ne']

theorem recover {x : E} (hx : x ∈ closure W.Ω) : ‖W.V x‖ • W.e x = W.V x := by
  rw [e, smul_smul, mul_inv_cancel₀ (W.speed_pos hx).ne', one_smul]

theorem formula {x : E} (hx : x ∈ closure W.Ω) (v : E) :
    W.F S x v = (Real.sqrt (S.a^2 * ⟪W.e x,v⟫_ℝ^2 +
      S.b^2 * ‖v - ⟪W.e x,v⟫_ℝ • W.e x‖^2) - S.c * ⟪W.e x,v⟫_ℝ) / ‖W.V x‖ := by
  rw [F, S.cost_formula (W.unit hx)]

theorem homogeneous (x v : E) {t : ℝ} (ht : 0 ≤ t) : W.F S x (t • v) = t * W.F S x v := by
  rw [F, F, S.cost_hom _ _ ht, mul_div_assoc]

theorem convex_cost (x : E) : ConvexOn ℝ Set.univ (W.F S x) := by
  refine ⟨convex_univ,?_⟩
  intro v _ w _ a b ha hb _
  rw [smul_eq_mul, smul_eq_mul, ← W.homogeneous S x v ha, ← W.homogeneous S x w hb]
  unfold F
  rw [← add_div]
  exact div_le_div_of_nonneg_right (S.cost_subadd _ _ _) (norm_nonneg _)

theorem lower {x : E} (hx : x ∈ closure W.Ω) (v : E) : 1/W.hi * ‖v‖ ≤ W.F S x v := by
  rw [F, div_mul_eq_mul_div, one_mul]
  exact (div_le_div_of_nonneg_left (norm_nonneg _) (W.speed_pos hx) (W.speed x hx).2).trans
    (div_le_div_of_nonneg_right (S.crude (W.unit hx) v).1 (norm_nonneg _))

theorem upper {x : E} (hx : x ∈ closure W.Ω) (v : E) : W.F S x v ≤ S.peak/W.lo * ‖v‖ := by
  rw [F, div_mul_eq_mul_div]
  exact (div_le_div_of_nonneg_right (S.cost_peak (W.unit hx) v) (norm_nonneg _)).trans
    (div_le_div_of_nonneg_left (mul_nonneg S.peak_pos.le (norm_nonneg _))
      W.positive (W.speed x hx).1)

theorem spatial {x y : E} (hx : x ∈ closure W.Ω) (hy : y ∈ closure W.Ω) (v : E) :
    |W.F S x v - W.F S y v| ≤ S.rate * W.D / W.lo^2 * ‖x-y‖ * ‖v‖ := by
  have h := S.scaled (W.unit hx) (W.unit hy) (W.speed_pos hx) (W.speed_pos hy) v
  rw [W.recover hx, W.recover hy] at h
  have hp := W.positive
  have hr := S.rate_nn
  apply h.trans
  calc
    _ ≤ S.rate * ‖W.V x-W.V y‖ * ‖v‖ / W.lo^2 := by
      apply div_le_div_of_nonneg_left (by positivity) (by positivity)
      rw [sq]
      exact mul_le_mul (W.speed x hx).1 (W.speed y hy).1 hp.le (norm_nonneg _)
    _ ≤ S.rate * (W.D * ‖x-y‖) * ‖v‖ / W.lo^2 :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (W.variation x hx y hy) hr) (norm_nonneg _)) (sq_nonneg _)
    _ = _ := by ring

/-- The coercivity, anisotropy and variation bounds are derived, not additional data. -/
def data : Data where
  Ω := W.Ω
  nonempty := W.nonempty
  bounded := W.bounded
  isOpen := W.isOpen
  convex := W.convex
  F := W.F S
  m := 1 / W.hi
  M := S.peak / W.lo
  L := S.rate * W.D / W.lo^2
  mpos := one_div_pos.mpr W.hi_pos
  order := (one_div_le_one_div_of_le W.positive W.lo_hi).trans
    (div_le_div_of_nonneg_right S.peak_one W.positive.le)
  Lnn := div_nonneg (mul_nonneg S.rate_nn W.Dnn) (sq_nonneg _)
  convex_cost := fun x _ => W.convex_cost S x
  hom := fun x _ _ ht v => W.homogeneous S x v ht
  lower := fun _ hx => W.lower S hx
  upper := fun _ hx => W.upper S hx
  spatial := fun _ hx _ hy => W.spatial S hx hy

theorem contrast : (W.data S).M / (W.data S).m = S.peak * W.hi / W.lo := by
  change (S.peak / W.lo) / (1 / W.hi) = _
  rw [one_div, div_inv_eq_mul, div_mul_eq_mul_div]

theorem ten_constants : (W.data ten).m = 1/W.hi ∧
    (W.data ten).M = Real.sqrt (4000/31)/W.lo ∧
    (W.data ten).L = Real.sqrt (6511/31) * W.D / W.lo^2 ∧
    (W.data ten).M / (W.data ten).m = Real.sqrt (4000/31) * W.hi / W.lo := by
  rw [W.contrast]
  simp only [data, ten_peak, ten_rate, and_self]

/-- Calibration for any distance d. The direction of the tested displacement
is the direction in the cost formula, not a claim about any tracing code. -/
theorem calibration {x : E} (hx : x ∈ closure W.Ω) {d : ℝ} (hd : 0 ≤ d) :
    W.F S x (d • W.e x) = d / ‖W.V x‖ ∧
    W.F S x (d • (-W.e x)) = S.β * d / ‖W.V x‖ ∧
    ∀ w : E, ‖w‖ = d → ⟪W.e x,w⟫_ℝ = 0 → W.F S x w = S.b * d / ‖W.V x‖ := by
  have he := W.unit hx
  have hsq : ‖S.A (W.e x) (W.e x)‖ = S.a := by
    have h := S.A_sq he (W.e x)
    rw [real_inner_self_eq_norm_sq, he] at h
    exact (sq_eq_sq₀ (norm_nonneg _) S.a_pos.le).mp (by linarith only [h])
  constructor
  · rw [W.homogeneous S x _ hd, F, Shape.cost, real_inner_self_eq_norm_sq, he, hsq,
      one_pow, mul_one, S.a_sub_c]
    ring
  constructor
  · rw [W.homogeneous S x _ hd, F, Shape.cost, inner_neg_right, real_inner_self_eq_norm_sq,
      he, show S.A (W.e x) (-(W.e x)) = -(S.A (W.e x) (W.e x)) by
        simpa using S.A_smul (W.e x) (W.e x) (-1), norm_neg, hsq]
    rw [one_pow, mul_neg, mul_one, sub_neg_eq_add, S.a_add_c]
    ring
  · intro w hw hw'
    rw [F, Shape.cost, Shape.A, project, hw', zero_smul, smul_zero, add_zero, norm_smul,
      Real.norm_of_nonneg S.b_pos.le, hw, mul_zero, sub_zero]

end Flow
end Finsler.Groundwater
end
