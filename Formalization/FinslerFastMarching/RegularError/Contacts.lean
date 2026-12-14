import RegularError.Discrete
import RegularError.Viscosity

/-!
# Quadratic comparison: compactness, contact slopes and barycentric averaging

Here the factors of two are fixed by using the penalty |x-y|²/(2ε).
The slope bound is the exact Mε separation (not 2Mε).
-/

namespace Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} {Q : Gauge D} {u : E → ℝ}

theorem Viscosity.continuous (v : Viscosity Q u) : Continuous u := by
  have h : LipschitzWith ⟨Q.M, Q.Mpos.le⟩ u := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    rw [Real.dist_eq, dist_eq_norm]
    exact v.lip x y
  exact h.continuous

theorem Viscosity.uniform (v : Viscosity Q u) {x : E} (hx : x ∈ D.inside) :
    u x ≤ Q.M * D.r := by
  obtain ⟨y, _, he, hr⟩ := D.near x hx
  have h := (abs_le.mp (v.lip x y)).2
  rw [v.zero y he, sub_zero] at h
  exact h.trans (mul_le_mul_of_nonneg_left hr Q.Mpos.le)

/-- A small step in any nonzero direction lies in the body and has
arbitrarily small linear penalty. -/
theorem short_step {y d : E} (hy : y ∈ D.inside) (hd : 0 < ‖d‖)
    {K η : ℝ} (hk : 0 ≤ K) (hη : 0 < η) :
    ∃ t : ℝ, 0 < t ∧ y + t • d ∈ D.body ∧ K * (t * ‖d‖) < η := by
  obtain ⟨r, hr, hr'⟩ := Metric.isOpen_iff.mp D.isOpen _ hy
  have hm : 0 < min (r / ‖d‖) (η / (K * ‖d‖ + 1)) :=
    lt_min (div_pos hr hd) (div_pos hη (by positivity))
  obtain ⟨t, ht, ht'⟩ := exists_between hm
  have h1 := (lt_div_iff₀ hd).mp (lt_min_iff.mp ht').1
  have h2 := (lt_div_iff₀ (by positivity : 0 < K * ‖d‖ + 1)).mp (lt_min_iff.mp ht').2
  refine ⟨t, ht, D.incl (hr' ?_), ?_⟩
  · rw [Metric.mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul,
      Real.norm_of_nonneg ht.le]
    exact h1
  · linarith only [ht, h2]

theorem contact_slope {y p : E} (hy : y ∈ D.inside) {K M : ℝ} (hk : 0 ≤ K) (hm : 0 < M)
    (h : ∀ z ∈ D.body, ⟪p, z - y⟫_ℝ - K * ‖z-y‖ ^ 2 ≤ M * ‖z-y‖) : ‖p‖ ≤ M := by
  by_contra! hn
  have hp : 0 < ‖p‖ := hm.trans hn
  obtain ⟨t, ht, hmem, hsmall⟩ := short_step hy hp hk (sub_pos.mpr hn)
  have h' := h _ hmem
  rw [add_sub_cancel_left, real_inner_smul_right, real_inner_self_eq_norm_sq,
    norm_smul, Real.norm_of_nonneg ht.le] at h'
  linarith only [h', mul_lt_mul_of_pos_right hsmall (mul_pos ht hp)]

theorem compact_max [Fintype I] (k : I) (x : E) (hx : x ∈ D.body)
    (f : I → E → ℝ) (hc : ∀ i, Continuous (f i)) :
    ∃ i y, y ∈ D.body ∧ ∀ j z, z ∈ D.body → f j z ≤ f i y := by
  have h (i : I) : ∃ y ∈ D.body, IsMaxOn (f i) D.body y :=
    D.compact.exists_isMaxOn ⟨x, hx⟩ (hc i).continuousOn
  choose y hym hymx using h
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ (fun j => f j (y j))
    ⟨k, Finset.mem_univ _⟩
  exact ⟨i, y i, hym i, fun j _ hz => (hymx j hz).trans (hi j (Finset.mem_univ _))⟩

def kpen (ε : ℝ) : ℝ := (2 * ε)⁻¹

def pen (ε : ℝ) (x y : E) : ℝ := kpen ε * ‖x-y‖ ^ 2

def slope (ε : ℝ) (x y : E) : E := ε⁻¹ • (x-y)

variable {ε : ℝ}

theorem kpen_pos (he : 0 < ε) : 0 < kpen ε := inv_pos.mpr (by positivity)

theorem pen_nonneg (he : 0 < ε) (x y : E) : 0 ≤ pen ε x y :=
  mul_nonneg (kpen_pos he).le (sq_nonneg _)

theorem pen_self (ε : ℝ) (x : E) : pen ε x x = 0 := by simp [pen]

theorem pen_young (he : 0 < ε) (M : ℝ) (x y : E) :
    M * ‖x-y‖ - pen ε x y ≤ M^2 / 2 * ε := by
  have h := mul_nonneg (kpen_pos he).le (sq_nonneg (‖x-y‖ - M * ε))
  have eq : kpen ε * (‖x-y‖ - M * ε)^2 =
      pen ε x y - M * ‖x-y‖ + M^2 / 2 * ε := by
    unfold pen kpen
    field_simp
    ring
  linarith only [h, eq]

theorem pen_add (he : 0 < ε) (x y d : E) :
    pen ε (x+d) y = pen ε x y + ⟪slope ε x y, d⟫_ℝ + kpen ε * ‖d‖ ^ 2 := by
  unfold pen slope kpen
  rw [add_sub_right_comm, norm_add_sq_real, real_inner_smul_left]
  field_simp
  ring

theorem pen_change (he : 0 < ε) (x y z : E) :
    pen ε x z = pen ε x y - ⟪slope ε x y, z-y⟫_ℝ + kpen ε * ‖z-y‖ ^ 2 := by
  unfold pen slope kpen
  rw [show x-z = x-y-(z-y) by simp, norm_sub_sq_real, real_inner_smul_left]
  field_simp
  ring

theorem separation (he : 0 < ε) {x y : E} (hy : y ∈ D.inside) {M : ℝ} (hm : 0 < M)
    (h : ∀ z ∈ D.body, pen ε x y - pen ε x z ≤ M * ‖z-y‖) : ‖x-y‖ ≤ M * ε := by
  have hs : ‖slope ε x y‖ ≤ M := by
    apply contact_slope hy (kpen_pos he).le hm
    intro z hz
    linarith only [h z hz, pen_change he x y z]
  rw [slope, norm_smul, Real.norm_of_nonneg (inv_pos.mpr he).le, inv_mul_eq_div] at hs
  exact (div_le_iff₀ he).mp hs

theorem Grid.avg_pen (G : Grid D I A) {i : I} {a : A} (hi : G.active i)
    (ha : G.admissible i a) (he : 0 < ε) (y : E) :
    G.avg i a (fun j => pen ε (G.pos j) y) =
      pen ε (G.pos i) y + ⟪slope ε (G.pos i) y, G.w i a⟫_ℝ + kpen ε * G.moment i a := by
  have eq (j : Fin 3) : pen ε (G.pos (G.next i a j)) y =
      pen ε (G.pos i) y + ⟪slope ε (G.pos i) y, G.z i a j⟫_ℝ + kpen ε * ‖G.z i a j‖^2 := by
    simpa only [z, add_sub_cancel] using pen_add he (G.pos i) y (G.z i a j)
  simp only [avg, eq, mul_add, Finset.sum_add_distrib, G.weighted_const hi ha,
    G.dot_w, moment, Finset.mul_sum, mul_left_comm (kpen ε)]

end
end Finsler.RegularError
