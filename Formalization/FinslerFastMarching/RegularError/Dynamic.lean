import RegularError.Route

/-!
# Dynamic programming at the first exit from a small ball

This proof derives both quadratic viscosity tests from the infimum of
route costs. At a lower contact no limiting minimizer, differentiability
of the gauge, or smoothness of the boundary is needed. The first-exit
argument splits one chord where it crosses the sphere.
-/

namespace Finsler.RegularError.Gauge
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} (Q : Gauge D) {x y w : E} {r : ℝ}

theorem cuts_sphere (hx : ‖x-y‖ < r) (hw : r ≤ ‖w-y‖) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ‖x + t • (w-x) - y‖ = r := by
  let f : ℝ → ℝ := fun t => ‖x + t • (w - x) - y‖
  have hc : Continuous f :=
    ((continuous_const.add (continuous_id.smul continuous_const)).sub continuous_const).norm
  have hle : r ∈ Set.Icc (f 0) (f 1) := by
    simpa [f] using And.intro hx.le hw
  exact intermediate_value_Icc zero_le_one hc.continuousOn hle

/-- A chord inside the small ball can be costed with the frozen gauge at
its center, at relative cost at most 1 + Lr/m. -/
theorem frozen_chord (hy : y ∈ D.body) (hx : x ∈ D.body) (hd : ‖x-y‖ ≤ r) (w : E) :
    Q.F y (w-x) ≤ (1 + Q.L / Q.m * r) * Q.fare x w := by
  have hr := (norm_nonneg _).trans hd
  have h1 := (abs_le.mp (Q.spatial y hy x hx (w-x))).2
  rw [norm_sub_rev y x] at h1
  have h2 := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left hd Q.Lnn) (norm_nonneg (w-x))
  have h3 := mul_le_mul_of_nonneg_left (Q.fare_lower hx w)
    (mul_nonneg (div_nonneg Q.Lnn Q.mpos.le) hr)
  have eq : Q.L / Q.m * r * (Q.m * ‖w-x‖) = Q.L * r * ‖w-x‖ := by
    have := Q.mpos
    field_simp
    ring
  linarith only [Q.fare_major hx w, h1, h2, h3, eq]

theorem first_exit (hsub : Q.Subadditive) (hy : y ∈ D.inside)
    (hball : ∀ z : E, ‖z-y‖ ≤ r → z ∈ D.inside)
    {c : ℝ} (route : Q.Route x c) (hx : ‖x-y‖ < r) :
    ∃ z ∈ D.body, ‖z-y‖ = r ∧
      Q.F y (z-x) ≤ (1 + Q.L / Q.m * r) * (c - Q.polyValue z) := by
  have hr := (norm_nonneg _).trans hx.le
  have hfac := add_nonneg zero_le_one (mul_nonneg (div_nonneg Q.Lnn Q.mpos.le) hr)
  induction route with
  | stop x he => exact (he (hball x hx.le)).elim
  | @step x w hx' hw c tail ih =>
    by_cases hwr : ‖w-y‖ < r
    · obtain ⟨z, hz, hzy, hcost⟩ := ih hwr
      refine ⟨z, hz, hzy, ?_⟩
      have hfa := hsub y (D.incl hy) (z-w) (w-x)
      rw [sub_add_sub_cancel] at hfa
      linarith only [hfa, hcost, Q.frozen_chord (D.incl hy) (D.incl hx') hx.le w]
    · obtain ⟨t, ⟨ht, ht'⟩, he⟩ := cuts_sphere hx (le_of_not_gt hwr)
      let z := x + t • (w-x)
      have hz : z ∈ D.inside := hball z he.le
      refine ⟨z, D.incl hz, he, ?_⟩
      have hslice : Q.fare x z ≤ Q.fare x w + c - Q.polyValue z := by
        linarith only [Q.fare_split (y := w) (D.incl hx') (D.incl hz) ht ht' rfl,
          Q.poly_prepend hz hw, Q.poly_le tail]
      exact (Q.frozen_chord (D.incl hy) (D.incl hx') hx.le z).trans
        (mul_le_mul_of_nonneg_left hslice hfac)

theorem poly_upper (y : E) (hy : y ∈ D.inside) (p : E) (K : ℝ) (hk : 0 ≤ K)
    (h : ∀ z ∈ D.body, Q.polyValue z - Q.polyValue y ≤ ⟪p, z-y⟫_ℝ + K * ‖z-y‖^2)
    (v : E) : 0 ≤ Q.F y v + ⟪p, v⟫_ℝ := by
  by_cases hv : v = 0
  · subst v
    simpa using Q.lower y (D.incl hy) (0 : E)
  have hv' := norm_pos_iff.mpr hv
  by_contra! hn
  have hη := div_pos (neg_pos.mpr hn) hv'
  obtain ⟨t, ht, hmem, hs⟩ := short_step hy hv' (add_nonneg hk Q.Lnn) hη
  have h1 := h _ hmem
  have h2 := Q.fare_F y (y + t • v)
  rw [add_sub_cancel_left, real_inner_smul_right, norm_smul, Real.norm_of_nonneg ht.le] at h1
  rw [add_sub_cancel_left, Q.hom _ (D.incl hy) _ ht.le, norm_smul,
    Real.norm_of_nonneg ht.le] at h2
  have h3 := Q.poly_prepend hy hmem
  have h4 := mul_lt_mul_of_pos_left ((lt_div_iff₀ hv').mp hs) ht
  linarith only [h1, h2, h3, h4]

theorem poly_lower (hsub : Q.Subadditive) (y : E) (hy : y ∈ D.inside) (p : E)
    (K : ℝ) (hk : 0 ≤ K)
    (h : ∀ z ∈ D.body, ⟪p, z-y⟫_ℝ - K * ‖z-y‖^2 ≤ Q.polyValue z - Q.polyValue y)
    (η : ℝ) (hη : 0 < η) :
    ∃ v, 0 < ‖v‖ ∧ Q.F y v + ⟪p, v⟫_ℝ < η * ‖v‖ := by
  obtain ⟨R, hR, hmem⟩ := Metric.isOpen_iff.mp D.isOpen _ hy
  let C := K + 1 + Q.L / Q.m * (Q.M + 1)
  have hC : 0 < C := by
    have := Q.Mpos
    have := Q.mpos
    have := Q.Lnn
    unfold C
    positivity
  obtain ⟨r, hr, hr'⟩ := exists_between (lt_min hR (lt_min zero_lt_one (div_pos hη hC)))
  have hball : ∀ z : E, ‖z-y‖ ≤ r → z ∈ D.inside := by
    intro z hz
    apply hmem
    rw [Metric.mem_ball, dist_eq_norm]
    exact hz.trans_lt (lt_min_iff.mp hr').1
  obtain ⟨hr1, hrη⟩ := lt_min_iff.mp (lt_min_iff.mp hr').2
  obtain ⟨c, route, hc⟩ := Q.approx_route y (sq_pos_of_pos hr)
  obtain ⟨z, hz, he, hf⟩ := Q.first_exit hsub hy hball route (by simpa using hr)
  refine ⟨z-y, he ▸ hr, ?_⟩
  have hu := Q.poly_diff y z
  rw [norm_sub_rev, he] at hu
  have hl := h z hz
  rw [he] at hl ⊢
  have hpref : c - Q.polyValue z ≤ (Q.M + 1) * r := by
    linarith only [hu, hc, mul_lt_mul_of_pos_left hr1 hr]
  have hcost := mul_le_mul_of_nonneg_left hpref (mul_nonneg (div_nonneg Q.Lnn Q.mpos.le) hr.le)
  have hfinal := mul_lt_mul_of_pos_right ((lt_div_iff₀ hC).mp hrη) hr
  unfold C at hfinal
  linarith only [hf, hcost, hfinal, hc, hl]

theorem poly_viscosity (hsub : Q.Subadditive) : Viscosity Q Q.polyValue where
  nonneg := Q.poly_nn
  zero := fun _ => Q.poly_zero
  lip := Q.poly_lip
  upper := Q.poly_upper
  lower := Q.poly_lower hsub

end
end Finsler.RegularError.Gauge
