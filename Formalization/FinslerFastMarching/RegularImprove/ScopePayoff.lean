import Geometry.AdaptiveSolve

/-!
# Nonconstant boundary fees: the continuum value

The payoff is prescribed in physical units, not as a shift chosen after
solving. We charge it once, at the terminal point of an exit journey.
An extension to all of space specifies how an exterior stencil vertex
is charged. Compatibility p ≤ m is non-strict: data need not be smooth.

This extends the straight-chord construction of RegularError.Route and
its first-contact argument. Only the input gauge and the Lipschitz bound
on the fee are used, not an assumed viscosity solution.
-/

noncomputable section
namespace Finsler.Regular.Dirichlet

open Finsler.RegularError MeasureTheory Filter Set
open scoped Topology InnerProductSpace
variable {D : Domain} {Q : Gauge D} {x y w : E} {r : ℝ}

structure Payoff (Q : Gauge D) where
  fee : E → ℝ
  p : ℝ
  cap : ℝ
  pnn : 0 ≤ p
  compatible : p ≤ Q.m
  order : Q.m ≤ Q.M
  nonneg : ∀ x, 0 ≤ fee x
  bounded : ∀ x, fee x ≤ cap
  lip : ∀ x y, |fee x - fee y| ≤ p * ‖x-y‖

namespace Payoff
variable (g : Payoff Q)

theorem fee_diff (x y : E) : g.fee x - g.fee y ≤ g.p * ‖x-y‖ :=
  (abs_le.mp (g.lip x y)).2

theorem cap_nn : 0 ≤ g.cap := (g.nonneg 0).trans (g.bounded 0)

theorem p_le : g.p ≤ Q.M := g.compatible.trans g.order

inductive Route : E → ℝ → Prop
  | stop (x : E) (he : x ∉ D.inside) : Route x (g.fee x)
  | step (x y : E) (hx : x ∈ D.inside) (hy : y ∈ D.body) {c : ℝ}
      (tail : Route y c) : Route x (Q.fare x y + c)

def tickets (x : E) : Set ℝ := {c | g.Route x c}

def polyValue (x : E) : ℝ := sInf (g.tickets x)

theorem tickets_ne (x : E) : (g.tickets x).Nonempty := by
  by_cases hx : x ∈ D.inside
  · obtain ⟨y, hy, he, _⟩ := D.near x hx
    exact ⟨_, Route.step x y hx hy (Route.stop y he)⟩
  · exact ⟨_, Route.stop x hx⟩

theorem route_fee {c : ℝ} (h : g.Route x c) : g.fee x ≤ c := by
  induction h with
  | stop => exact le_rfl
  | step x y hx _ _ ih =>
    have h1 := (g.fee_diff x y).trans
      (mul_le_mul_of_nonneg_right g.compatible (norm_nonneg _))
    rw [norm_sub_rev] at h1
    linarith only [h1, ih, Q.fare_lower (D.incl hx) y]

theorem tickets_bdd (x : E) : BddBelow (g.tickets x) :=
  ⟨g.fee x, fun _ h => g.route_fee h⟩

theorem poly_fee (x : E) : g.fee x ≤ g.polyValue x :=
  le_csInf (g.tickets_ne x) (fun _ h => g.route_fee h)

theorem poly_nn (x : E) : 0 ≤ g.polyValue x := (g.nonneg x).trans (g.poly_fee x)

theorem poly_le {c : ℝ} (h : g.Route x c) : g.polyValue x ≤ c :=
  csInf_le (g.tickets_bdd x) h

theorem poly_stop (hx : x ∉ D.inside) : g.polyValue x = g.fee x :=
  (g.poly_le (.stop x hx)).antisymm (g.poly_fee x)

theorem approx_route (x : E) {η : ℝ} (hη : 0 < η) :
    ∃ c, g.Route x c ∧ c < g.polyValue x + η :=
  exists_lt_of_csInf_lt (g.tickets_ne x) (lt_add_of_pos_right _ hη)

theorem poly_prepend (hx : x ∈ D.inside) (hy : y ∈ D.body) :
    g.polyValue x ≤ Q.fare x y + g.polyValue y := by
  apply le_of_forall_pos_le_add
  intro η hη
  obtain ⟨c, route, h⟩ := g.approx_route y hη
  linarith only [h, g.poly_le (.step x y hx hy route)]

theorem poly_drop (hx : x ∈ D.body) (hy : y ∈ D.body) :
    g.polyValue x - g.polyValue y ≤ Q.fare x y := by
  by_cases hi : x ∈ D.inside
  · linarith only [g.poly_prepend hi hy]
  · have h := (g.fee_diff x y).trans
      (mul_le_mul_of_nonneg_right g.compatible (norm_nonneg _))
    rw [norm_sub_rev] at h
    linarith only [g.poly_stop hi, g.poly_fee y, h, Q.fare_lower hx y]

theorem poly_diff (hx : x ∈ D.body) (hy : y ∈ D.body) :
    g.polyValue x - g.polyValue y ≤ Q.M * ‖x-y‖ := by
  rw [norm_sub_rev]
  exact (g.poly_drop hx hy).trans (Q.fare_M _ _)

theorem poly_lip (hx : x ∈ D.body) (hy : y ∈ D.body) :
    |g.polyValue x - g.polyValue y| ≤ Q.M * ‖x-y‖ := by
  have h := g.poly_diff hy hx
  rw [norm_sub_rev] at h
  exact abs_le.mpr ⟨by linarith only [h], g.poly_diff hx hy⟩

theorem poly_cont : ContinuousOn g.polyValue D.body := by
  have h : LipschitzOnWith ⟨Q.M,Q.Mpos.le⟩ g.polyValue D.body := by
    apply LipschitzOnWith.of_dist_le_mul
    intro x hx y hy
    rw [Real.dist_eq, dist_eq_norm]
    exact g.poly_lip hx hy
  exact h.continuousOn

theorem first_exit (hsub : Q.Subadditive) (hy : y ∈ D.inside)
    (hball : ∀ z : E, ‖z-y‖ ≤ r → z ∈ D.inside)
    {c : ℝ} (route : g.Route x c) (hx : ‖x-y‖ < r) :
    ∃ z ∈ D.body, ‖z-y‖ = r ∧
      Q.F y (z-x) ≤ (1 + Q.L / Q.m * r) * (c - g.polyValue z) := by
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
    · obtain ⟨t, ⟨ht, ht'⟩, he⟩ := Gauge.cuts_sphere hx (le_of_not_gt hwr)
      let z := x + t • (w-x)
      have hz : z ∈ D.inside := hball z he.le
      refine ⟨z, D.incl hz, he, ?_⟩
      have hslice : Q.fare x z ≤ Q.fare x w + c - g.polyValue z := by
        linarith only [Q.fare_split (y := w) (D.incl hx') (D.incl hz) ht ht' rfl,
          g.poly_prepend hz hw, g.poly_le tail]
      exact (Q.frozen_chord (D.incl hy) (D.incl hx') hx.le z).trans
        (mul_le_mul_of_nonneg_left hslice hfac)

theorem poly_upper (y : E) (hy : y ∈ D.inside) (p : E) (K : ℝ) (hk : 0 ≤ K)
    (h : ∀ z ∈ D.body, g.polyValue z - g.polyValue y ≤ ⟪p, z-y⟫_ℝ + K * ‖z-y‖^2)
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
  have h3 := g.poly_prepend hy hmem
  have h4 := mul_lt_mul_of_pos_left ((lt_div_iff₀ hv').mp hs) ht
  linarith only [h1, h2, h3, h4]

theorem poly_lower (hsub : Q.Subadditive) (y : E) (hy : y ∈ D.inside) (p : E)
    (K : ℝ) (hk : 0 ≤ K)
    (h : ∀ z ∈ D.body, ⟪p, z-y⟫_ℝ - K * ‖z-y‖^2 ≤ g.polyValue z - g.polyValue y)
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
  obtain ⟨c, route, hc⟩ := g.approx_route y (sq_pos_of_pos hr)
  obtain ⟨z, hz, he, hf⟩ := g.first_exit hsub hy hball route (by simpa using hr)
  refine ⟨z-y, he ▸ hr, ?_⟩
  have hu := g.poly_diff (D.incl hy) hz
  rw [norm_sub_rev, he] at hu
  have hl := h z hz
  rw [he] at hl ⊢
  have hpref : c - g.polyValue z ≤ (Q.M + 1) * r := by
    linarith only [hu, hc, mul_lt_mul_of_pos_left hr1 hr]
  have hcost := mul_le_mul_of_nonneg_left hpref (mul_nonneg (div_nonneg Q.Lnn Q.mpos.le) hr.le)
  have hfinal := mul_lt_mul_of_pos_right ((lt_div_iff₀ hC).mp hrη) hr
  unfold C at hfinal
  linarith only [hf, hcost, hfinal, hc, hl]


theorem arc_slope_bound (P : Arc D) {x z : ℝ} (hx : x ∈ Icc (0 : ℝ) 1)
    (hz : z ∈ Icc (0 : ℝ) 1) (h : x < z) :
    _root_.slope (fun s => g.polyValue (P.γ 0) - g.polyValue (P.γ s)) x z ≤
      Q.F (P.γ x) (_root_.slope P.γ x z) + Q.L * (z-x) * ‖_root_.slope P.γ x z‖^2 := by
  have dh := sub_pos.mpr h
  have he : P.γ z - P.γ x = (z-x) • (_root_.slope P.γ x z) := by
    rw [slope_def_module, smul_inv_smul₀ dh.ne']
  have hdrop : g.polyValue (P.γ x) - g.polyValue (P.γ z) ≤
      Q.F (P.γ x) (P.γ z - P.γ x) + Q.L * ‖P.γ z - P.γ x‖^2 := by
    have hfare : g.polyValue (P.γ x) - g.polyValue (P.γ z) ≤ Q.fare (P.γ x) (P.γ z) := by
      exact g.poly_drop (P.mem x hx) (P.mem z hz)
    exact hfare.trans (Q.fare_F _ _)
  rw [he, Q.hom _ (P.mem x hx) _ dh.le, norm_smul, Real.norm_of_nonneg dh.le] at hdrop
  rw [slope_def_field, sub_sub_sub_cancel_left, div_le_iff₀ dh]
  linarith only [hdrop]

theorem arc_drop (hs : Q.Subadditive) (P : Arc D) :
    g.polyValue (P.γ 0) - g.polyValue (P.γ 1) ≤ Q.length P := by
  have hu := g.poly_cont
  refine dini_integral
    (f := fun s => g.polyValue (P.γ 0) - g.polyValue (P.γ s))
    (continuousOn_const.sub (hu.comp P.cont P.mem)) (Q.density_cont hs P)
    (sub_self _) ?_
  intro x hx r hr
  have hxc : x ∈ Icc (0 : ℝ) 1 := ⟨hx.1, hx.2.le⟩
  have hslope := (hasDerivAt_iff_tendsto_slope.mp (P.deriv x hxc)).mono_left
    (nhdsGT_le_nhdsNE x)
  have hF := (Gauge.velocity_cont hs (P.mem x hxc)).continuousAt.tendsto.comp hslope
  have hid : Tendsto (fun z : ℝ => z - x) (𝓝[>] x) (𝓝 0) := by
    simpa only [sub_self, id_eq] using
      (tendsto_id.mono_left (nhdsWithin_le_nhds (s := Ioi x) (a := x))).sub_const x
  have hlim := hF.add ((hid.const_mul Q.L).mul (hslope.norm.pow 2))
  simp only [mul_zero, zero_mul, add_zero, Function.comp_def] at hlim
  apply Eventually.frequently
  filter_upwards [hlim.eventually_lt_const hr, Ioc_mem_nhdsGT hx.2] with z hsmall hz
  exact (g.arc_slope_bound P hxc ⟨hx.1.trans hz.1.le, hz.2⟩ hz.1).trans_lt hsmall


/-- A piecewise C¹ escape path, recording its start and Finsler length plus its terminal fee.
All arcs remain in the closed body; after the last arc the endpoint is
in the body and not in the interior. The degenerate path on the entire
exterior implements the prescribed exterior extension. -/
inductive Journey : E → ℝ → Prop
  | stop (x : E) (he : x ∉ D.inside) : Journey x (g.fee x)
  | join (P : Arc D) (hi : P.γ 0 ∈ D.inside) {c : ℝ}
      (tail : Journey (P.γ 1) c) : Journey (P.γ 0) (Q.length P + c)

/-- The infimum of the actual continuum action to the boundary. -/
def pathValue (x : E) : ℝ := sInf {c | g.Journey x c}

theorem poly_le_path (hs : Q.Subadditive) {c : ℝ} (h : g.Journey x c) :
    g.polyValue x ≤ c := by
  induction h with
  | stop x he => exact (g.poly_stop he).le
  | join P _ _ ih => linarith only [g.arc_drop hs P, ih]

theorem path_of_route (hs : Q.Subadditive) {c : ℝ} (h : g.Route x c) :
    ∃ c', g.Journey x c' ∧ c' ≤ c := by
  induction h with
  | stop x he => exact ⟨_, .stop x he, le_rfl⟩
  | step x y hx hy _ ih =>
    obtain ⟨c', hj, hc⟩ := ih
    let P := lineArc (D.incl hx) hy
    have hx' : P.γ 0 = x := line_start _ _
    have hy' : P.γ 1 = y := line_end _ _
    have hpath : g.Journey x (Q.length P + c') := by
      have hp := Journey.join (g := g) P (hx'.symm ▸ hx) (by rw [hy']; exact hj : g.Journey (P.γ 1) c')
      rwa [hx'] at hp
    exact ⟨_, hpath, add_le_add (Q.line_length hs _ _) hc⟩

theorem pathValue_eq_polyValue (hs : Q.Subadditive) : g.pathValue = g.polyValue := by
  funext x
  have hb : BddBelow {c | g.Journey x c} := ⟨g.polyValue x, fun _ h => g.poly_le_path hs h⟩
  have hn : {c | g.Journey x c}.Nonempty := by
    obtain ⟨c, hc⟩ := g.tickets_ne x
    obtain ⟨c', h, _⟩ := g.path_of_route hs hc
    exact ⟨c', h⟩
  apply le_antisymm
  · apply le_csInf (g.tickets_ne x)
    intro c hc
    obtain ⟨c', h, h'⟩ := g.path_of_route hs hc
    exact (csInf_le hb h).trans h'
  · exact le_csInf hn fun _ h => g.poly_le_path hs h


end Payoff
end Finsler.Regular.Dirichlet
end
