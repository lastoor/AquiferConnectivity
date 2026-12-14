import ConicImprove.Boundary

/-!
# Obstacles cannot be ignored at a conic point target

If the domain excludes a ball around the segment midpoint, the
discriminant loses at least `4 k r²`. This can make a target unreachable
even for a displacement strictly inside the cone. The proof constrains
every integral trajectory at the half-time point; a route need not use
straight segments or visit a prescribed intermediate point.
-/

noncomputable section
namespace ConicImprove.Boundary
open Finsler.Completion
open Finsler.Completion.Kropina (e norm_e)
open scoped InnerProductSpace Interval
open MeasureTheory

variable {strict : Bool} {B T : ℝ} {D : Set E} {x y : E}

private theorem interval_speed {v : ℝ → E} {a b : ℝ}
    (hi : IntervalIntegrable v volume 0 T)
    (ha : ∀ᵐ t : ℝ, t ∈ Ι 0 T → Sheet strict B (v t))
    (h0 : 0 ≤ a) (hab : a ≤ b) (ht : b ≤ T) :
    ‖(∫ t in a..b, v t) - (b-a) • (B • e)‖ ≤ b-a := by
  have hT := h0.trans (hab.trans ht)
  have hint : IntervalIntegrable v volume a b := by
    apply hi.mono_set
    rw [Set.uIcc_of_le hab,Set.uIcc_of_le hT]
    exact Set.Icc_subset_Icc h0 ht
  have hm : ∀ᵐ s : ℝ, s ∈ Ι a b → ‖v s - B • e‖ ≤ 1 := by
    rw [Set.uIoc_of_le hab]
    rw [Set.uIoc_of_le hT] at ha
    exact ha.mono (fun _ h' hs => (h' (Set.Ioc_subset_Ioc h0 ht hs)).1.le)
  have hh := intervalIntegral.norm_integral_le_of_norm_le_const_ae
    (f:=fun t => v t - B • e) hm
  rw [intervalIntegral.integral_sub hint intervalIntegrable_const,
    intervalIntegral.integral_const,abs_of_nonneg (sub_nonneg.mpr hab),one_mul] at hh
  exact hh

def mid (x y : E) := x + (1/2 : ℝ) • (y-x)

/-- The unused squared navigation budget bounds the midpoint excursion. -/
theorem Travel.halftime (h : Travel strict B D x y T) :
    ∃ z ∈ D, 4 * ‖z - mid x y‖^2 + ‖(y-x) - T • (B • e)‖^2 ≤ T^2 := by
  obtain ⟨ht,v,hi,ha,hd,he⟩ := h
  have h0 : 0 ≤ T/2 := by positivity
  have h1 : T/2 ≤ T := half_le_self ht
  have hl := interval_speed hi ha le_rfl h0 h1
  have hr := interval_speed hi ha h0 h1 le_rfl
  rw [sub_zero] at hl
  rw [show T-T/2 = T/2 by ring] at hr
  have hl' : IntervalIntegrable v volume 0 (T/2) := by
    apply hi.mono_set
    rw [Set.uIcc_of_le h0,Set.uIcc_of_le ht]
    exact Set.Icc_subset_Icc le_rfl h1
  have hr' : IntervalIntegrable v volume (T/2) T := by
    apply hi.mono_set
    rw [Set.uIcc_of_le h1,Set.uIcc_of_le ht]
    exact Set.Icc_subset_Icc h0 le_rfl
  let p := ∫ t in (0:ℝ)..T/2, v t
  let q := ∫ t in (T/2)..T, v t
  let a := p - (T/2) • (B • e)
  let b := q - (T/2) • (B • e)
  have h2 : y = x + (p+q) :=
    he.trans (congrArg (x + ·) (intervalIntegral.integral_add_adjacent_intervals hl' hr').symm)
  have hs : y-x - T • (B • e) = a+b := by rw [h2]; unfold a b; module
  have hm : (2:ℝ) • ((x+p) - mid x y) = a-b := by rw [h2]; unfold a b mid; module
  have hn : ‖a-b‖^2 = 4 * ‖x+p-mid x y‖^2 := by
    rw [← hm,norm_smul,Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 2)]
    ring
  have hL : ‖a‖^2 ≤ (T/2)^2 := pow_le_pow_left₀ (norm_nonneg _) hl 2
  have hR : ‖b‖^2 ≤ (T/2)^2 := pow_le_pow_left₀ (norm_nonneg _) hr 2
  refine ⟨x+p,hd _ ⟨h0,h1⟩,?_⟩
  rw [hs,← hn,norm_sub_sq_real,norm_add_sq_real]
  linarith only [hL,hR]

/-- Obstacle exclusion is global: no locally chosen detour can evade it. -/
theorem Travel.obstacle {r : ℝ} (h : Travel strict B D x y T) (hB : 1 < B)
    (hr : 0 ≤ r) (hole : ∀ z ∈ D, r ≤ ‖z - mid x y‖) :
    (proj B (y-x) - k B * T)^2 + 4 * k B * r^2 ≤ disc B (y-x) := by
  obtain ⟨z,hz,hl⟩ := h.halftime
  have hm := pow_le_pow_left₀ hr (hole _ hz) 2
  have hh : 4 * r^2 ≤ T^2 - ‖(y-x) - T • (B • e)‖^2 := by linarith only [hm,hl]
  have hn := mul_le_mul_of_nonneg_left hh (k_pos hB).le
  rw [← defect hB h.1] at hn
  linarith only [hn]

theorem obstruction {r : ℝ} (strict : Bool) (hB : 1 < B) (hr : 0 ≤ r)
    (hole : ∀ z ∈ D, r ≤ ‖z - mid x y‖)
    (hcut : disc B (y-x) < 4 * k B * r^2) :
    ¬∃ T, Travel strict B D x y T := by
  rintro ⟨T,h⟩
  have hu := h.obstacle hB hr hole
  linarith only [sq_nonneg (proj B (y-x) - k B * T), hu,hcut]

theorem obstacle_lower {r : ℝ} (h : Travel strict B D x y T) (hB : 1 < B)
    (hr : 0 ≤ r) (hole : ∀ z ∈ D, r ≤ ‖z - mid x y‖) :
    (proj B (y-x) - Real.sqrt (disc B (y-x) - 4*k B*r^2)) / k B ≤ T := by
  have hu := h.obstacle hB hr hole
  have hi := Real.sqrt_le_sqrt (le_sub_iff_add_le.mpr hu)
  rw [Real.sqrt_sq_eq_abs] at hi
  rw [div_le_iff₀ (k_pos hB)]
  linarith only [(le_abs_self _).trans hi]

/-- A single forbidden point on the grazing segment suffices. -/
theorem grazing_blocked (strict : Bool) (hB : 1 < B) (hg : disc B (y-x) = 0)
    (hole : mid x y ∉ D) : ¬∃ T, Travel strict B D x y T := by
  rintro ⟨T,h⟩
  obtain ⟨z,hz,hm⟩ := h.halftime
  have hd := defect hB h.1 (y-x)
  rw [hg] at hd
  have hn : 0 < T^2 - ‖(y-x) - T • (B • e)‖^2 := by
    have h1 : z ≠ mid x y := by rintro he; exact hole (he ▸ hz)
    have hp := sq_pos_of_pos (norm_sub_pos_iff.mpr h1)
    linarith only [hm,hp]
  linarith only [hd,mul_pos (k_pos hB) hn,sq_nonneg (proj B (y-x) - k B * T)]


/-- A bounded example. The axial target is strictly reachable in the
unit ball about the midpoint; punching out its inner third makes it
unreachable even when grazing directions are allowed. -/
def shell : Set E := {z | ‖z - mid 0 e‖ ∈ Set.Icc (1/3 : ℝ) 1}

theorem obstacle_example :
    (0:E) ∈ shell ∧ e ∈ shell ∧
    IsLeast {T | Travel true 2 (Metric.closedBall (mid 0 e) 1) 0 e T} (1/3) ∧
    (¬∃ T, Travel false 2 shell 0 e T) := by
  have h0 : ‖(0:E) - mid 0 e‖ = 1/2 := by norm_num [mid,norm_smul,norm_e]
  have h1 : ‖e - mid 0 e‖ = 1/2 := by
    rw [show e - mid 0 e = (1/2:ℝ) • e by unfold mid; module]
    norm_num [norm_smul,norm_e]
  have ha : (0:E) ∈ shell := by rw [shell,Set.mem_setOf,h0]; norm_num
  have hb : e ∈ shell := by norm_num [shell,h1]
  have hv : Visible (Metric.closedBall (mid 0 e) 1) 0 e := by
    apply visible_of_convex (convex_closedBall _ _)
    · rw [Metric.mem_closedBall, dist_eq_norm]; exact ha.2
    · rw [Metric.mem_closedBall, dist_eq_norm]; exact hb.2
  have hp : proj 2 (e-0) = 2 := by
    rw [proj,sub_zero,real_inner_self_eq_norm_sq,norm_e]; norm_num
  have hd : disc 2 (e-0) = 1 := by
    rw [disc,hp]
    norm_num [k,norm_e]
  have hf : Feasible true 2 (e-0) := by rw [Feasible,hp,hd]; norm_num [Test]
  have he : e ≠ 0 := norm_ne_zero_iff.mp (by rw [norm_e]; norm_num)
  have hs := (point_target (by norm_num : (1:ℝ) < 2) hv he).2 hf
  rw [root,hp,hd] at hs
  refine ⟨ha,hb,?_,?_⟩
  · norm_num [k] at hs
    exact hs
  · apply obstruction false (by norm_num) (by norm_num : (0:ℝ) ≤ 1/3) (fun _ hz => hz.1)
    rw [hd]
    norm_num [k]

end ConicImprove.Boundary
