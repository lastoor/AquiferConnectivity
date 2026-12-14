import Completion.Transfer

/-!
# Static comparison and equality of continuum values

The proof uses a compact two-point maximum. At an interior maximum a
strict rescaling creates a gap larger than the spatial error of the
gauge. No uniqueness or comparison principle is assumed.
-/

namespace Finsler.Completion
open scoped InnerProductSpace
open Finsler.RegularError (Domain Gauge Viscosity kpen kpen_pos pen pen_add
  pen_change pen_self pen_nonneg pen_young slope separation close_left)
noncomputable section
variable {D : Domain} {Q : Gauge D} {u v : E → ℝ} {t ε : ℝ}

/-- Exclusion of an interior maximum of the doubled functional. -/
theorem no_interior (su : Viscosity Q u) (sv : Viscosity Q v)
    (ht : 0 < t) (ht' : t < 1) (he : 0 < ε) (hsmall : Q.L * Q.M * ε < t * Q.m)
    {x y : E} (hx : x ∈ D.inside) (hy : y ∈ D.inside)
    (mx : ∀ z ∈ D.body, (1-t) * u z - pen ε z y ≤ (1-t) * u x - pen ε x y)
    (my : ∀ z ∈ D.body, pen ε x y - pen ε x z ≤ v z - v y) : False := by
  have ht0 : 0 < 1-t := sub_pos.mpr ht'
  have hsep := separation he hy Q.Mpos
    (fun z hz => (my z hz).trans (abs_le.mp (sv.lip z y)).2)
  let p := slope ε x y
  have test : ∀ z ∈ D.body, ⟪p,z-y⟫_ℝ - kpen ε * ‖z-y‖^2 ≤ v z - v y := by
    intro z hz
    unfold p
    linarith only [my z hz, pen_change he x y z]
  obtain ⟨w,_,hw⟩ := sv.lower y hy p (kpen ε) (kpen_pos he).le test
    (t * Q.m - Q.L * Q.M * ε) (sub_pos.mpr hsmall)
  have test' : ∀ z ∈ D.body, u z - u x ≤
      ⟪(1-t)⁻¹ • p,z-x⟫_ℝ + kpen ε / (1-t) * ‖z-x‖^2 := by
    intro z hz
    rw [real_inner_smul_left]
    apply le_of_mul_le_mul_left _ ht0
    rw [mul_add, ← mul_assoc, mul_inv_cancel₀ ht0.ne', ← mul_assoc (1-t),
      mul_div_cancel₀ _ ht0.ne']
    have h := pen_add he x y (z-x)
    rw [add_sub_cancel] at h
    unfold p
    linarith only [mx z hz, h]
  have hdir := su.upper x hx _ _ (div_nonneg (kpen_pos he).le ht0.le) test' w
  rw [real_inner_smul_left] at hdir
  have hdual := mul_nonneg ht0.le hdir
  rw [mul_add, ← mul_assoc (1-t) (_⁻¹), mul_inv_cancel₀ ht0.ne'] at hdual
  have hvar : Q.F x w - Q.F y w ≤ Q.L * Q.M * ε * ‖w‖ := by
    refine (abs_le.mp (Q.spatial x (D.incl hx) y (D.incl hy) w)).2.trans ?_
    rw [mul_assoc Q.L Q.M ε]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsep Q.Lnn) (norm_nonneg _)
  linarith only [hw, hdual, hvar, mul_le_mul_of_nonneg_left (Q.lower x (D.incl hx) w) ht.le]

theorem penalized_compare (su : Viscosity Q u) (sv : Viscosity Q v)
    (ht : 0 < t) (ht' : t < 1) (he : 0 < ε) (hsmall : Q.L * Q.M * ε < t * Q.m)
    (z : E) (hz : z ∈ D.body) :
    (1-t)*u z ≤ v z + ε * (Q.M^2 / 2) := by
  let f : E × E → ℝ := fun q => (1-t)*u q.1 - v q.2 - pen ε q.1 q.2
  have hc : Continuous f := by
    exact ((continuous_const.mul (su.continuous.comp continuous_fst)).sub
      (sv.continuous.comp continuous_snd)).sub
      (continuous_const.mul ((continuous_fst.sub continuous_snd).norm.pow 2))
  obtain ⟨⟨x,y⟩, ⟨hx,hy⟩, hm⟩ := (D.compact.prod D.compact).exists_isMaxOn
    ⟨(z,z),hz,hz⟩ hc.continuousOn
  have hm' (r s : E) (hr : r ∈ D.body) (hs : s ∈ D.body) :
      (1-t)*u r - v s - pen ε r s ≤ (1-t)*u x - v y - pen ε x y :=
    hm (show (r,s) ∈ D.body ×ˢ D.body from ⟨hr,hs⟩)
  have hzz := hm' z z hz hz
  rw [pen_self] at hzz
  by_cases hxi : x ∈ D.inside
  · by_cases hyi : y ∈ D.inside
    · exact False.elim (no_interior su sv ht ht' he hsmall hxi hyi
        (fun r hr => by linarith only [hm' r y hr hy])
        (fun s hs => by linarith only [hm' x s hx hs]))
    · have h := (abs_le.mp (su.lip x y)).2
      rw [su.zero y hyi, sub_zero] at h
      rw [sv.zero y hyi] at hzz
      linarith only [hzz, h, pen_young he Q.M x y, mul_nonneg ht.le (su.nonneg x)]
  · rw [su.zero x hxi] at hzz
    linarith only [hzz, sv.nonneg y, pen_nonneg he x y,
      mul_nonneg he.le (div_nonneg (sq_nonneg Q.M) (show (0:ℝ) ≤ 2 by norm_num))]

/-- Comparison for the regular quadratic-test hypotheses; no independent
viscosity-comparison theorem or existence of a convergent mesh sequence
is used. -/
theorem compare (su : Viscosity Q u) (sv : Viscosity Q v) (z : E) : u z ≤ v z := by
  by_cases hz : z ∈ D.inside
  · have h : u z ≤ v z + 0 * u z := by
      apply close_left (su.nonneg z) zero_lt_one
      intro t ht ht'
      have hp : 0 < Q.L * Q.M + 1 := by
        linarith only [mul_nonneg Q.Lnn Q.Mpos.le]
      have hr := div_pos (mul_pos ht Q.mpos) hp
      have h' : (1-t)*u z ≤ v z + 0*(Q.M^2/2) := by
        apply close_left (by positivity) hr
        intro ε he he'
        have hl := (lt_div_iff₀ hp).mp he'
        exact penalized_compare su sv ht ht' he (by linarith only [hl,he]) z (D.incl hz)
      linarith only [h']
    simpa using h
  · rw [su.zero z hz, sv.zero z hz]

theorem unique (su : Viscosity Q u) (sv : Viscosity Q v) : u = v :=
  funext fun z => le_antisymm (compare su sv z) (compare sv su z)

/-- §5. Provided the intrinsic conic exit value is Lipschitz and satisfies
its own supporting-Hamiltonian tests, it is *the unique* completed
regular solution in the stated class. This does not assert that paths
are unchanged. -/
theorem Intrinsic.exact_completion {B : Field D} {P a : ℝ}
    (su : Intrinsic B u P) (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1) :
    Viscosity (B.completed ha hav) u ∧
    ∀ v, Viscosity (B.completed ha hav) v → u = v := by
  have hv := su.transfer ha hav hP
  exact ⟨hv, fun _ hw => unique hv hw⟩

end
end Finsler.Completion
