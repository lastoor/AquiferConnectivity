import ConicImprove.StaticGeometry

/-!
# Exact integral-control and variational values of the stretched field

Velocity constraints are imposed almost everywhere on integral paths,
not just at knots of a polygonal route. All hypotheses of `StaticData`
are derived, including the two inequalities at quadratic contacts.
-/

namespace Finsler.Completion.Ellipsoid.Shape
open scoped InnerProductSpace Interval
open RegularError (Viscosity)
open MeasureTheory
noncomputable section
variable (D : Shape)

def value (x : E) := Radial.value (D.A x)

theorem value_on {x : E} (hx : x ∈ D.domain.inside) : D.value x = 1 - ‖D.A x‖ :=
  Radial.value_on (D.to_reference (D.domain.incl hx))

theorem value_lip (x y : E) : |D.value x - D.value y| ≤ 1 * ‖x-y‖ := by
  apply (Radial.value_lip _ _).trans
  rw [← map_sub]
  exact mul_le_mul_of_nonneg_left (D.shrink _) zero_le_one

/-- A single outward segment achieves the value from every interior point. -/
theorem outward {x : E} (hx : x ∈ D.domain.inside) : D.value x ∈ D.field.times x := by
  obtain ⟨q,hq,he⟩ := Radial.radial (D.A x)
  have h0 : 0 ≤ D.value x := Radial.intrinsic.nonneg _
  refine ⟨x + D.value x • D.S q,?_,straight h0 ?_⟩
  · intro hy
    have h := (D.inside _).mp hy
    rw [map_add,map_smul,AS,Radial.radial_norm hq he h0,D.value_on hx] at h
    linarith only [h]
  · intro s hs _
    rw [D.mem_iff,map_add,map_smul,AS]
    apply Radial.emits hq
    rw [Radial.radial_norm hq he hs,add_smul,← he]

/-- The speed constraint survives integration under a fixed linear map. -/
theorem duration {K : E → Set E} {x y : E} {T : ℝ} (h : Reaches K x y T)
    (hv : ∀ z v, v ∈ K z → ‖D.A v‖ ≤ 1) :
    ‖D.A y‖ ≤ ‖D.A x‖ + T := by
  obtain ⟨ht,v,hv',ha,he⟩ := h
  have hm : ∀ᵐ s : ℝ, s ∈ Ι 0 T → ‖D.A (v s)‖ ≤ 1 :=
    ha.mono (fun _ h' hs => hv _ _ (h' hs))
  have hn := intervalIntegral.norm_integral_le_of_norm_le_const_ae
    (f := fun s => D.A (v s)) hm
  rw [D.A.intervalIntegral_comp_comm hv', sub_zero, abs_of_nonneg ht, one_mul] at hn
  rw [he,map_add]
  exact (norm_add_le _ _).trans (add_le_add le_rfl hn)

/-- One proof for the physical controls, their isotropic completion, and
every intermediate choice obeying the same speed bound. -/
theorem integral_value {K : E → Set E} (inc : ∀ z, D.field.K z ⊆ K z)
    (hv : ∀ z v, v ∈ K z → ‖D.A v‖ ≤ 1) (x : E) :
    IsLeast {T | ∃ y, y ∉ D.domain.inside ∧ Reaches K x y T} (D.value x) := by
  by_cases hx : x ∈ D.domain.inside
  · refine ⟨?_,?_⟩
    · obtain ⟨y,hy,ht,v,hi,ha,he⟩ := D.outward hx
      exact ⟨y,hy,ht,v,hi,ha.mono (fun _ h hs => inc _ (h hs)),he⟩
    · rintro T ⟨y,hy,h⟩
      have h1 : 1 ≤ ‖D.A y‖ := le_of_not_gt (fun h' => hy ((D.inside y).mpr h'))
      rw [D.value_on hx]
      linarith only [D.duration h hv,h1]
  · have h0 : D.value x = 0 := Radial.value_zero _ hx
    rw [h0]
    refine ⟨⟨x,hx,le_rfl,fun _ => 0,intervalIntegrable_const,?_,?_⟩,?_⟩
    · apply Filter.Eventually.of_forall
      intro s hs
      simp at hs
    · simp
    · rintro t ⟨_,_,h⟩; exact h.1

theorem exit_eq : D.field.exit = D.value := by
  funext x
  exact (D.integral_value (K:=D.field.K) (fun _ => Set.Subset.rfl) D.speed x).csInf_eq

/-- Even for the larger class of integral controls with completed velocities
the infimum is attained and equals the original, uncompleted exit time. -/
theorem filled_integral (x : E) :
    IsLeast {T | ∃ y, y ∉ D.domain.inside ∧
      Reaches (fun z => fill (D.field.K z) 1) x y T} (D.field.exit x) := by
  rw [exit_eq]
  exact D.integral_value (fun _ _ h => subset_convexHull ℝ _ (Or.inl h)) D.filled_speed x

private theorem contact_shift (y z p : E) (C : ℝ) (hc : 0 ≤ C) :
    ⟪p, D.S z-y⟫_ℝ = ⟪D.S p, z-D.A y⟫_ℝ ∧
    C * ‖D.S z-y‖^2 ≤ (C*D.k^2) * ‖z-D.A y‖^2 := by
  have ht : D.S z-y = D.S (z-D.A y) := by rw [map_sub,SA]
  rw [ht]
  refine ⟨axis_self _ _ _,?_⟩
  have h := pow_le_pow_left₀ (norm_nonneg _) (D.stretch (z-D.A y)) 2
  rw [mul_pow] at h
  rw [mul_assoc]; exact mul_le_mul_of_nonneg_left h hc

theorem intrinsic : Intrinsic D.field D.value 1 where
  nonneg _ := Radial.intrinsic.nonneg _
  zero x hx := Radial.value_zero (D.A x) hx
  lip := D.value_lip
  upper y hy p C hc test := by
    rw [D.support_eq, map_neg]
    apply Radial.intrinsic.upper (D.A y) hy (D.S p) (C*D.k^2) (mul_nonneg hc (sq_nonneg _))
    intro z hz
    obtain ⟨he,hb⟩ := D.contact_shift y z p C hc
    have h := test _ (D.from_reference hz)
    rw [he,value,AS] at h
    exact h.trans (add_le_add le_rfl hb)
  lower y hy p C hc test := by
    rw [D.support_eq, map_neg]
    apply Radial.intrinsic.lower (D.A y) hy (D.S p) (C*D.k^2) (mul_nonneg hc (sq_nonneg _))
    intro z hz
    obtain ⟨he,hb⟩ := D.contact_shift y z p C hc
    have h := test _ (D.from_reference hz)
    rw [he,value,AS] at h
    exact (sub_le_sub_left hb _).trans h

theorem static_data : StaticData D.field 1 where
  Vpos := D.pos
  Pnn := zero_le_one
  reachable x hx := ⟨_, D.outward hx⟩
  lip := by rw [D.exit_eq]; exact fun x _ y _ => D.value_lip x y
  upper := by rw [D.exit_eq]; exact D.intrinsic.upper
  lower := by rw [D.exit_eq]; exact D.intrinsic.lower

theorem radius : StaticData.radius D.field.V 1 = 1 := by
  rw [StaticData.radius, if_neg one_ne_zero, div_one, min_eq_right (show 1 ≤ D.field.V from D.ge)]

def Q := D.field.completed zero_lt_one (show 1 ≤ D.field.V from D.ge)

theorem unique : ∀ v, Viscosity D.Q v → D.field.exit = v :=
  (D.static_data.intrinsic.exact_completion zero_lt_one
    (show 1 ≤ D.field.V from D.ge) (by norm_num)).2

/-- Equality with the regular path integral. -/
theorem path_eq : D.field.exit = D.Q.pathValue :=
  D.unique _ (D.Q.path_viscosity (completed_subadditive _ _))

/-- No reachability, Lipschitz, viscosity, grid or stencil assumptions remain.
The unit ball is the maximal radius in the completion certificate. -/
theorem static_3d {h : ℝ} (hh : 0 < h) (c : ℕ) :
    D.field.exit = D.Q.pathValue ∧ (∀ v, Viscosity D.Q v → D.field.exit = v) ∧
    ∃ L U, Regular.Cartesian.ConstructedResult D.Q
      (fun x _ => gauge_fill_subadd (D.field.K x) zero_lt_one) hh c D.field.exit L U :=
  ⟨D.path_eq,D.unique,(automatic_conic_fast_marching D.static_data.intrinsic
    zero_lt_one (show 1 ≤ D.field.V from D.ge) (by norm_num) hh c).2.2⟩

/-- The same completed gauge as regular analytic input. -/
def data : Regular.Data where
  Ω := D.Ω
  nonempty := D.nonempty
  bounded := D.bounded
  isOpen := D.isOpen
  convex := D.convex
  F := D.Q.F
  m := D.Q.m
  M := D.Q.M
  L := D.Q.L
  mpos := D.Q.mpos
  order := one_div_le_one_div_of_le zero_lt_one D.ge
  Lnn := D.Q.Lnn
  convex_cost x hx := by
    refine ⟨convex_univ,?_⟩
    intro v _ w _ a b ha hb _
    have h := gauge_fill_subadd (D.field.K x) zero_lt_one (a • v) (b • w)
    change D.Q.F x (a • v + b • w) ≤ D.Q.F x (a • v) + D.Q.F x (b • w) at h
    rw [D.Q.hom x hx a ha,D.Q.hom x hx b hb] at h
    exact h
  hom := D.Q.hom
  lower := D.Q.lower
  upper := D.Q.upper
  spatial := D.Q.spatial

theorem ratio : D.data.M / D.data.m = D.k := by
  change (1:ℝ)/1 / (1 / D.k) = _
  simp

end
end Finsler.Completion.Ellipsoid.Shape
