import RegularError.Contacts
import Mathlib.Analysis.Convex.Topology

/-!
# An auxiliary polygonal representation of exit cost

For the chord from x to y, the fare is the smaller of two upper bounds on
the action of its straight segment. Refining a chord can only decrease
this upper sum. `RegularError.Path` proves that the infimum over *all*
such polygonal routes is precisely the exit distance defined by the
Finsler lengths of Lipschitz curves. No shortest route is assumed to exist.
-/

namespace Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {x y z : E}

/-- A segment from an interior point to the exterior meets the boundary
of the domain. This is the ingredient behind the global zero extension. -/
theorem Domain.cross (hx : x ∈ D.inside) (hy : y ∉ D.inside) :
    ∃ z ∈ D.body, z ∉ D.inside ∧ ‖z - x‖ ≤ ‖y - x‖ := by
  have h : ∃ z ∈ segment ℝ x y, z ∈ D.body ∧ z ∉ D.inside := by
    by_contra! h
    have cover : segment ℝ x y ⊆ D.inside ∪ D.bodyᶜ := by
      intro z hz
      by_cases hz' : z ∈ D.body
      · exact Or.inl (h z hz hz')
      · exact Or.inr hz'
    have hy' : y ∉ D.body := fun hbody => hy (h y (right_mem_segment ..) hbody)
    obtain ⟨z, _, hz, hn⟩ := (convex_segment (𝕜 := ℝ) x y).isPreconnected _ _ D.isOpen
      D.compact.isClosed.isOpen_compl cover ⟨x, left_mem_segment .., hx⟩
      ⟨y, right_mem_segment .., hy'⟩
    exact hn (D.incl hz)
  obtain ⟨z, hz, hb, he⟩ := h
  refine ⟨z, hb, he, ?_⟩
  rw [segment_eq_image'] at hz
  obtain ⟨t, ⟨ht, ht'⟩, rfl⟩ := hz
  rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht]
  exact mul_le_of_le_one_left (norm_nonneg _) ht'

namespace Gauge

variable (Q : Gauge D)

def Subadditive : Prop := ∀ x ∈ D.body, ∀ a b, Q.F x (a + b) ≤ Q.F x a + Q.F x b

def fare (x y : E) : ℝ :=
  min (Q.M * ‖y-x‖) (Q.F x (y-x) + Q.L * ‖y-x‖^2)

theorem fare_major (hx : x ∈ D.body) (y : E) : Q.F x (y-x) ≤ Q.fare x y :=
  le_min (Q.upper _ hx _) (le_add_of_nonneg_right (mul_nonneg Q.Lnn (sq_nonneg _)))

theorem fare_M (x y : E) : Q.fare x y ≤ Q.M * ‖y-x‖ := min_le_left _ _

theorem fare_F (x y : E) : Q.fare x y ≤ Q.F x (y-x) + Q.L * ‖y-x‖^2 := min_le_right _ _

theorem fare_lower (hx : x ∈ D.body) (y : E) : Q.m * ‖y-x‖ ≤ Q.fare x y :=
  (Q.lower _ hx _).trans (Q.fare_major hx y)

theorem fare_nn (hx : x ∈ D.body) (y : E) : 0 ≤ Q.fare x y :=
  (mul_nonneg Q.mpos.le (norm_nonneg _)).trans (Q.fare_lower hx y)

/-- Fares are superadditive along a *single straight segment*, not on
arbitrary triples. The L times squared-length correction pays for freezing
the gauge at the second chord's starting point. -/
theorem fare_split (hx : x ∈ D.body) (hz : z ∈ D.body) {t : ℝ}
    (ht : 0 ≤ t) (ht' : t ≤ 1) (eq : z = x + t • (y-x)) :
    Q.fare x z + Q.fare z y ≤ Q.fare x y := by
  have he1 : z - x = t • (y-x) := by rw [eq, add_sub_cancel_left]
  have he2 : y - z = (1-t) • (y-x) := by rw [eq]; module
  have hd : ‖z-x‖ + ‖y-z‖ = ‖y-x‖ := by
    rw [he1, he2, norm_smul, norm_smul, Real.norm_of_nonneg ht,
      Real.norm_of_nonneg (sub_nonneg.mpr ht')]
    ring
  have hf : Q.F x (z-x) + Q.F x (y-z) = Q.F x (y-x) := by
    rw [he1, he2, Q.hom _ hx _ ht, Q.hom _ hx _ (sub_nonneg.mpr ht')]
    ring
  apply le_min
  · linarith only [Q.fare_M x z, Q.fare_M z y, congrArg (fun q => Q.M * q) hd]
  · have h1 := (abs_le.mp (Q.spatial z hz x hx (y-z))).2
    have h2 := mul_nonneg (mul_nonneg Q.Lnn (norm_nonneg (z-x))) (norm_nonneg (y-z))
    have h3 : Q.L * ‖y-x‖^2 = Q.L * (‖z-x‖ + ‖y-z‖)^2 := by rw [hd]
    linarith only [Q.fare_F x z, Q.fare_F z y, hf, h1, h2, h3]

/-- Every transition starts in the interior, and ends in the body.
At every exterior point (including the boundary) the sole cost is zero. -/
inductive Route : E → ℝ → Prop
  | stop (x : E) (he : x ∉ D.inside) : Route x 0
  | step (x y : E) (hx : x ∈ D.inside) (hy : y ∈ D.body) {c : ℝ}
      (tail : Route y c) : Route x (Q.fare x y + c)

def tickets (x : E) : Set ℝ := {c | Q.Route x c}

def polyValue (x : E) : ℝ := sInf (Q.tickets x)

theorem tickets_ne (x : E) : (Q.tickets x).Nonempty := by
  by_cases hx : x ∈ D.inside
  · obtain ⟨y, hy, he, _⟩ := D.near x hx
    exact ⟨_, Route.step x y hx hy (Route.stop y he)⟩
  · exact ⟨_, Route.stop x hx⟩

theorem route_nn {c : ℝ} (h : Q.Route x c) : 0 ≤ c := by
  induction h with
  | stop => exact le_rfl
  | step x y hx _ _ ih => exact add_nonneg (Q.fare_nn (D.incl hx) _) ih

theorem tickets_bdd (x : E) : BddBelow (Q.tickets x) :=
  ⟨0, fun _ h => Q.route_nn h⟩

theorem poly_nn (x : E) : 0 ≤ Q.polyValue x :=
  le_csInf (Q.tickets_ne x) (fun _ h => Q.route_nn h)

theorem poly_le {c : ℝ} (h : Q.Route x c) : Q.polyValue x ≤ c :=
  csInf_le (Q.tickets_bdd x) h

theorem poly_zero (hx : x ∉ D.inside) : Q.polyValue x = 0 :=
  (Q.poly_le (.stop x hx)).antisymm (Q.poly_nn x)

theorem approx_route (x : E) {η : ℝ} (hη : 0 < η) :
    ∃ c, Q.Route x c ∧ c < Q.polyValue x + η :=
  exists_lt_of_csInf_lt (Q.tickets_ne x) (lt_add_of_pos_right _ hη)

/-- Prepend a straight segment to a nearly optimal route from y. -/
theorem poly_prepend (hx : x ∈ D.inside) (hy : y ∈ D.body) :
    Q.polyValue x ≤ Q.fare x y + Q.polyValue y := by
  apply le_of_forall_pos_le_add
  intro η hη
  obtain ⟨c, route, h⟩ := Q.approx_route y hη
  linarith only [h, Q.poly_le (.step x y hx hy route)]

theorem poly_diff (x y : E) : Q.polyValue x - Q.polyValue y ≤ Q.M * ‖x-y‖ := by
  by_cases hx : x ∈ D.inside
  · rw [norm_sub_rev]
    by_cases hy : y ∈ D.inside
    · linarith only [Q.poly_prepend hx (D.incl hy), Q.fare_M x y]
    · obtain ⟨z, hz, he, hd⟩ := Domain.cross hx hy
      linarith only [Q.poly_prepend hx hz, Q.poly_zero he, Q.poly_zero hy, Q.fare_M x z,
        mul_le_mul_of_nonneg_left hd Q.Mpos.le]
  · linarith only [Q.poly_zero hx, Q.poly_nn y, mul_nonneg Q.Mpos.le (norm_nonneg (x-y))]

theorem poly_lip (x y : E) : |Q.polyValue x - Q.polyValue y| ≤ Q.M * ‖x-y‖ := by
  have h := Q.poly_diff y x
  rw [norm_sub_rev] at h
  exact abs_le.mpr ⟨by linarith only [h], Q.poly_diff x y⟩

end Gauge
end
end Finsler.RegularError
