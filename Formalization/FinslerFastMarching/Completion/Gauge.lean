import Completion.Support
import RegularError.Core
import Mathlib.Analysis.Convex.Gauge
import Mathlib.Analysis.Normed.Module.Convex

/-!
# The actual Minkowski functional of a completed field

The Lipschitz estimate is a consequence of one-sided point matching in
the original bodies. No regularity of the completed gauge is assumed.
-/

namespace Finsler.Completion
open scoped InnerProductSpace Pointwise Topology
open Finsler.RegularError (Domain Gauge)
noncomputable section

variable {K J : Set E} {a V : ℝ}

theorem ball_in_fill (K : Set E) (a : ℝ) : Metric.ball 0 a ⊆ fill K a := by
  intro v hv
  apply subset_convexHull ℝ (K ∪ coreBall a)
  exact Or.inr (show ‖v‖ ≤ a from (show ‖v‖ < a by
    simpa [Metric.mem_ball, dist_eq_norm] using hv).le)

theorem fill_absorbent (K : Set E) (ha : 0 < a) : Absorbent ℝ (fill K a) :=
  absorbent_nhds_zero (Filter.mem_of_superset (Metric.ball_mem_nhds _ ha) (ball_in_fill K a))

theorem fill_in_ball (bound : ∀ v ∈ K, ‖v‖ ≤ V) (hav : a ≤ V) :
    fill K a ⊆ Metric.closedBall 0 V := by
  refine convexHull_min ?_ (convex_closedBall _ _)
  intro v hv
  rw [Metric.mem_closedBall, dist_eq_norm, sub_zero]
  exact hv.elim (bound v) (fun h => (show ‖v‖ ≤ a from h).trans hav)

theorem gauge_fill_upper (K : Set E) (ha : 0 < a) (v : E) :
    gauge (fill K a) v ≤ (1/a) * ‖v‖ := by
  rw [one_div, ← div_eq_inv_mul, le_div_iff₀ ha, mul_comm]
  exact mul_gauge_le_norm (ball_in_fill K a)

theorem gauge_fill_lower (bound : ∀ v ∈ K, ‖v‖ ≤ V) (ha : 0 < a) (hav : a ≤ V) (v : E) :
    (1/V) * ‖v‖ ≤ gauge (fill K a) v := by
  rw [one_div, ← div_eq_inv_mul]
  exact le_gauge_of_subset_closedBall (fill_absorbent K ha) (ha.le.trans hav)
    (fill_in_ball bound hav)

theorem gauge_fill_subadd (K : Set E) (ha : 0 < a) (v w : E) :
    gauge (fill K a) (v+w) ≤ gauge (fill K a) v + gauge (fill K a) w :=
  gauge_add_le (convex_convexHull ℝ _) (fill_absorbent K ha) _ _

/-- Extend any gauge bound on a set to the gauge of that set, using
the infimum definition, without needing radial attainment. -/
theorem gauge_transfer (ha : 0 < a) {c : ℝ} (hc : 0 < c)
    (loc : ∀ w ∈ fill K a, gauge (fill J a) w ≤ c) (v : E) :
    gauge (fill J a) v ≤ c * gauge (fill K a) v := by
  rw [mul_comm, ← div_le_iff₀ hc]
  apply le_csInf (fill_absorbent K ha).gauge_set_nonempty
  rintro t ⟨ht,hmem⟩
  obtain ⟨w,hw,rfl⟩ := Set.mem_smul_set.mp hmem
  rw [div_le_iff₀ hc, gauge_smul_of_nonneg ht.le, smul_eq_mul]
  exact mul_le_mul_of_nonneg_left (loc w hw) ht.le

theorem gauge_fill_near (ha : 0 < a) {d : ℝ} (hd : 0 ≤ d)
    (near : ∀ v ∈ K, ∃ w ∈ J, ‖v - w‖ ≤ d) (v : E) :
    gauge (fill J a) v - gauge (fill K a) v ≤ (d / a^2) * ‖v‖ := by
  have hda : 0 ≤ d / a := div_nonneg hd ha.le
  have loc : fill K a ⊆ {w | gauge (fill J a) w ≤ 1 + d/a} := by
    have hz : (0 : E) ∈ fill J a := ball_in_fill J a (Metric.mem_ball_self ha)
    have hc : Convex ℝ (fill J a) := convex_convexHull ℝ _
    apply convexHull_min _ (hc.gauge_le hz (fill_absorbent J ha) _)
    intro z hz'
    change gauge (fill J a) z ≤ 1 + d/a
    rcases hz' with hz'|hz'
    · obtain ⟨w,hw,hn⟩ := near z hz'
      have hw' : w ∈ fill J a := subset_convexHull ℝ _ (Or.inl hw)
      have h1 : gauge (fill J a) (z-w) ≤ d/a := by
        apply (gauge_fill_upper J ha _).trans
        rw [one_div, ← div_eq_inv_mul]
        exact div_le_div_of_nonneg_right hn ha.le
      have hadd := gauge_fill_subadd J ha (z-w) w
      rw [sub_add_cancel] at hadd
      linarith only [hadd,h1,gauge_le_one_of_mem hw']
    · exact (gauge_le_one_of_mem (show z ∈ fill J a from
        subset_convexHull ℝ _ (Or.inr hz'))).trans (le_add_of_nonneg_right hda)
  have hx := gauge_transfer (K:=K) (J:=J) ha (show 0 < 1+d/a by linarith)
    (fun _ hw => loc hw) v
  calc
    _ ≤ d/a * gauge (fill K a) v := by linarith only [hx]
    _ ≤ d/a * (1/a * ‖v‖) := mul_le_mul_of_nonneg_left (gauge_fill_upper K ha v) hda
    _ = _ := by ring

/-- Original hypotheses on the conic velocity bodies. The directed
matching bound is quantified for every ordered pair, so it encodes both
directions of Hausdorff continuity. Compactness gives dual attainment. -/
structure Field (D : Domain) where
  K : E → Set E
  V : ℝ
  L : ℝ
  Lnn : 0 ≤ L
  compact : ∀ x ∈ D.body, IsCompact (K x)
  zero : ∀ x ∈ D.body, 0 ∈ K x
  bound : ∀ x ∈ D.body, ∀ v ∈ K x, ‖v‖ ≤ V
  near : ∀ x ∈ D.body, ∀ y ∈ D.body, ∀ v ∈ K x, ∃ w ∈ K y, ‖v - w‖ ≤ L * ‖x-y‖

namespace Field
variable {D : Domain} (B : Field D)

theorem filled_lip (ha : 0 < a) {x y : E} (hx : x ∈ D.body) (hy : y ∈ D.body) (v : E) :
    |gauge (fill (B.K x) a) v - gauge (fill (B.K y) a) v| ≤
      (B.L/a^2) * ‖x-y‖ * ‖v‖ := by
  have hxy := gauge_fill_near ha (mul_nonneg B.Lnn (norm_nonneg _)) (B.near x hx y hy) v
  have hyx := gauge_fill_near ha (mul_nonneg B.Lnn (norm_nonneg _)) (B.near y hy x hx) v
  rw [norm_sub_rev y x] at hyx
  rw [div_mul_eq_mul_div]
  exact abs_sub_le_iff.mpr ⟨hyx, hxy⟩

/-- The full-direction regular metric, with exactly the constants in §5. -/
def completed (ha : 0 < a) (hav : a ≤ B.V) : Gauge D where
  F x := gauge (fill (B.K x) a)
  m := 1 / B.V
  M := 1 / a
  L := B.L / a^2
  mpos := one_div_pos.mpr (ha.trans_le hav)
  Mpos := one_div_pos.mpr ha
  Lnn := div_nonneg B.Lnn (sq_nonneg a)
  lower x hx := gauge_fill_lower (B.bound x hx) ha hav
  upper x _ := gauge_fill_upper (B.K x) ha
  hom _ _ _ ht v := gauge_smul_of_nonneg ht v
  spatial _ hx _ hy := B.filled_lip ha hx hy

end Field

/-- A dual upper test implies the corresponding inequality for every
displacement. This uses the gauge infimum, not a smooth Legendre map. -/
theorem dual_upper (ha : 0 < a) {p : E}
    (h : ∀ v ∈ fill K a, ⟪-p,v⟫_ℝ ≤ 1) (v : E) :
    0 ≤ gauge (fill K a) v + ⟪p,v⟫_ℝ := by
  suffices hle : ⟪-p,v⟫_ℝ ≤ gauge (fill K a) v by
    rw [inner_neg_left] at hle
    linarith only [hle]
  apply le_csInf (fill_absorbent K ha).gauge_set_nonempty
  rintro t ⟨ht,hmem⟩
  obtain ⟨w,hw,rfl⟩ := Set.mem_smul_set.mp hmem
  rw [real_inner_smul_right]
  simpa only [mul_one] using mul_le_mul_of_nonneg_left (h w hw) ht.le

end
end Finsler.Completion
