import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Convex.Hull
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Module

/-!
# Static conic completion in Euclidean three-space: support functions

The support of the original compact velocity body may vanish in some
directions. Completing the body by a ball gives an *exact* support
identity, not a smoothed norm or a claim about selected geodesics.
-/

namespace Finsler.Completion
open scoped InnerProductSpace
noncomputable section
abbrev E := EuclideanSpace ℝ (Fin 3)

/-- The support value is the supremum of actual linear evaluations. -/
def support (K : Set E) (p : E) : ℝ := sSup ((fun v => ⟪p,v⟫_ℝ) '' K)

def coreBall (a : ℝ) : Set E := {v | ‖v‖ ≤ a}

def fill (K : Set E) (a : ℝ) : Set E := convexHull ℝ (K ∪ coreBall a)

def Maximizes (K : Set E) (p : E) (r : ℝ) : Prop :=
  (∃ v ∈ K, ⟪p,v⟫_ℝ = r) ∧ (∀ v ∈ K, ⟪p,v⟫_ℝ ≤ r)

variable {K J : Set E} {p : E} {r s a : ℝ}

theorem Maximizes.eq_support (h : Maximizes K p r) : support K p = r := by
  apply IsGreatest.csSup_eq
  refine ⟨h.1, ?_⟩
  rintro _ ⟨v, hv, rfl⟩
  exact h.2 v hv

theorem maximizes_support (hk : IsCompact K) (hne : K.Nonempty) (p : E) :
    Maximizes K p (support K p) := by
  obtain ⟨v, hv, hm⟩ := hk.exists_isMaxOn hne
    (f := fun w => ⟪p,w⟫_ℝ) (continuous_const.inner continuous_id).continuousOn
  have h : Maximizes K p ⟪p,v⟫_ℝ := ⟨⟨v, hv, rfl⟩, fun _ hw => hm hw⟩
  rw [h.eq_support]
  exact h

theorem maximizes_ball (ha : 0 ≤ a) (p : E) :
    Maximizes (coreBall a) p (a * ‖p‖) := by
  constructor
  · by_cases hz : p = 0
    · subst p
      exact ⟨0, by simpa [coreBall] using ha, by simp⟩
    have hp := norm_pos_iff.mpr hz
    have hn : 0 ≤ a / ‖p‖ := div_nonneg ha hp.le
    refine ⟨(a / ‖p‖) • p, ?_, ?_⟩
    · change ‖(a / ‖p‖) • p‖ ≤ a
      rw [norm_smul, Real.norm_of_nonneg hn, div_mul_cancel₀ a hp.ne']
    · rw [real_inner_smul_self_right, ← mul_assoc, div_mul_cancel₀ a hp.ne']
  · intro v hv
    exact (real_inner_le_norm p v).trans
      ((mul_le_mul_of_nonneg_left (show ‖v‖ ≤ a from hv) (norm_nonneg p)).trans_eq
        (mul_comm _ _))

theorem Maximizes.hull_union (hk : Maximizes K p r) (hj : Maximizes J p s) :
    Maximizes (convexHull ℝ (K ∪ J)) p (max r s) := by
  constructor
  · rcases le_total r s with h | h
    · obtain ⟨v,hv,he⟩ := hj.1
      exact ⟨v, subset_convexHull ℝ _ (Or.inr hv), he.trans (max_eq_right h).symm⟩
    · obtain ⟨v,hv,he⟩ := hk.1
      exact ⟨v, subset_convexHull ℝ _ (Or.inl hv), he.trans (max_eq_left h).symm⟩
  · have hlin : IsLinearMap ℝ (fun v : E => ⟪p,v⟫_ℝ) :=
      ⟨inner_add_right p, fun t v => real_inner_smul_right p v t⟩
    have hinc : K ∪ J ⊆ {v | ⟪p,v⟫_ℝ ≤ max r s} := by
      rintro v (h | h)
      · exact (hk.2 v h).trans (le_max_left _ _)
      · exact (hj.2 v h).trans (le_max_right _ _)
    exact fun _ hv => convexHull_min hinc (convex_halfSpace_le hlin _) hv

/-- Section 5: exact support identity for the completed velocity body. -/
theorem support_fill (hk : IsCompact K) (hne : K.Nonempty) (ha : 0 ≤ a) (p : E) :
    support (fill K a) p = max (support K p) (a * ‖p‖) :=
  ((maximizes_support hk hne p).hull_union (maximizes_ball ha p)).eq_support

theorem Maximizes.smul (h : Maximizes K p r) {t : ℝ} (ht : 0 ≤ t) :
    Maximizes K (t • p) (t * r) := by
  obtain ⟨v,hv,he⟩ := h.1
  refine ⟨⟨v,hv,by rw [real_inner_smul_left, he]⟩, ?_⟩
  intro w hw
  rw [real_inner_smul_left]
  exact mul_le_mul_of_nonneg_left (h.2 w hw) ht

theorem support_fill_smul (hk : IsCompact K) (hne : K.Nonempty) (ha : 0 ≤ a)
    (p : E) {t : ℝ} (ht : 0 ≤ t) :
    support (fill K a) (t • p) = t * support (fill K a) p := by
  rw [support_fill hk hne ha p]
  exact (((maximizes_support hk hne p).hull_union (maximizes_ball ha p)).smul ht).eq_support

/-- One direction of the spatial Hausdorff estimate suffices here. -/
theorem support_fill_lip (hk : IsCompact K) (hne : K.Nonempty)
    (hj : IsCompact J) (jne : J.Nonempty) (ha : 0 ≤ a)
    (p : E) {d : ℝ} (hd : 0 ≤ d)
    (near : ∀ v ∈ K, ∃ w ∈ J, ‖v - w‖ ≤ d) :
    support (fill K a) p ≤ support (fill J a) p + d * ‖p‖ := by
  rw [support_fill hk hne ha p, support_fill hj jne ha p]
  apply max_le
  · obtain ⟨v,hv,he⟩ := (maximizes_support hk hne p).1
    obtain ⟨w,hw,hn⟩ := near v hv
    have h := (real_inner_le_norm p (v-w)).trans
      (mul_le_mul_of_nonneg_left hn (norm_nonneg p))
    rw [inner_sub_right, he] at h
    linarith only [h, (maximizes_support hj jne p).2 w hw,
      le_max_left (support J p) (a * ‖p‖)]
  · exact (le_max_right _ _).trans (le_add_of_nonneg_right (mul_nonneg hd (norm_nonneg p)))

end
end Finsler.Completion
