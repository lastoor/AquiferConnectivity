import RegularError.Core
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.Analysis.NormedSpace.HahnBanach.Separation
import Mathlib.Analysis.Normed.Module.FiniteDimension

/-! # The actual bounded open convex domain assumptions

In particular the supporting-plane certificate in the regular error proof
is derived, not left as a hypothesis on a proposed normal vector.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.RegularError
open scoped InnerProductSpace

/-- Literal inradius used by the paper. -/
def inradius (Ω : Set E) : ℝ := sSup ((fun x => Metric.infDist x (frontier Ω)) '' Ω)

variable {Ω : Set E}

theorem boundary_nonempty (hn : Ω.Nonempty) (hb : Bornology.IsBounded Ω) :
    (frontier Ω).Nonempty := by
  refine nonempty_frontier_iff.mpr ⟨hn,?_⟩
  intro h
  apply hb.isCompact_closure.ne_univ
  rw [h,closure_univ]

theorem inradius_least_upper (hb : Bornology.IsBounded Ω) (x : E) (hx : x ∈ Ω) :
    Metric.infDist x (frontier Ω) ≤ inradius Ω := by
  have h := hb.isCompact_closure.bddAbove_image
    (Metric.continuous_infDist_pt (frontier Ω)).continuousOn
  exact le_csSup (h.mono (Set.image_mono subset_closure)) ⟨x,hx,rfl⟩

theorem inradius_positive (hn : Ω.Nonempty) (ho : IsOpen Ω) (hb : Bornology.IsBounded Ω) :
    0 < inradius Ω := by
  obtain ⟨x,hx⟩ := hn
  have hf : x ∉ frontier Ω := by rw [ho.frontier_eq]; exact fun h => h.2 hx
  exact lt_of_lt_of_le ((isClosed_frontier.not_mem_iff_infDist_pos
    (boundary_nonempty ⟨x,hx⟩ hb)).mp hf) (inradius_least_upper hb x hx)

theorem tangent (hn : Ω.Nonempty) (ho : IsOpen Ω) (hc : Convex ℝ Ω) {y : E} (hy : y ∉ Ω) :
    ∃ n : E, ‖n‖ = 1 ∧ ∀ x ∈ Ω, 0 ≤ ⟪n, y-x⟫_ℝ := by
  obtain ⟨f,hf⟩ := geometric_hahn_banach_open_point hc ho hy
  let n := (InnerProductSpace.toDual ℝ E).symm f
  have hsep (x : E) (hx : x ∈ Ω) : 0 < ⟪n,y-x⟫_ℝ := by
    rw [inner_sub_right]
    unfold n
    rw [InnerProductSpace.toDual_symm_apply,InnerProductSpace.toDual_symm_apply]
    exact sub_pos.mpr (hf x hx)
  obtain ⟨x,hx⟩ := hn
  have hne : n ≠ 0 := by
    have h := hsep x hx
    intro e
    simp [e] at h
  have hp := norm_pos_iff.mpr hne
  refine ⟨‖n‖⁻¹ • n, ?_, ?_⟩
  · rw [norm_smul, Real.norm_of_nonneg (inv_pos.mpr hp).le, inv_mul_cancel₀ hp.ne']
  · intro z hz
    rw [real_inner_smul_left]
    exact (mul_pos (inv_pos.mpr hp) (hsep z hz)).le

def domain (hn : Ω.Nonempty) (ho : IsOpen Ω) (hc : Convex ℝ Ω) (hb : Bornology.IsBounded Ω) :
    Domain where
  inside := Ω
  body := closure Ω
  r := inradius Ω
  radius_nonneg := (inradius_positive hn ho hb).le
  incl := subset_closure
  isOpen := ho
  compact := hb.isCompact_closure
  convex := hc.closure
  near := by
    intro x hx
    have hf := hb.isCompact_closure.of_isClosed_subset isClosed_frontier frontier_subset_closure
    obtain ⟨y,hy,eq⟩ := hf.exists_infDist_eq_dist (boundary_nonempty hn hb) x
    rw [ho.frontier_eq] at hy
    refine ⟨y,hy.1,hy.2,?_⟩
    rw [← dist_eq_norm, ← eq]
    exact inradius_least_upper hb x hx
  support := fun _ _ hy => tangent hn ho hc hy

end Finsler.Regular
end
