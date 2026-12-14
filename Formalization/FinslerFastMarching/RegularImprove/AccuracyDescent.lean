import RegularImprove.AccuracyPrefix
import RegularImprove.AccuracySupport

/-!
# A single direction of near-steepest descent for every length up to R

The compactness argument selects a common direction, not a different
minimizer for each barycentric weight. The result therefore applies to
arbitrary stencils satisfying the split condition, without a minimum step.
-/

namespace Finsler.Accuracy
open Finsler.RegularError
noncomputable section
variable {D : Domain} {Q : Gauge D} {y : E} {R : ℝ}

theorem prefix_drop {F e t S U V : ℝ}
    (ht : 0 ≤ t) (he : 0 ≤ e) (small : 3*e ≤ 1) (hS : 0 ≤ S)
    (lo : F ≤ (1+e)*S)
    (up : V ≤ (1-t)*(1+2*t*e)*S + U) :
    V + (1-3*e)*(t*F) ≤ S + U := by
  have h := mul_le_mul_of_nonneg_left lo (mul_nonneg (sub_nonneg.mpr small) ht)
  have h₁ := mul_nonneg (mul_nonneg (sq_nonneg t) he) hS
  have h₂ := mul_nonneg (mul_nonneg ht (sq_nonneg e)) hS
  linarith only [h,up,h₁,h₂]

theorem descent_approx (hs : Q.Subadditive) (hy : y ∈ D.inside)
    (hR : 0 < R) (ball : ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside)
    (small : 3 * shift Q R ≤ 1) {η : ℝ} (hη : 0 < η) :
    ∃ z : E, ‖z-y‖ = R ∧ ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      Q.polyValue (shrink t z y) + (1-3*shift Q R) * Q.F y (t • (z-y)) ≤
        Q.polyValue y + η := by
  obtain ⟨c,r,hc⟩ := Q.approx_route y hη
  obtain ⟨z,_,he,lo,up⟩ := sphere_prefix hs hy ball r (by simpa using hR)
  refine ⟨z,he,?_⟩
  intro t ht ht'
  have hnn := shift_nn Q hR.le
  have hS : 0 ≤ c - Q.polyValue z := by
    have hF : 0 ≤ Q.F y (z-y) :=
      (mul_nonneg Q.mpos.le (norm_nonneg _)).trans (Q.lower _ (D.incl hy) _)
    exact nonneg_of_mul_nonneg_right (hF.trans lo) (by positivity : 0 < 1 + shift Q R)
  have h := prefix_drop ht hnn small hS lo (up t ht ht')
  rw [Q.hom _ (D.incl hy) t ht]
  exact h.trans (by linarith only [hc])

theorem descent (hs : Q.Subadditive) (hy : y ∈ D.inside)
    (hR : 0 < R) (ball : ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside)
    (small : 3 * shift Q R ≤ 1) :
    ∃ d : E, ‖d‖ = R ∧ ∀ v : E, ‖v‖ ≤ R → (∃ t : ℝ, 0 ≤ t ∧ v = t • d) →
      (1-3*shift Q R) * Q.F y v ≤ Q.polyValue y - Q.polyValue (y+v) := by
  let A := Set.Ioi (0:ℝ)
  letI : Nonempty (↥A) := ⟨⟨1,show (0:ℝ) < 1 from zero_lt_one⟩⟩
  let f := fun t : ℝ => fun z : E =>
    Q.polyValue (shrink t z y) + (1-3*shift Q R) * Q.F y (t • (z-y))
  let T := Set.Icc (0:ℝ) 1
  let K := fun η : A => Metric.sphere y R ∩ ⋂ t : T, {z : E | f t z ≤ Q.polyValue y + η}
  have hcont (t : ℝ) : Continuous (f t) := by
    have hu := (Q.poly_viscosity hs).continuous
    have hf := continuous_at_base hs (D.incl hy)
    have hsh : Continuous (fun z : E => shrink t z y) :=
      continuous_const.add (continuous_id.const_smul t)
    have hsub : Continuous (fun z : E => t • (z-y)) :=
      (continuous_id.sub continuous_const).const_smul t
    have ha : Continuous (fun z : E => Q.polyValue (shrink t z y)) := hu.comp hsh
    have hb : Continuous (fun z : E => Q.F y (t • (z-y))) := hf.comp hsub
    exact ha.add (continuous_const.mul hb)
  have closed (η : A) : IsClosed (K η) :=
    (isCompact_sphere y R).isClosed.inter (isClosed_iInter (fun t : T => isClosed_le (hcont t) continuous_const))
  have compact (η : A) : IsCompact (K η) :=
    (isCompact_sphere y R).of_isClosed_subset (closed η) Set.inter_subset_left
  have nonempty (η : A) : (K η).Nonempty := by
    obtain ⟨z,hz,h⟩ := descent_approx hs hy hR ball small (show 0 < η.val from η.property)
    exact ⟨z,by rw [Metric.mem_sphere,dist_eq_norm]; exact hz,
      Set.mem_iInter.mpr (fun t => h t t.property.1 t.property.2)⟩
  have mono {η θ : A} (h : η.val ≤ θ.val) : K η ⊆ K θ := by
    intro z hz
    refine ⟨hz.1, Set.mem_iInter.mpr ?_⟩
    intro t
    have a : f t z ≤ Q.polyValue y + η := Set.mem_iInter.mp hz.2 t
    exact a.trans (add_le_add le_rfl h)
  have dir : Directed (fun s t : Set E => s ⊇ t) K := by
    intro η θ
    rcases le_total η.val θ.val with h | h
    · exact ⟨η,Set.Subset.rfl,mono h⟩
    · exact ⟨θ,mono h,Set.Subset.rfl⟩
  obtain ⟨z,hz⟩ := IsCompact.nonempty_iInter_of_directed_nonempty_isCompact_isClosed
    K dir nonempty compact closed
  have he : z ∈ Metric.sphere y R := (Set.mem_iInter.mp hz ⟨1,show (0:ℝ) < 1 from zero_lt_one⟩).1
  rw [Metric.mem_sphere,dist_eq_norm] at he
  refine ⟨z-y,he,?_⟩
  rintro v hv ⟨t,ht,rfl⟩
  rw [norm_smul,Real.norm_of_nonneg ht,he] at hv
  have ht' : t ≤ 1 := le_of_mul_le_mul_right (by rwa [one_mul]) hR
  have h : f t z ≤ Q.polyValue y := by
    apply le_of_forall_pos_le_add
    intro η hη
    exact Set.mem_iInter.mp (Set.mem_iInter.mp hz ⟨η,hη⟩).2 ⟨t,ht,ht'⟩
  unfold f at h
  rw [show shrink t z y = y+t • (z-y) by unfold shrink; module] at h
  linarith only [h]

end
end Finsler.Accuracy
