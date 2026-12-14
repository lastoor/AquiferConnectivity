import RegularImprove.SoftMinGlobal
import RegularImprove.AccuracySupport
import RegularImprove.SoftMinMesh

/-!
# Convex domains without a finite branch representation

For a translation-invariant Randers gauge, take just one separating plane
through each *exterior mesh node*. Its dual-normalized affine cost dominates
the true exit value at all interior points, and at that particular exterior
node its value is zero. A soft minimum therefore works on any bounded open
convex domain: no smooth boundary and no assumption of a polytope. The
planes only appear in the proof; nothing additional is computed by marching.
-/

namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Regular Finsler.SoftMin
open scoped InnerProductSpace Classical
noncomputable section
variable {D : Domain} {Q : Gauge D} {T : E ≃ₗ[ℝ] E} {b : E} {x y : E}

/-- The Randers contact form of a supporting functional. Use Riesz
representation in transformed coordinates, without differentiating F. -/
theorem randers_normal
    (metric : ∀ w, Q.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    {p d : E} (hd : 0 < ‖d‖) (dual : ∀ v, Q.M * ⟪p,v⟫_ℝ ≤ Q.F x v)
    (cal : Q.M * ⟪p,d⟫_ℝ = Q.F x d) :
    ∃ u : E, ‖u‖ = 1 ∧ ∀ v, Q.M * ⟪p,v⟫_ℝ = ⟪u,T v⟫_ℝ - ⟪b,v⟫_ℝ := by
  let φ := (innerₗ E (Q.M • p + b)).comp T.symm.toLinearMap
  let u := (InnerProductSpace.toDual ℝ E).symm (LinearMap.toContinuousLinearMap φ)
  have eq (v : E) : ⟪u,T v⟫_ℝ = Q.M * ⟪p,v⟫_ℝ + ⟪b,v⟫_ℝ := by
    unfold u
    rw [InnerProductSpace.toDual_symm_apply]
    change ⟪Q.M • p + b, T.symm (T v)⟫_ℝ = _
    rw [T.symm_apply_apply, inner_add_left, real_inner_smul_left]
  have h₁ : 1 ≤ ‖u‖ := by
    have hn : 0 < ‖T d‖ := norm_pos_iff.mpr
      ((map_ne_zero_iff T T.injective).mpr (norm_pos_iff.mp hd))
    apply le_of_mul_le_mul_right _ hn
    rw [one_mul]
    exact le_trans (le_of_eq (by rw [eq,cal,metric,sub_add_cancel])) (real_inner_le_norm u (T d))
  have h₂ : ‖u‖ ≤ 1 := by
    have h := dual (T.symm u)
    rw [metric, ← sub_eq_iff_eq_add.mpr (eq _), T.apply_symm_apply,
      real_inner_self_eq_norm_sq] at h
    apply le_of_mul_le_mul_right _ (zero_lt_one.trans_le h₁)
    linarith only [h]
  exact ⟨u,le_antisymm h₂ h₁,fun v => by rw [eq,add_sub_cancel_right]⟩

/-- We only need a one-sided comparison to each plane; the actual exit
can be earlier than the first hit of the plane. -/
theorem support_majorizes (hs : Q.Subadditive) (hL : Q.L = 0)
    {p d : E} (hd : 0 < ‖d‖) (safe : ∀ w ∈ D.inside, 0 ≤ ⟪p,y-w⟫_ℝ)
    (hx : x ∈ D.inside) (cal : Q.M * ⟪p,d⟫_ℝ = Q.F x d) :
    Q.pathValue x ≤ Q.M * ⟪p,y-x⟫_ℝ := by
  rw [Q.pathValue_eq_polyValue hs]
  apply le_of_forall_pos_le_add
  intro η hη
  let a := Q.M * ⟪p,y-x⟫_ℝ + η
  have hm := Q.Mpos
  have ha : 0 < a := add_pos_of_nonneg_of_pos (mul_nonneg hm.le (safe x hx)) hη
  have hd' := (mul_pos Q.mpos hd).trans_le (Q.lower _ (D.incl hx) d)
  let t := a / Q.F x d
  have ht : 0 < t := div_pos ha hd'
  have ht' : t * Q.F x d = a := div_mul_cancel₀ _ hd'.ne'
  have hout : x + t • d ∉ D.inside := by
    intro hh
    have h := mul_nonneg hm.le (safe _ hh)
    rw [show y - (x + t • d) = (y-x) - t • d by abel,
      inner_sub_right,real_inner_smul_right,mul_sub,mul_left_comm Q.M t,cal,ht'] at h
    unfold a at h
    linarith only [h,hη]
  have h := chord_exit Q hx (t • d)
  rw [Q.hom _ (D.incl hx) _ ht.le, ht',hL,zero_mul,add_zero,Q.poly_zero hout,add_zero] at h
  exact h

theorem halo_normal (H : Data) (hL : H.L = 0)
    (metric : ∀ x ∈ H.body.body, ∀ w, H.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    (hy : y ∉ H.Ω) :
    ∃ u : E, ‖u‖ = 1 ∧ ∀ x ∈ H.Ω, H.gauge.pathValue x ≤
      ⟪u,T (y-x)⟫_ℝ - ⟪b,y-x⟫_ℝ := by
  obtain ⟨n,hn,sep⟩ := tangent H.nonempty H.isOpen H.convex hy
  obtain ⟨x₀,h₀⟩ := H.nonempty
  have hx₀ := H.body.incl h₀
  obtain ⟨p,d,hd,safe,dual,cal⟩ := contact H.subadditive hx₀ hn
  obtain ⟨u,hu,eq⟩ := randers_normal (Q := H.gauge) (x := x₀) (metric x₀ hx₀) hd dual cal
  refine ⟨u,hu,?_⟩
  intro x hx
  rw [← eq]
  apply support_majorizes H.subadditive hL hd (fun w hw => safe _ (sep w hw)) hx
  rw [spatially_constant (Q := H.gauge) hL (H.body.incl hx) hx₀]
  exact cal

/-- The absorbing collar is finite and nonempty whenever there is at least
one active node and the discrete equation has a solution. -/
abbrev Halo {I A : Type*} (G : Grid D I A) := {i : I // ¬ G.active i}

theorem halo_nonempty {I A : Type*} [Fintype I] {G : Grid D I A} {U : I → ℝ}
    (s : G.Solves Q U) (k : I) : Nonempty (Halo G) := by
  obtain ⟨i,_,hi⟩ := Finset.exists_min_image Finset.univ U ⟨k,Finset.mem_univ k⟩
  refine ⟨i,?_⟩
  intro h
  obtain ⟨a,ha,he⟩ := s.attains i h
  have h₁ := G.avg_le h ha (U := fun _ => U i) (V := U) (fun _ => hi _ (Finset.mem_univ _))
  rw [G.avg_const h ha] at h₁
  unfold Grid.trial at he
  linarith only [h₁,he,G.cost_pos Q h ha]

def linePrice (T : E ≃ₗ[ℝ] E) (b u z x : E) :=
  ⟪u,T (z-x)⟫_ℝ - ⟪b,z-x⟫_ℝ

theorem plane_bound {I A B : Type*} [Fintype I] [Fintype B] [Nonempty B]
    {G : Grid D I A} {U : I → ℝ}
    (metric : ∀ x ∈ D.body, ∀ w, Q.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    (s : G.Solves Q U) {σ : ℝ} (hσ : 0 < σ)
    (angle : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j,
      Aperture σ (axis (T (G.w i a))) (T (G.z i a j)))
    (u z : B → E) (hu : ∀ d, ‖u d‖ = 1)
    (bound : ∀ d, ∀ x ∈ D.inside, Q.pathValue x ≤ linePrice T b (u d) (z d) x)
    (out : ∀ i, ¬ G.active i → ∃ d, linePrice T b (u d) (z d) (G.pos i) ≤ 0)
    (k : I) (hk : G.active k) :
    Q.pathValue (G.pos k) - U k ≤ σ * Real.log (Fintype.card B) := by
  let values := fun (i : I) (d : B) => ⟪u d, T (z d - G.pos i)⟫_ℝ -
    ⟪b,z d - G.pos i⟫_ℝ
  have charts (i : I) (hi : G.active i) : Nonempty (Chart G Q values σ 0 i) := by
    refine ⟨⟨T,b,u,fun _ _ => 0,metric _ (G.mem hi),hu,angle i hi,?_,?_⟩⟩
    · intro a _ j d
      simp only [values,Grid.z,map_sub,inner_sub_right]
      rw [abs_nonpos_iff]
      ring
    · simp
  have h := underestimate s hσ le_rfl charts out k
    (fun d => bound d _ ((G.inside_iff k).mp hk))
  simpa only [zero_mul,add_zero,div_one] using h

/-- The entropy penalty counts only exterior lattice nodes. No assumption
on the number of branches of the continuum value appears. -/
theorem halo_underestimate (H : Data) (hL : H.L = 0)
    (metric : ∀ x ∈ H.body.body, ∀ w, H.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    {I A : Type*} [Fintype I] {G : Grid H.body I A} {U : I → ℝ}
    (s : G.Solves H.gauge U) {σ : ℝ} (hσ : 0 < σ)
    (angle : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j,
      Aperture σ (axis (T (G.w i a))) (T (G.z i a j)))
    (k : I) (hk : G.active k) :
    H.gauge.pathValue (G.pos k) - U k ≤ σ * Real.log (Fintype.card (Halo G)) := by
  letI := halo_nonempty s k
  have hsep (j : Halo G) : G.pos j.val ∉ H.Ω := fun hj => j.property ((G.inside_iff _).mpr hj)
  choose u hu hbound using (fun j : Halo G => halo_normal H hL metric (hsep j))
  exact plane_bound (Q := H.gauge) metric s hσ angle u (fun j => G.pos j.val) hu hbound
    (fun i hi => ⟨⟨i,hi⟩,by simp [linePrice]⟩) k hk

theorem halo_error (H : Data) (hL : H.L = 0)
    (metric : ∀ x ∈ H.body.body, ∀ w, H.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    {I A : Type*} [Fintype I] {G : Grid H.body I A} {U : I → ℝ}
    (s : G.Solves H.gauge U) {σ β : ℝ} (hσ : 0 < σ)
    (angle : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j,
      Aperture σ (axis (T (G.w i a))) (T (G.z i a j)))
    (hβ : 0 ≤ β) (cap : StepCap G H.gauge β) (k : I) (hk : G.active k) :
    |U k - H.gauge.pathValue (G.pos k)| ≤ max β (σ * Real.log (Fintype.card (Halo G))) := by
  rw [abs_le,neg_le_sub_iff_le_add,← sub_le_iff_le_add']
  exact ⟨(halo_underestimate H hL metric s hσ angle k hk).trans (le_max_right _ _),
    (homogeneous_upper s H.subadditive hL cap hβ k hk).trans (le_max_left _ _)⟩

end
end Finsler.Accuracy
