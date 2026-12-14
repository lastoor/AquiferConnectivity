import RegularImprove.SharpWork
import StencilCount.Packing

/-!
# A matching obstruction in exactly the model of the upper bound

The certificate used to generate a regular grid implies the *same* all-data
causality and full-direction coverage as the smooth-ring obstruction. In
particular an admissible constant-in-space metric on any allowed domain
forces Ω(N√κ) face initializations. This is a lower bound for that model,
not for arbitrary algorithms solving a Hamilton-Jacobi equation.
-/
noncomputable section
open scoped Classical ContDiff

namespace Finsler.StencilCount
open Finsler.Geometry

/-- Lower bound evaluated on all complete causal triangular covers, even
nonintegral ones. -/
def Packed (κ : ℝ) (F : Space → ℝ) : Prop :=
  ∀ (A : Type) [Fintype A] (z : A → Fin 3 → Space),
    (∀ a, Causal F (z a)) →
    (∀ x : Space, x ≠ 0 → ∃ a, InCone (z a) x) →
    Real.sqrt (κ / 512) < (Fintype.card A : ℝ)

namespace Snap
variable {F : Space → ℝ} {m M κ : ℝ} {T : Finset Record}

theorem Certified.causal (s : Certified F m M T) (hm : 0 < m)
    (f : T) : Causal F (vertex f) := by
  intro d _ p hp hmin j hj
  have haction (q : Fin 3 → ℝ) :
      action F 1 (proj f) (repScale f) d q = StencilCount.cost F (vertex f) d q := by
    rw [action,one_mul]
    rfl
  have hg := s.gap f f.property 1 zero_lt_one d p hp
    (fun q hq _ => by rw [haction,haction]; exact hmin q hq) j hj
  rw [haction] at hg
  linarith only [hg,hm]

theorem Certified.complete (s : Certified F m M T) (x : Space) (hx : x ≠ 0) :
    ∃ f : T, InCone (vertex f) x := by
  obtain ⟨f,hf,p,t,hp,ht,he⟩ := s.cover 1 zero_lt_one x hx
  simp only [one_smul] at he
  refine ⟨⟨f,hf⟩,fun j => t⁻¹ * p j,fun j => mul_nonneg (inv_pos.mpr ht).le (hp.1 j),?_⟩
  change bary (vertex f) (fun j => t⁻¹ * p j) = x
  rw [bary_scale,he,inv_smul_smul₀ ht.ne']

theorem Certified.lower (s : Certified F m M T) (hm : 0 < m) (hard : Packed κ F) :
    Real.sqrt (κ / 512) < (T.card : ℝ) := by
  simpa only [Fintype.card_coe] using
    hard T (fun f => vertex f) (s.causal hm) s.complete

end Snap
end Finsler.StencilCount

namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount Triangles

/-- Realize the smooth hard family as genuine regular data with zero spatial
Lipschitz constant on a prescribed admissible domain. κ denotes the ratio
of the *supplied* comparison constants. -/
theorem packed_data {Ω : Set E} (hne : Ω.Nonempty) (hb : Bornology.IsBounded Ω)
    (ho : IsOpen Ω) (hc : Convex ℝ Ω) (κ : ℝ) (hk : 512 ≤ κ) :
    ∃ H : Data, H.Ω = Ω ∧ H.M / H.m = κ ∧ H.L = 0 ∧
      (∀ x y, H.F x = H.F y) ∧
      (∀ x v, v ≠ 0 → ContDiffAt ℝ ∞ (H.F x) v) ∧
      (∀ x, Packed κ (H.F x)) := by
  obtain ⟨F,hg,hs,hard⟩ := sharp_lower κ hk
  let H : Data :=
    { Ω := Ω, nonempty := hne, bounded := hb, isOpen := ho, convex := hc
      F := fun _ => F, m := 4/κ, M := 4, L := 0
      mpos := hg.positive, order := hg.ordered, Lnn := le_rfl
      convex_cost := by
        intro x hx
        refine ⟨convex_univ, ?_⟩
        intro v _ w _ a b ha hb _
        have h := hg.sub (a • v) (b • w)
        rw [hg.hom a ha, hg.hom b hb] at h
        exact h
      hom := fun _ _ => hg.hom
      lower := fun _ _ => hg.lo
      upper := fun _ _ => hg.hi
      spatial := by intros; simp }
  refine ⟨H,rfl,?_,rfl,fun _ _ => rfl,fun _ => hs,fun _ => hard⟩
  change (4:ℝ) / (4/κ) = κ
  have hkp : 0 < κ := by linarith
  field_simp

namespace SharpGrid
variable (B : SharpGrid) {κ : ℝ}

theorem face_lower (hard : ∀ x, Packed κ (B.input.F x)) :
    (B.interior.card : ℝ) * Real.sqrt (κ / 512) ≤ (B.fan.faceCount B.interior : ℝ) := by
  unfold Triangles.faceCount
  rw [Nat.cast_sum]
  have h (i : B.Site) (hi : i ∈ B.interior) :
      Real.sqrt (κ / 512) ≤ ((B.fan.faces i).card : ℝ) := by
    have ha : B.active i := mem_interior.mp hi
    exact ((B.cert ha).lower B.input.mpos (hard _)).le
  simpa only [Finset.sum_const,nsmul_eq_mul] using Finset.sum_le_sum h

/-- The lower bound charges just the initial face pass. No lower bound on the
time of an oracle call or on the cost of constructing the faces is needed. -/
theorem events_lower (hard : ∀ x, Packed κ (B.input.F x)) (L : List B.Site)
    (c : ℕ) (w : ℝ) :
    (B.interior.card : ℝ) * Real.sqrt (κ / 512) * (1 + c) ≤ (B.events L c w : ℝ) := by
  have ht : B.fan.faceCount B.interior * (1 + c) ≤ B.events L c w := by
    unfold events Triangles.work
    exact le_trans (Nat.mul_le_mul_right _ (Nat.le_add_right _ _))
      (le_trans (Nat.le_add_left _ _) (Nat.le_add_right _ _))
  have hc : (B.fan.faceCount B.interior : ℝ) * (1 + c) ≤ (B.events L c w : ℝ) := by
    exact_mod_cast ht
  exact le_trans (mul_le_mul_of_nonneg_right (B.face_lower hard) (by positivity)) hc

end SharpGrid
end Finsler.Regular
end
