import RegularImprove.StencilSharp
import RegularImprove.SharpClass
import RegularImprove.SharpCost

/-!
# Sharp worst-case face count for a regular 3D solver

No covering, normalization, direction oracle or solution is part of the
analytic input. The *proof of existence* chooses faces noncomputably; the
work estimate is for the marching phase with those faces available. In
particular the matching lower bound is not an end-to-end time lower bound.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount
open scoped Classical ContDiff

def sharpMesh (H : Data) {h : ℝ} (hh : 0 < h) : SharpGrid where
  input := H
  h := h
  positive := hh
  make := fun hg => ⟨_,Classical.choose_spec (Snap.exists_certified_stencil hg)⟩

/-- Regular 3D theorem with a complete integer-ray family, at most
1,865,493,510√κ faces per active node. See Result.joint_work for the regime where
the sequential bucket scan fits in the same asymptotic bound. -/
theorem sharp_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := sharpMesh H hh
    ∃ L U, B.Result c L U :=
  SharpGrid.solve _ c

/-- On *any* admissible domain a smooth-off-zero constant-in-space example
forces the matching face-count exponent on the very same regular solver.
The bound on events counts initializations and is independent of the
chosen width; an actual legal scan width is available via SharpGrid.has_range.
For coarse meshes with no active nodes the non-strict inequalities become
trivial; SharpGrid.volume_lower supplies a nontrivial N for small h. -/
theorem sharp_worst_case {Ω : Set E} (hne : Ω.Nonempty) (hb : Bornology.IsBounded Ω)
    (ho : IsOpen Ω) (hc : Convex ℝ Ω) (κ : ℝ) (hk : 512 ≤ κ) :
    ∃ H : Data, H.Ω = Ω ∧ H.M / H.m = κ ∧ H.L = 0 ∧
      (∀ x y, H.F x = H.F y) ∧
      (∀ x v, v ≠ 0 → ContDiffAt ℝ ∞ (H.F x) v) ∧
      (∀ x, Packed κ (H.F x)) ∧
      ∀ (h : ℝ) (hh : 0 < h) (c : ℕ),
        let B := sharpMesh H hh
        ∃ L U, B.Result c L U ∧
          (B.interior.card : ℝ) * Real.sqrt (κ / 512) ≤ (B.fan.faceCount B.interior : ℝ) ∧
          (B.fan.faceCount B.interior : ℝ) ≤
            (B.interior.card : ℝ) * (1865493510 * Real.sqrt κ) ∧
          ∀ w : ℝ, (B.interior.card : ℝ) * Real.sqrt (κ / 512) * (1 + c) ≤
            (B.events L c w : ℝ) := by
  obtain ⟨H,hΩ,hκ,hL,hF,hs,hard⟩ := packed_data hne hb ho hc κ hk
  refine ⟨H,hΩ,hκ,hL,hF,hs,hard,?_⟩
  intro h hh c
  let B := sharpMesh H hh
  obtain ⟨L,U,r⟩ := sharp_3d H hh c
  refine ⟨L,U,r,B.face_lower hard,?_,B.events_lower hard L c⟩
  have he : B.input.M / B.input.m = κ := hκ
  rw [← he]
  exact r.count

end Finsler.Regular
end
