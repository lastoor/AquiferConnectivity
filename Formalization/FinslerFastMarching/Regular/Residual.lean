import Regular.Main

/-! # An a posteriori check for approximate labels

This is a full Bellman residual, not a residual evaluated on a single
reconstructed policy. It certifies values, not the order in which an
inexact priority queue would accept them.
-/
noncomputable section
namespace Finsler.Regular

open Finsler.RegularError Finsler.Geometry
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D}

/-- Certifies the *full* Bellman residual by an attaining action and its
global lower-bound proof. No approximation is hidden in the minimization. -/
structure FullResidual (G : Grid D I A) (Q : Gauge D) (V : I → ℝ) (ρ : ℝ) : Prop where
  terminal : ∀ i, ¬ G.active i → V i = 0
  near : ∀ i, G.active i → ∃ a, G.admissible i a ∧
    (∀ b, G.admissible i b → G.trial Q i a V ≤ G.trial Q i b V) ∧
    |V i - G.trial Q i a V| ≤ ρ

variable [Fintype I] {V U : I → ℝ} {ρ h : ℝ}

theorem residual_relative (s : G.Solves Q U) (res : FullResidual G Q V ρ)
    (hh : 0 < h) (hr : 0 ≤ ρ) (hr' : ρ < Q.m*h)
    (step : ∀ i, G.active i → ∀ a, G.admissible i a → h ≤ ‖G.w i a‖) (i : I) :
    |V i-U i| ≤ ρ / (Q.m*h) * U i := by
  let θ := ρ / (Q.m*h)
  let K := fun i a => Q.F (G.pos i) (G.w i a)
  have hm := mul_pos Q.mpos hh
  have hθ : 0 ≤ θ := div_nonneg hr hm.le
  have hmθ : 0 < 1-θ := sub_pos.mpr ((div_lt_one hm).mpr hr')
  have hpθ : 0 < 1+θ := add_pos_of_pos_of_nonneg zero_lt_one hθ
  have cost (j : I) (hj : G.active j) (a : A) (ha : G.admissible j a) :
      ρ ≤ θ * K j a := by
    have hlo : Q.m * h ≤ K j a := (mul_le_mul_of_nonneg_left (step j hj a ha)
      Q.mpos.le).trans (Q.lower _ (G.mem hj) _)
    exact (div_mul_cancel₀ ρ hm.ne').symm.le.trans (mul_le_mul_of_nonneg_left hlo hθ)
  have hi : V i ≤ (1+θ)*U i := by
    apply G.discrete_compare V (fun j => (1+θ)*U j) (fun j a => (1+θ)*K j a)
      (fun _ hj _ ha => mul_pos hpθ (G.cost_pos Q hj ha)) _ _ _ i
    · intro j hj
      simp [s.terminal j hj,res.terminal j hj]
    · intro j hj a ha
      obtain ⟨b,_,hb,hrb⟩ := res.near j hj
      have hba := hb a ha
      have h := (abs_le.mp hrb).2
      change _ ≤ K j a + G.avg j a V at hba
      dsimp only
      linarith only [h,hba,cost j hj a ha]
    · intro j hj
      obtain ⟨a,ha,he⟩ := s.attains j hj
      refine ⟨a,ha,?_⟩
      dsimp only
      rw [G.avg_mul, ← mul_add, he]
      exact le_rfl
  have lo : (1-θ)*U i ≤ V i := by
    apply G.discrete_compare (fun j => (1-θ)*U j) V (fun j a => (1-θ)*K j a)
      (fun _ hj _ ha => mul_pos hmθ (G.cost_pos Q hj ha)) _ _ _ i
    · intro j hj
      simp [s.terminal j hj,res.terminal j hj]
    · intro j hj a ha
      rw [G.avg_mul, ← mul_add]
      exact mul_le_mul_of_nonneg_left (s.sub _ hj _ ha) hmθ.le
    · intro j hj
      obtain ⟨a,ha,_,hra⟩ := res.near j hj
      refine ⟨a,ha,?_⟩
      have h := (abs_le.mp hra).1
      change -ρ ≤ V j - (K j a + G.avg j a V) at h
      dsimp only
      linarith only [h,cost j hj a ha]
  change |V i-U i| ≤ θ * U i
  rw [abs_le]
  constructor <;> linarith only [lo,hi]

/-- The stated residual estimate for any certified lower bound on action
lengths. -/
theorem residual_bound (s : G.Solves Q U) (res : FullResidual G Q V ρ)
    (hh : 0 < h) (hr : 0 ≤ ρ) (hr' : ρ < Q.m*h)
    (step : ∀ i, G.active i → ∀ a, G.admissible i a → h ≤ ‖G.w i a‖)
    (i : I) (hi : G.active i) :
    |V i-U i| ≤ ρ / (Q.m*h) * (Q.M * D.r + Q.M * G.δ) :=
  (residual_relative s res hh hr hr' step i).trans
    (mul_le_mul_of_nonneg_left
      (s.uniform (mul_nonneg Q.Mpos.le G.radius_pos.le) (G.general_shield Q) i hi)
      (div_nonneg hr (mul_pos Q.mpos hh).le))

namespace Cartesian
variable (B : Cartesian D)

theorem lower_step (i : B.Site) (hi : B.grid.active i) (a : FaceAction B.Face)
    (ha : B.grid.admissible i a) : B.h ≤ ‖B.grid.w i a‖ := by
  obtain ⟨_,_,_,_,hm⟩ := Cube.face_chart B.Kpos B.hpos B.scale_lower a.1
  change B.h ≤ ‖∑ j, a.2 j • (B.pos (B.neighbor i a.1 j) - B.pos i)‖
  simp only [B.displacement hi]
  exact hm a.2 ha

/-- Combined continuum and numerical error on the actual integer grid.
The computed vector V need not itself be obtained by fast marching. -/
theorem certified_numerical_error (H : Data) {h : ℝ} (hh : 0 < h)
    {V : (automatic H.gauge hh).Site → ℝ} {ρ : ℝ}
    (res : FullResidual (automatic H.gauge hh).grid H.gauge V ρ)
    (hr : 0 ≤ ρ) (hr' : ρ < H.m*h) {ε : ℝ} (he : 0 < ε)
    (i : (automatic H.gauge hh).Site) (hi : (automatic H.gauge hh).active i) :
    let R := (automatic H.gauge hh).radius
    |V i - H.gauge.pathValue ((automatic H.gauge hh).pos i)| ≤
      ρ / (H.m*h) * (H.M * inradius H.Ω + H.M * R) +
        (H.M*R + (H.M^2/2 + H.L*H.M^2*inradius H.Ω/H.m)*ε +
          (Real.sqrt 3*H.M*inradius H.Ω/(2*H.m))*R/ε) := by
  obtain ⟨_,U,r⟩ := regular_3d H hh 0
  have h1 := residual_bound r.result.solves res hh hr hr'
    (automatic H.gauge hh).lower_step i hi
  exact (abs_sub_le _ (U i) _).trans (add_le_add h1 (r.result.accuracy ε he i hi))

end Cartesian
end Finsler.Regular
end
