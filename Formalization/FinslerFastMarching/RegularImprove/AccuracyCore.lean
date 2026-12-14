import RegularError.Path
import Geometry.AdaptiveSolve

/-!
# Comparing only the transverse interpolation noise

A physical jump zⱼ is split into vⱼ, pointing along the chosen direction,
and a centered error zⱼ−vⱼ. Importantly the vⱼ need *not* have a common
length. This avoids charging the spread of primitive denominators as
spurious diffusion. The estimates below are for the original scheme and
actual continuum path value, not a modified near-boundary scheme.
-/
namespace Finsler.Accuracy
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}

structure Split (G : Grid D I A) (i : I) (a : A) (q R : ℝ) where
  v : Fin 3 → E
  along : ∀ j, ∃ t : ℝ, 0 ≤ t ∧ v j = t • G.w i a
  mean : ∑ j, G.p i a j • v j = G.w i a
  radius : ∀ j, ‖v j‖ ≤ R
  spread : (∑ j, G.p i a j * ‖G.z i a j - v j‖^2) ≤ q * ‖G.w i a‖

def Quality (G : Grid D I A) (q R : ℝ) : Prop :=
  ∀ i, G.active i → ∀ a, G.admissible i a → Nonempty (Split G i a q R)

namespace Split
variable {i : I} {a : A} {q R ε : ℝ} (S : Split G i a q R)

theorem weighted_ray (hi : G.active i) (ha : G.admissible i a)
    {f : E → ℝ} (hf : ∀ t : ℝ, 0 ≤ t → ∀ x : E, f (t • x) = t * f x) :
    ∑ j, G.p i a j * f (S.v j) = f (G.w i a) := by
  choose t ht hv using S.along
  have hw := S.mean
  simp only [hv, smul_smul, ← Finset.sum_smul] at hw
  have eq : ∑ j, G.p i a j * t j = 1 := by
    have h0 : (∑ j, G.p i a j * t j - 1) • G.w i a = 0 := by
      rw [sub_smul, hw, one_smul, sub_self]
    exact sub_eq_zero.mp ((smul_eq_zero.mp h0).resolve_right (G.nonzero i hi a ha))
  simp only [hv, hf _ (ht _), ← mul_assoc, ← Finset.sum_mul, eq, one_mul]

theorem weighted_norm (hi : G.active i) (ha : G.admissible i a) :
    ∑ j, G.p i a j * ‖S.v j‖ = ‖G.w i a‖ :=
  S.weighted_ray hi ha (f := norm) (fun t ht v => by rw [norm_smul, Real.norm_of_nonneg ht])

theorem weighted_pen (hi : G.active i) (ha : G.admissible i a) (he : 0 < ε) (y : E) :
    (∑ j, G.p i a j * pen ε (G.pos (G.next i a j)) (y + S.v j)) ≤
      pen ε (G.pos i) y + kpen ε * (q * ‖G.w i a‖) := by
  let e := fun j => G.z i a j - S.v j
  have he0 : ∑ j, G.p i a j • e j = 0 := by
    simp only [e, smul_sub, Finset.sum_sub_distrib, S.mean, Grid.w, sub_self]
  have hinner : ∑ j, G.p i a j * ⟪slope ε (G.pos i) y, e j⟫_ℝ = 0 := by
    simp only [← real_inner_smul_right, ← inner_sum, he0, inner_zero_right]
  have eq (j) : pen ε (G.pos (G.next i a j)) (y + S.v j) =
      pen ε (G.pos i) y + ⟪slope ε (G.pos i) y, e j⟫_ℝ + kpen ε * ‖e j‖^2 := by
    rw [← pen_add he]
    unfold pen e Grid.z
    rw [show G.pos i + (G.pos (G.next i a j) - G.pos i - S.v j) - y =
      G.pos (G.next i a j) - (y + S.v j) by abel]
  simp only [eq, mul_add, Finset.sum_add_distrib, G.weighted_const hi ha, hinner, add_zero]
  rw [← Finset.sum_congr rfl (g := fun j => G.p i a j * (kpen ε * ‖e j‖ ^ 2))
    (f := fun j => kpen ε * (G.p i a j * ‖e j‖ ^ 2)) (by intros; ring), ← Finset.mul_sum]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left S.spread (kpen_pos he).le)

end Split

/-- Extend straight-segment comparison to arbitrary endpoints by
stopping at the first crossing. The resulting bound uses the frozen
anisotropic gauge, not M times Euclidean length. -/
theorem chord_exit (Q : Gauge D) {y : E} (hy : y ∈ D.inside) (d : E) :
    Q.polyValue y ≤ Q.F y d + Q.L * ‖d‖^2 + Q.polyValue (y+d) := by
  by_cases hz : y+d ∈ D.body
  · have h := Q.fare_F y (y+d)
    rw [add_sub_cancel_left] at h
    exact (Q.poly_prepend hy hz).trans (add_le_add_right h _)
  have ex : ∃ p ∈ segment ℝ y (y+d), p ∈ D.body ∧ p ∉ D.inside := by
    classical
    by_contra! hn
    have cover : segment ℝ y (y+d) ⊆ D.inside ∪ D.bodyᶜ := by
      intro z h
      by_cases h' : z ∈ D.body
      · exact Or.inl (hn z h h')
      · exact Or.inr h'
    obtain ⟨z, _, hi, he⟩ := (convex_segment (𝕜 := ℝ) y (y+d)).isPreconnected _ _
      D.isOpen D.compact.isClosed.isOpen_compl cover ⟨y, left_mem_segment .., hy⟩
      ⟨y+d, right_mem_segment .., hz⟩
    exact he (D.incl hi)
  obtain ⟨p, h, hp, he⟩ := ex
  rw [segment_eq_image'] at h
  obtain ⟨t, ⟨ht, ht'⟩, rfl⟩ := h
  simp only [add_sub_cancel_left] at hp he
  have h1 := Q.poly_prepend hy hp
  rw [Q.poly_zero he, add_zero] at h1
  have h2 := Q.fare_F y (y + t • d)
  rw [add_sub_cancel_left, Q.hom y (D.incl hy) t ht, norm_smul, Real.norm_of_nonneg ht] at h2
  have hf := (mul_nonneg Q.mpos.le (norm_nonneg d)).trans (Q.lower y (D.incl hy) d)
  have hd := sq_le_sq₀ (mul_nonneg ht (norm_nonneg d)) (norm_nonneg d)
  have h3 := mul_le_of_le_one_left (norm_nonneg d) ht'
  linarith only [h1,h2,mul_le_of_le_one_left hf ht',
    mul_le_mul_of_nonneg_left (hd.mpr h3) Q.Lnn, Q.poly_nn (y+d)]

end
end Finsler.Accuracy
