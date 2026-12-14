import StencilCount.Plane

/-! # From normalized sublevels to a sharp real chart cover

The hypotheses of this theorem are about single convex bodies, not meshes:
a normalized gauge G for each nonempty sublevel with a quantitative inner
dilate covering the layer. In particular no hypothesis gives a triangle
count, discrete cover, or causal margin. An affine normalization algorithm
and integer snap rounding are not part of this theorem.
-/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section
open scoped Classical
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def Layer (F : V → ℝ) (P : V → Prop) (t : ℝ) (x : V) : Prop :=
  P x ∧ t ≤ F x ∧ F x ≤ 9*t/8

/-- A normalized sublevel and the affine map back to its cube-face plane. -/
structure Section (F : V → ℝ) (P : V → Prop) (t M : ℝ) where
  G : Plane → ℝ
  c : V
  L : Plane →ₗ[ℝ] V
  d : ℝ
  scale : t / (1024*M) ≤ d
  small : d ≤ 1 / 2
  bounds : GaugeBounds G (1/16) 1
  outer : ∀ y, G y ≤ 1 → F (c + L y) ≤ 7*t/6
  inner : ∀ x, Layer F P t x → ∃ y, G y ≤ 1-257*d/256 ∧ c + L y = x

lemma triangle_vertex {W : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W]
    (z : Fin 3 → W) (i : Fin 3) : Hit z (z i) := by
  let p := fun j => if j = i then (1:ℝ) else 0
  refine ⟨p,⟨?_,?_⟩,?_⟩
  · intro j; unfold p; split <;> norm_num
  · simp [p]
  · simp [bary,p,ite_smul]

lemma map_triangle (z : Fin 3 → Plane) (c : V) (L : Plane →ₗ[ℝ] V)
    {y : Plane} (hy : Hit z y) : Hit (fun i => c + L (z i)) (c + L y) := by
  obtain ⟨p,hp,rfl⟩ := hy
  refine ⟨p,hp,?_⟩
  simp only [bary, smul_add, Finset.sum_add_distrib, ← Finset.sum_smul,
    hp.2, one_smul, map_sum, map_smul]

theorem section_cover {F : V → ℝ} {P : V → Prop} {m M t : ℝ}
    (hg : GaugeBounds F m M) (ht : m ≤ t)
    (normed : (∃ x, Layer F P t x) → Nonempty (Section F P t M)) :
    ∃ S : Finset (Fin 3 → V), (S.card : ℝ) ≤ 621441504 * Real.sqrt (1024 * M / t) ∧
      (∀ z ∈ S, ChartMargin F z (m/2)) ∧
      ∀ x, Layer F P t x → ∃ z ∈ S, Hit z x := by
  by_cases empty : ∃ x, Layer F P t x
  · obtain ⟨N⟩ := normed empty
    have ht' := hg.positive.trans_le ht
    have hM := hg.upper_pos
    have hd := lt_of_lt_of_le (by positivity : 0 < t / (1024*M)) N.scale
    obtain ⟨S,hcard,href,hcover⟩ := plane_inset N.bounds hd N.small
    let f := fun (z : Fin 3 → Plane) (i : Fin 3) => N.c + N.L (z i)
    let keep := (S.image f).filter (fun z => ∃ x, Layer F P t x ∧ Hit z x)
    refine ⟨keep,?_,?_,?_⟩
    · have hc : (keep.card:ℝ) ≤ (S.card:ℝ) := by
        exact_mod_cast (Finset.card_filter_le _ _).trans (Finset.card_image_le (f := f) (s := S))
      apply (hc.trans hcard).trans
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      apply Real.sqrt_le_sqrt
      rw [div_le_iff₀ hd, div_mul_eq_mul_div, le_div_iff₀ ht',one_mul]
      exact (div_le_iff₀' (by positivity)).mp N.scale
    · intro z hz
      obtain ⟨hmem,x,hx,hit⟩ := Finset.mem_filter.mp hz
      obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hmem
      obtain ⟨p,hp,rfl⟩ := hit
      have h : ∀ i j, F ((2:ℝ) • f a i - f a j) ≤ 7*t/6 := by
        intro i j
        have h' := N.outer _ (href a ha _ _ (triangle_vertex a i) (triangle_vertex a j))
        rw [map_sub,map_smul] at h'
        unfold f
        rw [show (2:ℝ) • (N.c + N.L (a i)) - (N.c + N.L (a j)) =
          N.c + ((2:ℝ) • N.L (a i) - N.L (a j)) by module]
        exact h'
      intro q hq i
      exact (show m/2 ≤ t/2 by linarith).trans (retained_margin hg h hp hx.2.1 q hq i)
    · intro x hx
      obtain ⟨y,hy,e⟩ := N.inner x hx
      obtain ⟨a,ha,hit⟩ := hcover y hy
      have h := map_triangle a N.c N.L hit
      rw [e] at h
      exact ⟨f a,Finset.mem_filter.mpr ⟨Finset.mem_image.mpr ⟨a,ha,rfl⟩, x,hx,h⟩,h⟩
  · exact ⟨∅, by simp, fun z h => by simp at h,
      fun x hx => (empty ⟨x,hx⟩).elim⟩

/-- Every point in the target chart is covered. Count and margin are derived
from single-body normalization data; there is no per-layer count assumption. -/
theorem sharp_chart {F : V → ℝ} {P : V → Prop} {m M : ℝ}
    (hg : GaugeBounds F m M)
    (extent : ∀ x, P x → m ≤ F x ∧ F x ≤ 2*M)
    (normalization : ∀ t, m ≤ t → (∃ x, Layer F P t x) → Nonempty (Section F P t M)) :
    ∃ S : Finset (Fin 3 → V),
      (S.card : ℝ) ≤ (621441504 * 32 * 18) * Real.sqrt (M/m) ∧
      (∀ z ∈ S, ChartMargin F z (m/2)) ∧
      ∀ x, P x → ∃ z ∈ S, Hit z x := by
  have hm := hg.positive
  have hM := hg.upper_pos
  let t := fun j : ℕ => m * (9/8:ℝ)^j
  have hq : (1:ℝ) < 9/8 := by norm_num
  have ht (j : ℕ) : m ≤ t j := le_mul_of_one_le_right hm.le (one_le_pow₀ hq.le)
  choose S hc hs hx using fun j => section_cover hg (ht j) (normalization _ (ht j))
  obtain ⟨J,hJ⟩ := pow_unbounded_of_one_lt (2*M/m) hq
  refine ⟨(Finset.range J).biUnion S,?_,?_,?_⟩
  · have hcard : (((Finset.range J).biUnion S).card:ℝ) ≤
        ∑ j ∈ Finset.range J, ((S j).card:ℝ) := by
      rw [← Nat.cast_sum]
      exact_mod_cast Finset.card_biUnion_le
    apply hcard.trans
    apply (Finset.sum_le_sum (s:=Finset.range J) (fun j _ => hc j)).trans
    rw [← Finset.mul_sum]
    have hratio (j : ℕ) (_ : j < J) :
        1024 * M / t j ≤ 1024 * (M/m) * ((17/18)^2)^j := by
      rw [show 1024 * M / t j = 1024 * (M/m) * (8/9)^j by
        unfold t; rw [← div_div,mul_div_assoc,div_eq_mul_inv _ ((9/8:ℝ)^j), ← inv_pow, inv_div]]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num)
        (by norm_num : (8/9:ℝ) ≤ (17/18)^2) j) (by positivity)
    have hb := geometric_sqrt_sum (by positivity : 0 ≤ 1024 * (M/m))
      (by norm_num : (0:ℝ) ≤ 17/18) (by norm_num) J _ hratio
    rw [Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 1024),
      show Real.sqrt 1024 = 32 by
        rw [show (1024:ℝ) = 32^2 by norm_num, Real.sqrt_sq (by norm_num)],
      le_div_iff₀ (by norm_num : (0:ℝ) < 1-17/18)] at hb
    linarith only [hb]
  · intro z hz
    obtain ⟨j,_,h⟩ := Finset.mem_biUnion.mp hz
    exact hs j z h
  · intro x h
    obtain ⟨hl,hu⟩ := extent x h
    obtain ⟨j,h₁,h₂⟩ := exists_nat_pow_near ((one_le_div hm).mpr hl) hq
    have hj : j < J := by
      by_contra! hb
      have hz := pow_le_pow_right₀ hq.le hb
      linarith only [hJ,hz,h₁,div_le_div_of_nonneg_right hu hm.le]
    rw [le_div_iff₀ hm] at h₁
    rw [div_lt_iff₀ hm,pow_succ] at h₂
    have mem : Layer F P (t j) x := by
      unfold Layer t
      exact ⟨h, by linarith, by linarith⟩
    obtain ⟨z,hz,hit⟩ := hx j x mem
    exact ⟨z,Finset.mem_biUnion.mpr ⟨j,Finset.mem_range.mpr hj,hz⟩,hit⟩

end
end Finsler.StencilCount
