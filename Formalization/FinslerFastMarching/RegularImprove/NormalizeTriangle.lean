import StencilCount.Chart
import Mathlib.Analysis.Convex.Gauge
import Mathlib.Analysis.Normed.Module.Convex

/-!
# A quantitative affine frame for a compact convex planar body

Pick a maximum-area triangle. In its affine coordinates, *each* barycentric
coordinate of any point of the body lies between -1 and 1, since replacing
one vertex cannot enlarge the area. The centroid and one sixth of the two
edge vectors thus sandwich the transformed body between the Euclidean
unit ball and the ball of radius 16. The proof is independent of the shape
and conditioning of the original sublevel.
-/
noncomputable section
namespace Finsler.StencilCount.Normalization
open Finsler.Geometry
open scoped Topology

def area (a b c : Plane) : ℝ :=
  (b 0 - a 0)*(c 1 - a 1) - (b 1 - a 1)*(c 0 - a 0)

def center (a b c : Plane) : Plane := (1/3:ℝ) • (a + b + c)

def basis (a b c : Plane) : Plane →ₗ[ℝ] Plane where
  toFun y := (y 0 / 6) • (b-a) + (y 1 / 6) • (c-a)
  map_add' y z := by
    simp only [PiLp.add_apply, add_div, add_smul]
    abel
  map_smul' t y := by
    simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply, smul_add, smul_smul,
      mul_div_assoc]

def imagePoint (a b c y : Plane) : Plane := center a b c + basis a b c y

lemma imagePoint_formula (a b c y : Plane) :
    imagePoint a b c y = (1/3 - y 0/6 - y 1/6) • a + (1/3 + y 0/6) • b +
      (1/3 + y 1/6) • c := by
  change (1/3:ℝ) • (a+b+c) + ((y 0 / 6) • (b-a) + (y 1 / 6) • (c-a)) = _
  module

lemma image_point_small {K : Set Plane} (hc : Convex ℝ K)
    {a b c : Plane} (ha : a ∈ K) (hb : b ∈ K) (hd : c ∈ K)
    {y : Plane} (hy : ‖y‖ ≤ 1) : imagePoint a b c y ∈ K := by
  let z : Fin 3 → Plane := ![a,b,c]
  let p : Fin 3 → ℝ := ![1/3 - y 0/6 - y 1/6, 1/3 + y 0/6, 1/3 + y 1/6]
  have coord : ∀ i, |y i| ≤ 1 := fun i => by
    rw [← Real.norm_eq_abs]; exact (PiLp.norm_apply_le y i).trans hy
  have hp : ∀ i ∈ Finset.univ, 0 ≤ p i := by
    intro i _
    obtain ⟨h₀,h₁⟩ := abs_le.mp (coord 0)
    obtain ⟨h₂,h₃⟩ := abs_le.mp (coord 1)
    fin_cases i <;> simp [p] <;> linarith
  have hsum : ∑ i, p i = 1 := by simp [p, Fin.sum_univ_three]; ring
  have hz : ∀ i ∈ Finset.univ, z i ∈ K := by
    intro i _
    fin_cases i <;> simp [z, ha, hb, hd]
  rw [imagePoint_formula]
  simpa only [Fin.sum_univ_three, z, p, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one, Matrix.cons_val_succ, Matrix.cons_val_two] using hc.sum_mem hp hsum hz

lemma area_left (a b c y : Plane) :
    area a (imagePoint a b c y) c = (1/3 + y 0/6) * area a b c := by
  simp only [imagePoint_formula, area, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  ring

lemma area_right (a b c y : Plane) :
    area a b (imagePoint a b c y) = (1/3 + y 1/6) * area a b c := by
  simp only [imagePoint_formula, area, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  ring

/-- Cramer's rule for the centroid-scaled frame, proved directly. -/
lemma image_point_surjective {a b c : Plane} (hne : area a b c ≠ 0) (x : Plane) :
    ∃ y, imagePoint a b c y = x := by
  let s := area a x c / area a b c
  let t := area a b x / area a b c
  refine ⟨!₂[6*s-2,6*t-2], ?_⟩
  rw [imagePoint_formula]
  ext i
  fin_cases i <;> simp [s,t] <;> field_simp <;> unfold area <;> ring

/-- The container is explicit; only the extremizing triangle is chosen. -/
structure Frame (K : Set Plane) where
  p : Plane
  A : Plane →ₗ[ℝ] Plane
  center_mem : p ∈ K
  onto : ∀ x, ∃ y, p + A y = x
  inner : ∀ y, ‖y‖ ≤ 1 → p + A y ∈ K
  outer : ∀ y, p + A y ∈ K → ‖y‖ ≤ 16

theorem frame_exists {K : Set Plane} (hk : IsCompact K) (hc : Convex ℝ K)
    (hn : ∃ a ∈ K, ∃ b ∈ K, ∃ c ∈ K, area a b c ≠ 0) : Nonempty (Frame K) := by
  obtain ⟨x,hx,y,hy,z,hz,hn⟩ := hn
  let f := fun p : Plane × Plane × Plane => |area p.1 p.2.1 p.2.2|
  have cts : Continuous f := by unfold f area; fun_prop
  obtain ⟨⟨a,b,c⟩,⟨ha,hb,hd⟩,hmax⟩ :=
    (hk.prod (hk.prod hk)).exists_isMaxOn ⟨(x,y,z),hx,hy,hz⟩ cts.continuousOn
  have major : ∀ l ∈ K, ∀ n ∈ K, ∀ q ∈ K, |area l n q| ≤ |area a b c| :=
    fun l hl n hn q hq => @hmax (l,n,q) ⟨hl,hn,hq⟩
  have pos := (abs_pos.mpr hn).trans_le (major x hx y hy z hz)
  have small := fun y h => image_point_small hc ha hb hd (y:=y) h
  refine ⟨⟨center a b c,basis a b c,?_,image_point_surjective (abs_pos.mp pos),
    small,?_⟩⟩
  · simpa only [imagePoint, map_zero, add_zero] using small 0 (by simp)
  · intro u hu
    change imagePoint a b c u ∈ K at hu
    have h₀ := major a ha _ hu c hd
    have h₁ := major a ha b hb _ hu
    rw [area_left, abs_mul] at h₀
    rw [area_right, abs_mul] at h₁
    have bound : ∀ t : ℝ, |1/3+t/6| * |area a b c| ≤ |area a b c| → t^2 ≤ 64 := by
      intro t ht
      have le : |1/3 + t/6| ≤ 1 := le_of_mul_le_mul_right (by simpa only [one_mul] using ht) pos
      obtain ⟨hl,hr⟩ := abs_le.mp le
      have a₁ : -8 ≤ t := by linarith
      have a₂ : t ≤ 8 := by linarith
      nlinarith
    apply (sq_le_sq₀ (norm_nonneg _) (by norm_num : (0:ℝ) ≤ 16)).mp
    rw [norm_plane]
    linarith only [bound _ h₀, bound _ h₁]

namespace Frame
variable {K : Set Plane} (B : Frame K)

def normalized : Set Plane := {x | B.p + B.A x ∈ K}

lemma normalized_convex (hc : Convex ℝ K) : Convex ℝ B.normalized := by
  intro x hx y hy a b ha hb hab
  change B.p + B.A (a • x + b • y) ∈ K
  rw [map_add, map_smul, map_smul,
    show B.p + (a • B.A x + b • B.A y) = a • (B.p + B.A x) + b • (B.p + B.A y) by
      rw [smul_add, smul_add, add_add_add_comm, ← add_smul, hab, one_smul]]
  exact hc hx hy ha hb hab

lemma normalized_closed (hk : IsClosed K) : IsClosed B.normalized :=
  hk.preimage (continuous_const.add B.A.continuous_of_finiteDimensional)

lemma normalized_ball : Metric.ball 0 1 ⊆ B.normalized := by
  intro x hx
  exact B.inner x (le_of_lt (by simpa [Metric.mem_ball, dist_eq_norm] using hx))

lemma normalized_nhds : B.normalized ∈ 𝓝 0 :=
  Filter.mem_of_superset (Metric.ball_mem_nhds _ zero_lt_one) B.normalized_ball

lemma normalized_bounds (hc : Convex ℝ K) : GaugeBounds (gauge B.normalized) (1/16) 1 := by
  have hab := absorbent_nhds_zero (𝕜 := ℝ) B.normalized_nhds
  refine ⟨by norm_num,by norm_num,gauge_add_le (B.normalized_convex hc) hab,
    fun _ ht x => gauge_smul_of_nonneg ht x,?_,?_⟩
  · intro x
    rw [one_div, ← div_eq_inv_mul]
    apply le_gauge_of_subset_closedBall hab (by norm_num)
    intro y hy
    simpa [Metric.mem_closedBall, dist_eq_norm] using B.outer _ hy
  · intro x
    simpa only [one_mul] using (mul_gauge_le_norm (x := x) B.normalized_ball)

lemma normalized_outer (hk : IsClosed K) (hc : Convex ℝ K) (x : Plane)
    (hx : gauge B.normalized x ≤ 1) : B.p + B.A x ∈ K := by
  have h := (gauge_le_one_iff_mem_closure (B.normalized_convex hc) B.normalized_nhds).mp hx
  rwa [(B.normalized_closed hk).closure_eq] at h

end Frame
end Finsler.StencilCount.Normalization
end
