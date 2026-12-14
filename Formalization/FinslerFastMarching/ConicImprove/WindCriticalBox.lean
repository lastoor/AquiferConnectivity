import ConicImprove.WindCriticalGrid
import ConicImprove.WindExact

/-!
# A finite rectangular terminal table, including every edge

The unconstrained full-plane problem and the rectangular table can be
compared without a padding halo when projecting onto the rectangle
does not increase terminal costs. We prove this for two weighted distance
wells and for the positive-part hinge used in the checks. This is not
a prescription for clipping evolving trajectories around obstacles.
-/

noncomputable section
namespace Conic.Wind.Critical
open Set
variable {m : Mesh} {s T G : ℝ} {x z : E} {g : E → ℝ} {lo hi i : I}

def box (lo hi : I) :=
  Finset.Icc lo.1 hi.1 ×ˢ Finset.Icc lo.2 hi.2

def inside (m : Mesh) (lo hi : I) (x : E) :=
  ∀ j, site m lo j ≤ x j ∧ x j ≤ site m hi j

def clamp (lo hi i : I) :=
  (max lo.1 (min hi.1 i.1), max lo.2 (min hi.2 i.2))

def Clippable (m : Mesh) (lo hi : I) (g : E → ℝ) :=
  ∀ i, g (site m (clamp lo hi i)) ≤ g (site m i)

theorem inside_node (m : Mesh) (hi' : i ∈ box lo hi) : inside m lo hi (site m i) := by
  have hh : 0 ≤ m.h/2 := div_nonneg m.mesh_pos.le (by norm_num)
  obtain ⟨⟨a,b⟩,⟨c,d⟩⟩ := show
      (lo.1 ≤ i.1 ∧ i.1 ≤ hi.1) ∧ (lo.2 ≤ i.2 ∧ i.2 ≤ hi.2) from by
    simpa [box] using hi'
  intro j
  fin_cases j
  · exact ⟨mul_le_mul_of_nonneg_left (Int.cast_le.mpr a) hh,
      mul_le_mul_of_nonneg_left (Int.cast_le.mpr b) hh⟩
  · exact ⟨mul_le_mul_of_nonneg_left (Int.cast_le.mpr c) hh,
      mul_le_mul_of_nonneg_left (Int.cast_le.mpr d) hh⟩

theorem clamp_mem (hb : (box lo hi).Nonempty) (j : I) :
    clamp lo hi j ∈ box lo hi := by
  obtain ⟨i,hi'⟩ := hb
  simp only [box,Finset.mem_product,Finset.mem_Icc,clamp] at hi' ⊢
  exact ⟨⟨le_max_left _ _,max_le (hi'.1.1.trans hi'.1.2) (min_le_left _ _)⟩,
    ⟨le_max_left _ _,max_le (hi'.2.1.trans hi'.2.2) (min_le_left _ _)⟩⟩

theorem clamp_axis (m : Mesh) (lo hi i : I) (j : Fin 2) :
    site m (clamp lo hi i) j = max (site m lo j) (min (site m hi j) (site m i j)) := by
  have hh : 0 ≤ m.h/2 := div_nonneg m.mesh_pos.le (by norm_num)
  fin_cases j <;> simp [clamp,Int.cast_max,Int.cast_min,mul_max_of_nonneg _ _ hh,
    mul_min_of_nonneg _ _ hh]

private theorem clamp_abs {l r x : ℝ} (hx : l ≤ x ∧ x ≤ r) (t : ℝ) :
    |max l (min r t) - x| ≤ |t-x| := by
  rcases le_total r t with h|h
  · rw [min_eq_left h,max_eq_right (hx.1.trans hx.2),abs_of_nonneg (sub_nonneg.mpr hx.2),
      abs_of_nonneg (sub_nonneg.mpr (hx.2.trans h))]
    linarith only [h]
  · rw [min_eq_right h]
    rcases le_total l t with hl|hl
    · rw [max_eq_right hl]
    · rw [max_eq_left hl,abs_of_nonpos (sub_nonpos.mpr hx.1),
        abs_of_nonpos (sub_nonpos.mpr (hl.trans hx.1))]
      linarith only [hl]

theorem clamp_distance (hx : inside m lo hi x) (i : I) :
    ‖site m (clamp lo hi i)-x‖ ≤ ‖site m i-x‖ := by
  rw [EuclideanSpace.norm_eq,EuclideanSpace.norm_eq]
  apply Real.sqrt_le_sqrt
  apply Finset.sum_le_sum
  intro j _
  rw [PiLp.sub_apply,PiLp.sub_apply,Real.norm_eq_abs,Real.norm_eq_abs,clamp_axis]
  exact pow_le_pow_left₀ (abs_nonneg _) (clamp_abs (hx j) _) 2

theorem covered_box (hs : 0 ≤ s) (hst : s < T) (hi' : i ∈ box lo hi)
    (hclip : Clippable m lo hi g) (G : ℝ) :
    Covered m s T G (site m i) g (box lo hi) ⟨i,hi'⟩ := by
  let f := fun j => kernel s T (site m i) (site m j) + g (site m j)
  refine ⟨Finset.inf'_le f hi',?_⟩
  intro z _ k
  let j := (tri m z).vertex k
  apply (Finset.inf'_le f (clamp_mem ⟨i,hi'⟩ j)).trans
  apply add_le_add _ (hclip j)
  have hd := duration_pos hs hst
  exact add_le_add le_rfl (div_le_div_of_nonneg_right
    (pow_le_pow_left₀ (norm_nonneg _) (clamp_distance (inside_node m hi') j) 2) (by positivity))

/-- No temporal accumulation: each output uses one direct transform
of the very same terminal values. The exact terminal slice is separate. -/
theorem box_error (hs : 0 ≤ s) (hst : s < T) (hG : 0 ≤ G) (hg : Terminal G g)
    (hi' : i ∈ box lo hi) (hclip : Clippable m lo hi g) :
    let gap := transform m s T (site m i) g (box lo hi) ⟨i,hi'⟩ -
      law.value id g admissible s T (site m i)
    0 ≤ gap ∧ gap ≤ (2 + Real.sqrt 2)/4 * G * (m.h/2) :=
  transform_error hs hst hG hg (covered_box hs hst hi' hclip G)

/-- For an arbitrary terminal function with no clipping property,
an explicit halo suffices instead. -/
theorem halo_error (hs : 0 ≤ s) (hst : s < T) (hG : 0 ≤ G) (hg : Terminal G g)
    (hi' : i ∈ box lo hi) (pad : ∀ j,
      site m lo j + (duration s T*G + m.h/2) ≤ site m i j ∧
      site m i j + (duration s T*G + m.h/2) ≤ site m hi j) :
    let gap := transform m s T (site m i) g (box lo hi) ⟨i,hi'⟩ -
      law.value id g admissible s T (site m i)
    0 ≤ gap ∧ gap ≤ allowance m G := by
  apply transform_error hs hst hG hg
  let f := fun j => kernel s T (site m i) (site m j) + g (site m j)
  refine ⟨Finset.inf'_le f hi',?_⟩
  intro z hz k
  let w := (tri m z).vertex k
  apply Finset.inf'_le f
  have h : inside m lo hi (site m w) := by
    intro j
    have h₁ : |z j - site m i j| ≤ duration s T * G := by
      rw [← Real.norm_eq_abs, ← PiLp.sub_apply]
      exact (PiLp.norm_apply_le _ _).trans hz
    have h₂ : |site m w j - z j| ≤ m.h/2 := tri_coordinate m z k j
    constructor <;> linarith only [(pad j).1,(pad j).2,(abs_le.mp h₁).1,(abs_le.mp h₁).2,
      (abs_le.mp h₂).1,(abs_le.mp h₂).2]
  have hh : 0 < m.h/2 := half_pos m.mesh_pos
  have h₁ := h 0
  have h₂ := h 1
  simp only [site_fst,site_snd,mul_le_mul_iff_of_pos_left hh,Int.cast_le] at h₁ h₂
  exact Finset.mem_product.mpr ⟨Finset.mem_Icc.mpr h₁,Finset.mem_Icc.mpr h₂⟩

/-- Nonconvex terminal data with two distinct interior wells. -/
def twoWells (p q : E) (a b c d : ℝ) (x : E) :=
  min (c + a*‖x-p‖) (d + b*‖x-q‖)

theorem wells_clipped {p q : E} {a b : ℝ} (hp : inside m lo hi p) (hq : inside m lo hi q)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (c d : ℝ) :
    Clippable m lo hi (twoWells p q a b c d) := by
  intro j
  exact min_le_min (add_le_add le_rfl (mul_le_mul_of_nonneg_left (clamp_distance hp j) ha))
    (add_le_add le_rfl (mul_le_mul_of_nonneg_left (clamp_distance hq j) hb))

theorem wells_terminal (p q : E) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (c d : ℝ) :
    Terminal (max a b) (twoWells p q a b c d) := by
  intro x y
  have h (z : E) (r w : ℝ) (hr : 0 ≤ r) (hG : r ≤ max a b) :
      |w+r*‖x-z‖ - (w+r*‖y-z‖)| ≤ max a b * ‖x-y‖ := by
    rw [add_sub_add_left_eq_sub, ← mul_sub, abs_mul, abs_of_nonneg hr]
    have hl : |‖x-z‖ - ‖y-z‖| ≤ ‖x-y‖ := by
      simpa only [sub_sub_sub_cancel_right] using abs_norm_sub_norm_le (x-z) (y-z)
    exact mul_le_mul hG hl (abs_nonneg _) (hr.trans hG)
  exact (abs_min_sub_min_le_max _ _ _ _).trans
    (max_le (h p a c ha (le_max_left _ _)) (h q b d hb (le_max_right _ _)))

theorem benchmark_clipped (h : site m lo 0 ≤ -2) : Clippable m lo hi benchmark := by
  intro j
  unfold benchmark
  rw [clamp_axis]
  apply max_le (le_max_left _ _)
  rw [add_max]
  exact max_le ((show 2 + site m lo 0 ≤ 0 by linarith).trans (le_max_left _ _))
    ((add_le_add le_rfl (min_le_right _ _)).trans (le_max_right _ _))

end Conic.Wind.Critical
