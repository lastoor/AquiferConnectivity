import ConicImprove.Wind

/-!
# Actual transverse lattice and two-triangle interpolation

The infinite lattice avoids an artificial transverse boundary. For each
departure point choose a square by flooring both coordinates, then choose
one of its two right triangles by comparing fractional parts. The three
weights sum to one, reproduce the point exactly, and have a uniform
support radius. These results apply to every point, including seams,
negative coordinates and exact nodes.
-/

noncomputable section
namespace Conic.Wind

def site (m : Mesh) (i : I) : E :=
  (WithLp.equiv 2 (Fin 2 → ℝ)).symm ![(m.h/2) * (i.1 : ℝ), (m.h/2) * (i.2 : ℝ)]

@[simp] theorem site_fst (m : Mesh) (i : I) : site m i 0 = (m.h/2) * (i.1 : ℝ) := rfl
@[simp] theorem site_snd (m : Mesh) (i : I) : site m i 1 = (m.h/2) * (i.2 : ℝ) := rfl

def corner (m : Mesh) (x : E) : I :=
  (⌊x 0 / (m.h/2)⌋, ⌊x 1 / (m.h/2)⌋)

def frac (m : Mesh) (x : E) (j : Fin 2) : ℝ := Int.fract (x j / (m.h/2))

theorem frac_pos (m : Mesh) (x : E) (j : Fin 2) : 0 ≤ frac m x j := Int.fract_nonneg _
theorem frac_lt (m : Mesh) (x : E) (j : Fin 2) : frac m x j < 1 := Int.fract_lt_one _

theorem reconstruct (m : Mesh) (x : E) (j : Fin 2) :
    site m (corner m x) j + (m.h/2) * frac m x j = x j := by
  have hh := m.mesh_pos
  have h : m.h/2 ≠ 0 := by positivity
  have eq : site m (corner m x) j = (m.h/2) * (⌊x j / (m.h/2)⌋ : ℝ) := by
    fin_cases j <;> rfl
  rw [eq, ← mul_add, frac, Int.floor_add_fract, mul_div_cancel₀ _ h]

/-- The shared diagonal joins the lower left to the upper right. -/
def tri (m : Mesh) (x : E) : Triangle I :=
  let l := corner m x
  let u := frac m x 0
  let v := frac m x 1
  if hv : v ≤ u then
    { vertex := ![l, (l.1+1,l.2), (l.1+1,l.2+1)]
      weight := ![1-u,u-v,v]
      nonneg := by
        intro j
        fin_cases j
        · exact sub_nonneg.mpr (frac_lt m x 0).le
        · exact sub_nonneg.mpr hv
        · exact frac_pos m x 1
      total := by simp [Fin.sum_univ_three] }
  else
    { vertex := ![l, (l.1,l.2+1), (l.1+1,l.2+1)]
      weight := ![1-v,v-u,u]
      nonneg := by
        intro j
        fin_cases j
        · exact sub_nonneg.mpr (frac_lt m x 1).le
        · exact sub_nonneg.mpr (le_of_not_ge hv)
        · exact frac_pos m x 0
      total := by simp [Fin.sum_univ_three] }

theorem tri_mean (m : Mesh) (x : E) : (tri m x).mean (site m) = x := by
  apply PiLp.ext
  intro j
  refine Eq.trans ?_ (reconstruct m x j)
  unfold tri
  dsimp only
  split <;> fin_cases j <;>
    simp [Triangle.mean, Fin.sum_univ_three, PiLp.add_apply, PiLp.smul_apply] <;> ring

theorem tri_vertices (m : Mesh) (x : E) (k : Fin 3) (j : Fin 2) :
    site m ((tri m x).vertex k) j = site m (corner m x) j ∨
    site m ((tri m x).vertex k) j = site m (corner m x) j + m.h/2 := by
  unfold tri
  dsimp only
  split <;> fin_cases k <;> fin_cases j <;> simp [mul_add]

theorem tri_coordinate (m : Mesh) (x : E) (k : Fin 3) (j : Fin 2) :
    |site m ((tri m x).vertex k) j - x j| ≤ m.h/2 := by
  have hh : 0 ≤ m.h / 2 := div_nonneg m.mesh_pos.le (by norm_num)
  have h₁ := mul_nonneg hh (frac_pos m x j)
  have h₂ := mul_le_mul_of_nonneg_left (frac_lt m x j).le hh
  have h₃ := reconstruct m x j
  rcases tri_vertices m x k j with h | h <;> rw [h] <;>
    apply abs_le.mpr <;> constructor <;> linarith only [h₁, h₂, h₃, hh]

theorem tri_bound (m : Mesh) (x : E) (k : Fin 3) :
    ‖site m ((tri m x).vertex k) - x‖ ≤ m.h := by
  rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]
  apply Real.sqrt_le_iff.mpr
  refine ⟨m.mesh_pos.le, ?_⟩
  have b (j : Fin 2) : ‖(site m ((tri m x).vertex k) - x) j‖^2 ≤ (m.h/2)^2 := by
    rw [PiLp.sub_apply, Real.norm_eq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (tri_coordinate m x k j) 2
  linarith only [b 0, b 1, sq_nonneg m.h]

end Conic.Wind
