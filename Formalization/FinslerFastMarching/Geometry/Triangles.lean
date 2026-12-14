import Geometry.Cube

/-! # Triangulation, directional completeness, and the common normal -/
namespace Finsler.Geometry.Cube
noncomputable section
open scoped InnerProductSpace
variable {N : ℕ}

/-- Local vertices of the lower-left or upper-right triangle. -/
def ξ (upper : Bool) : Fin 3 → ℝ := if upper then ![1,0,1] else ![0,1,0]
def υ (upper : Bool) : Fin 3 → ℝ := if upper then ![1,1,0] else ![0,0,1]

lemma corner_binary (b : Bool) (j : Fin 3) :
    (ξ b j = 0 ∨ ξ b j = 1) ∧ (υ b j = 0 ∨ υ b j = 1) := by
  cases b <;> fin_cases j <;> simp [ξ, υ]

lemma corner_unit (b : Bool) (j : Fin 3) :
    (0 ≤ ξ b j ∧ ξ b j ≤ 1) ∧ (0 ≤ υ b j ∧ υ b j ≤ 1) := by
  obtain ⟨h1,h2⟩ := corner_binary b j
  rcases h1 with h1|h1 <;> rcases h2 with h2|h2 <;> norm_num [h1,h2]

def point (f : Face N) (j : Fin 3) : E :=
  chart f.1 f.2.1 (coord f.2.2.1 (ξ f.2.2.2.2 j)) (coord f.2.2.2.1 (υ f.2.2.2.2 j))

theorem point_normal (f : Face N) (j : Fin 3) :
    ⟪normal f.1 f.2.1, point f j⟫_ℝ = 1 := normal_chart _ _ _ _

theorem point_norm (hN : 0 < N) (f : Face N) (j : Fin 3) :
    ‖point f j‖ ≤ Real.sqrt 3 := by
  obtain ⟨⟨hx,hx'⟩,⟨hy,hy'⟩⟩ := corner_unit f.2.2.2.2 j
  exact chart_norm (coord_bound hN _ hx hx') (coord_bound hN _ hy hy')

theorem point_dist (hN : 0 < N) (f : Face N) (j k : Fin 3) :
    ‖point f j - point f k‖ ≤ Real.sqrt 3 * (N:ℝ)⁻¹ := by
  obtain ⟨hx,hy⟩ := corner_unit f.2.2.2.2 j
  obtain ⟨hx',hy'⟩ := corner_unit f.2.2.2.2 k
  exact chart_dist (by positivity) (coord_dist hN _ hx hx') (coord_dist hN _ hy hy')

theorem two_triangles (i : Fin 3) (b : Bool) (l k : Fin (2*N)) {u v : ℝ}
    (hu : 0 ≤ u ∧ u ≤ 1) (hv : 0 ≤ v ∧ v ≤ 1) :
    ∃ (upper : Bool) (p : Fin 3 → ℝ), Simplex p ∧
      bary (point (N := N) (i,b,l,k,upper)) p = chart i b (coord l u) (coord k v) := by
  rcases le_total (u + v) 1 with huv|huv
  · refine ⟨false, ![1-u-v,u,v], ⟨?_,?_⟩, swap_ext i ?_⟩
    · intro j
      fin_cases j <;> simp <;> linarith [hu.1, hv.1]
    · simp [Fin.sum_univ_three]
      ring
    · intro j
      simp only [bary, Fin.sum_univ_three, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul,
        point, chart_apply]
      fin_cases j <;> simp [ξ, υ, coord] <;> ring
  · refine ⟨true, ![u+v-1,1-u,1-v], ⟨?_,?_⟩, swap_ext i ?_⟩
    · intro j
      fin_cases j <;> simp <;> linarith [hu.2,hv.2]
    · simp [Fin.sum_univ_three]
    · intro j
      simp only [bary, Fin.sum_univ_three, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul,
        point, chart_apply]
      fin_cases j <;> simp [ξ, υ, coord] <;> ring

theorem projected_cover (hN : 0 < N) (d : E) (hd : d ≠ 0) :
    ∃ (f : Face N) (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (point f) p = t • d := by
  obtain ⟨i,b,x,y,t,hx,hy,ht,he⟩ := chart_covers d hd
  obtain ⟨l,u,hu,ex⟩ := coord_covers hN hx
  obtain ⟨k,v,hv,ey⟩ := coord_covers hN hy
  obtain ⟨upper,p,hp,hb⟩ := two_triangles i b l k hu hv
  exact ⟨(i,b,l,k,upper),p,t,hp,ht,by rw [hb,ex,ey,he]⟩

/-- For a projected barycenter, divide weights by the representative scales
and renormalize. The resulting point is on the same ray. -/
theorem unproject {V : Type*} [AddCommGroup V] [Module ℝ V]
    {I : Type*} [Fintype I] {s p : I → ℝ} (z : I → V)
    (hp : Simplex p) (hs : ∀ i, 0 < s i) :
    ∃ (q : I → ℝ) (a : ℝ), Simplex q ∧ 0 < a ∧
      bary (fun i => s i • z i) q = a • bary z p := by
  let w := fun i => p i / s i
  let A := ∑ i, w i
  have hw : ∀ i, 0 ≤ w i := fun i => div_nonneg (hp.1 i) (hs i).le
  have hA : 0 < A := by
    obtain ⟨i,hi,ne⟩ := Finset.exists_ne_zero_of_sum_ne_zero
      (show ∑ i, p i ≠ 0 by rw [hp.2]; exact one_ne_zero)
    exact Finset.sum_pos' (fun j _ => hw j)
      ⟨i,hi,div_pos (lt_of_le_of_ne (hp.1 i) ne.symm) (hs i)⟩
  refine ⟨fun i => A⁻¹ * w i, A⁻¹, simplex_normalize hA hw rfl, inv_pos.mpr hA, ?_⟩
  rw [bary_scale, bary_reweight]
  simp only [w, div_mul_cancel₀ _ (hs _).ne']

/-- A physical stencil uses unit-cell spacing h times the integer scale. -/
def offset (h : ℝ) (s : Face N → Fin 3 → ℝ) (f : Face N) (j : Fin 3) : E :=
  h • s f j • point f j

theorem cover (hN : 0 < N) {h : ℝ} (hh : 0 < h) {s : Face N → Fin 3 → ℝ}
    (hs : ∀ f i, 1 ≤ s f i) (d : E) (hd : d ≠ 0) :
    ∃ (f : Face N) (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (offset h s f) p = t • d := by
  obtain ⟨f,p,t,hp,ht,he⟩ := projected_cover hN d hd
  have hs' : ∀ i, 0 < h * s f i := fun i => mul_pos hh (lt_of_lt_of_le zero_lt_one (hs f i))
  obtain ⟨q,a,hq,ha,eb⟩ := unproject (point f) hp hs'
  refine ⟨f,q,a*t,hq,mul_pos ha ht,?_⟩
  rw [he, smul_smul] at eb
  simpa only [offset, mul_smul] using eb

theorem face_chart (hN : 0 < N) {h : ℝ} (hh : 0 < h) {s : Face N → Fin 3 → ℝ}
    (hs : ∀ f i, 1 ≤ s f i) (f : Face N) :
    ∃ n : E, ‖n‖ = 1 ∧
      (∀ i, ‖offset h s f i‖ ≤ Real.sqrt 3 * ⟪n,offset h s f i⟫_ℝ) ∧
      (∀ i, h ≤ ⟪n,offset h s f i⟫_ℝ) ∧
      (∀ p, Simplex p → h ≤ ‖bary (offset h s f) p‖) := by
  exact ⟨_,normal_unit f.1 f.2.1,physical_chart (normal_unit f.1 f.2.1) (point_normal f)
    (point_norm hN f) (hs f) hh⟩

theorem face_margin {F : E → ℝ} {m M : ℝ} (G : GaugeBounds F m M)
    (hN : 0 < N) (hs : 4 * M ≤ m * N) (f : Face N) :
    ChartMargin F (point f) (m / 2) := by
  have hsq : Real.sqrt 3 ≤ 2 := Real.sqrt_le_iff.mpr (by norm_num)
  have hn : (0:ℝ) < N := by exact_mod_cast hN
  have hdiam : M * (Real.sqrt 3 * (N:ℝ)⁻¹) ≤ m/2 := by
    rw [← mul_assoc, ← div_eq_mul_inv]
    apply (div_le_iff₀ hn).mpr
    linarith only [hs, mul_le_mul_of_nonneg_left hsq G.upper_pos.le]
  have hcert := diameter_margin G
    (fun _ hp => chart_no_cancel (normal_unit f.1 f.2.1) (point_normal f) hp)
    (point_dist hN f)
  intro q hq i
  linarith only [hcert q hq i, hdiam]

end
end Finsler.Geometry.Cube
