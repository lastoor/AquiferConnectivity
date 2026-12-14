import RegularImprove.SharpPool

/-!
# Quantitative dyadic fallback

A face is a pair of a scale and a cube triangle. The emitted family may
overlap at a seam or contain redundant coverage. All retained records obey
the same margin, radius, and gauge-cost bounds.
-/
noncomputable section
namespace Finsler.Regular.Hybrid
open Finsler.Geometry Finsler.Geometry.Cube Finsler.Geometry.Cube.Adaptive
open scoped Classical InnerProductSpace
variable {N J j : ℕ} {F : E → ℝ} {m M : ℝ} {i : Fin 3} {b : Bool}

def candidates (F : E → ℝ) (m M : ℝ) (J : ℕ) : Finset Record :=
  (Finset.univ : Finset (Fin 3 × Bool)).biUnion fun s =>
    (leaves F m M s.1 s.2 J).biUnion fun a =>
      (Finset.univ : Finset Bool).image (recFace s.1 s.2 a)

theorem mem_candidates {f : Record} :
    f ∈ candidates F m M J ↔
      ∃ i b a u, a ∈ leaves F m M i b J ∧ recFace i b a u = f := by
  constructor
  · intro h
    obtain ⟨s,_,h'⟩ := Finset.mem_biUnion.mp h
    obtain ⟨a,ha,h''⟩ := Finset.mem_biUnion.mp h'
    obtain ⟨u,_,e⟩ := Finset.mem_image.mp h''
    exact ⟨s.1,s.2,a,u,ha,e⟩
  · rintro ⟨i,b,a,u,ha,rfl⟩
    exact Finset.mem_biUnion.mpr ⟨(i,b),Finset.mem_univ _,Finset.mem_biUnion.mpr
      ⟨a,ha,Finset.mem_image.mpr ⟨u,Finset.mem_univ _,rfl⟩⟩⟩

theorem candidate_count (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J) :
    (candidates F m M J).card ≤ 13872 * 2^J := by
  have hside (s : Fin 3 × Bool) :
      ((leaves F m M s.1 s.2 J).biUnion fun a =>
        (Finset.univ : Finset Bool).image (recFace s.1 s.2 a)).card ≤ 2312 * 2^J := by
    apply le_trans Finset.card_biUnion_le
    have h2 (a : Cell) :
        ((Finset.univ : Finset Bool).image (recFace s.1 s.2 a)).card ≤ 2 :=
      le_trans Finset.card_image_le (by simp)
    apply le_trans (Finset.sum_le_sum (fun a _ => h2 a))
    rw [Finset.sum_const,smul_eq_mul]
    have hs := leaves_count G hJ s.1 s.2
    omega
  apply le_trans Finset.card_biUnion_le
  apply le_trans (Finset.sum_le_sum (fun s _ => hside s))
  simp [Fintype.card_prod]
  omega

theorem max_level {f : Record} (hf : f ∈ candidates F m M J) : f.1 ≤ J := by
  obtain ⟨i,b,a,u,ha,rfl⟩ := mem_candidates.mp hf
  exact depth_le (Finset.mem_filter.mp ha).1


theorem candidate_size (F : E → ℝ) (m M : ℝ) (J : ℕ) :
    (candidates F m M J).card ≤ 64 * (2^J)^2 := by
  let faces := fun s : Fin 3 × Bool =>
    (leaves F m M s.1 s.2 J).biUnion fun a =>
      (Finset.univ : Finset Bool).image (recFace s.1 s.2 a)
  have hside (s : Fin 3 × Bool) : 3 * (faces s).card ≤ 32 * (2^J)^2 := by
    have h2 (a : Cell) :
        ((Finset.univ : Finset Bool).image (recFace s.1 s.2 a)).card ≤ 2 :=
      le_trans Finset.card_image_le (by simp)
    have hle : (faces s).card ≤ (leaves F m M s.1 s.2 J).card * 2 := by
      apply le_trans Finset.card_biUnion_le
      apply le_trans (Finset.sum_le_sum (fun a _ => h2 a))
      rw [Finset.sum_const,smul_eq_mul]
    have hs := frontier_size F m M s.1 s.2 J
    have hsub : (leaves F m M s.1 s.2 J).card ≤ (frontier F m M s.1 s.2 J).card :=
      Finset.card_filter_le _ _
    omega
  have h : 3 * (candidates F m M J).card ≤ 6 * (32 * (2^J)^2) := by
    have hc : (Finset.univ.biUnion faces).card ≤ ∑ s, (faces s).card :=
      Finset.card_biUnion_le
    apply le_trans (Nat.mul_le_mul_left 3 hc)
    rw [Finset.mul_sum]
    apply le_trans (Finset.sum_le_sum (fun s _ => hside s))
    simp [Fintype.card_prod]
  omega

theorem candidate_margin (G : GaugeBounds F m M) {f : Record} (hf : f ∈ candidates F m M J) :
    ChartMargin F (point f.2) (m/32) := by
  obtain ⟨i,b,a,u,ha,rfl⟩ := mem_candidates.mp hf
  exact pass_margin G (by positivity) (Finset.mem_filter.mp ha).2 u

theorem candidate_cost (G : GaugeBounds F m M) {f : Record}
    (hf : f ∈ candidates F m M J) (k : Fin 3) : F (vertex f k) ≤ 6 * M := by
  obtain ⟨i,b,a,u,ha,rfl⟩ := mem_candidates.mp hf
  rcases Finset.mem_union.mp (Finset.mem_filter.mp ha).1 with h|h
  · obtain ⟨c,_,rfl⟩ := Finset.mem_image.mp h
    let g := recFace i b ⟨0,c⟩ u
    have hs : ‖vertex g k‖ ≤ Real.sqrt 3 * ((2^0:ℕ) : ℝ) :=
      radius (by positivity : 0 < (2:ℕ)^0) g.2 k
    have h3 : Real.sqrt 3 ≤ 6 := Real.sqrt_le_iff.mpr (by norm_num)
    norm_num at hs
    change F (vertex g k) ≤ _
    rw [mul_comm (6:ℝ)]
    exact (G.hi _).trans (mul_le_mul_of_nonneg_left (hs.trans h3) G.upper_pos.le)
  · obtain ⟨j,_,hc⟩ := Finset.mem_biUnion.mp h
    obtain ⟨c,hreject,hr⟩ := Finset.mem_biUnion.mp hc
    obtain ⟨r,_,rfl⟩ := Finset.mem_image.mp hr
    exact child_cost G (Finset.mem_filter.mp hreject).2 r u k

theorem candidate_radius {f : Record} (hf : f ∈ candidates F m M J) (j : Fin 3) :
    ‖vertex f j‖ ≤ Real.sqrt 3 * 2^J := by
  apply le_trans (radius (by positivity : 0 < 2^f.1) f.2 j)
  push_cast
  exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num) (max_level hf))
    (Real.sqrt_nonneg _)

theorem candidate_cover (F : E → ℝ) (hJ : 3*M/2 ≤ m*2^J)
    {h : ℝ} (hh : 0 < h) (d : E) (hd : d ≠ 0) :
    ∃ f ∈ candidates F m M J, ∃ (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (fun j => h • vertex f j) p = t • d := by
  obtain ⟨i,b,x,y,t,hx,hy,ht,he⟩ := chart_covers d hd
  obtain ⟨a,ha,u,v,hu,hv,ex,ey⟩ := leaf_cover F hJ i b hx hy
  obtain ⟨upper,p,hp,hb⟩ := two_triangles i b a.2.1 a.2.2 hu hv
  let f := recFace i b a upper
  have hproj : bary (point f.2) p = t • d := hb.trans (by rw [ex,ey,he])
  have hs : ∀ j, 0 < h * repScale f j := fun j =>
    mul_pos hh (lt_of_lt_of_le zero_lt_one (repScale_ge f j))
  obtain ⟨q,R,hq,hR,eq⟩ := unproject (point f.2) hp hs
  rw [hproj,smul_smul] at eq
  exact ⟨f,mem_candidates.mpr ⟨i,b,a,upper,ha,rfl⟩,q,R*t,hq,mul_pos hR ht,
    by simpa only [vertex,mul_smul] using eq⟩

theorem candidate_axes (F : E → ℝ) (hJ : 3*M/2 ≤ m*2^J) (i : Fin 3) (b : Bool) :
    ∃ f ∈ candidates F m M J, ∃ j, vertex f j = normal i b := by
  obtain ⟨a,ha,u,v,hu,hv,ex,ey⟩ := leaf_cover F hJ i b
    (by norm_num : |(0:ℝ)| ≤ 1) (by norm_num : |(0:ℝ)| ≤ 1)
  have hbin : ∃ upper j, ξ upper j = u ∧ υ upper j = v := by
    rcases zero_coord (by positivity) hu ex with rfl|rfl <;>
      rcases zero_coord (by positivity) hv ey with rfl|rfl
    · exact ⟨false,0,rfl,rfl⟩
    · exact ⟨false,2,rfl,rfl⟩
    · exact ⟨false,1,rfl,rfl⟩
    · exact ⟨true,0,rfl,rfl⟩
  obtain ⟨upper,j,hx,hy⟩ := hbin
  refine ⟨recFace i b a upper, mem_candidates.mpr ⟨i,b,a,upper,ha,rfl⟩, j,
    axis_vertex _ _ _ _ ?_⟩
  change chart i b (coord a.2.1 (ξ upper j)) (coord a.2.2 (υ upper j)) = _
  rw [hx,hy,ex,ey]
  apply swap_ext i
  intro k
  rw [chart_apply, normal, EuclideanSpace.single_apply]
  have heq : Equiv.swap 0 i k = i ↔ k = 0 :=
    ⟨fun hk => (Equiv.swap 0 i).injective (hk.trans (Equiv.swap_apply_left _ _).symm),
     by rintro rfl; exact Equiv.swap_apply_left _ _⟩
  rw [if_congr heq rfl rfl]
  fin_cases k <;> simp

theorem depth (G : GaugeBounds F m M) :
    ∃ J : ℕ, 3*M/2 ≤ m*2^J ∧ (2:ℝ)^J ≤ 3*(M/m) := by
  have h : 1 ≤ (3*M/2)/m := (one_le_div G.positive).mpr (by linarith [G.positive,G.ordered])
  obtain ⟨n,hn,hup⟩ := exists_nat_pow_near h (by norm_num : (1:ℝ) < 2)
  refine ⟨n+1,?_,?_⟩
  · rw [mul_comm m]; exact ((div_lt_iff₀ G.positive).mp hup).le
  · rw [pow_succ]
    rw [show (3*M/2)/m = 3*(M/m)/2 by ring] at hn
    linarith only [hn]

end Finsler.Regular.Hybrid
end
