import Geometry.AdaptivePool

/-! # Adaptive 3D stencil theorem

The finite set consists of two triangular faces per retained cell. Adjacent
geometric cells need not match along a seam. The scheme only needs coverage.
The cardinality bound is on *retained* triangles, not on a scan of every
dyadic cell and not on the paper's sharper O(√κ) polygon construction.
-/
namespace Finsler.Geometry.Cube.Adaptive
noncomputable section
open scoped Classical InnerProductSpace
variable {N J : ℕ} {F : E → ℝ} {m M : ℝ}

abbrev Record := Σ j : ℕ, Face (2^j)
def recFace (i : Fin 3) (b : Bool) (a : Cell) (upper : Bool) : Record :=
  ⟨a.1,i,b,a.2.1,a.2.2,upper⟩
def triangles (F : E → ℝ) (J : ℕ) : Finset Record :=
  (Finset.univ : Finset (Fin 3 × Bool)).biUnion fun s =>
    (keep F s.1 s.2 J).biUnion fun a =>
      (Finset.univ : Finset Bool).image (recFace s.1 s.2 a)

theorem mem_triangles {f : Record} :
    f ∈ triangles F J ↔
      ∃ i b a u, a ∈ keep F i b J ∧ recFace i b a u = f := by
  constructor
  · intro h
    obtain ⟨s,_,h'⟩ := Finset.mem_biUnion.mp h
    obtain ⟨a,ha,h''⟩ := Finset.mem_biUnion.mp h'
    obtain ⟨u,_,e⟩ := Finset.mem_image.mp h''
    exact ⟨s.1,s.2,a,u,ha,e⟩
  · rintro ⟨i,b,a,u,ha,rfl⟩
    exact Finset.mem_biUnion.mpr ⟨(i,b),Finset.mem_univ _,Finset.mem_biUnion.mpr
      ⟨a,ha,Finset.mem_image.mpr ⟨u,Finset.mem_univ _,rfl⟩⟩⟩

theorem triangle_count (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J) :
    (triangles F J).card ≤ 13872 * 2^J := by
  have hside (s : Fin 3 × Bool) :
      ((keep F s.1 s.2 J).biUnion fun a =>
        (Finset.univ : Finset Bool).image (recFace s.1 s.2 a)).card ≤ 2312 * 2^J := by
    apply le_trans Finset.card_biUnion_le
    have h2 (a : Cell) :
        ((Finset.univ : Finset Bool).image (recFace s.1 s.2 a)).card ≤ 2 :=
      le_trans Finset.card_image_le (by simp)
    apply le_trans (Finset.sum_le_sum (fun a _ => h2 a))
    rw [Finset.sum_const,smul_eq_mul]
    have hs := keep_count G hJ s.1 s.2
    omega
  apply le_trans Finset.card_biUnion_le
  apply le_trans (Finset.sum_le_sum (fun s _ => hside s))
  simp [Fintype.card_prod]
  omega

theorem level_bound {f : Record} (hf : f ∈ triangles F J) : f.1 ≤ J := by
  obtain ⟨i,b,a,u,ha,rfl⟩ := mem_triangles.mp hf
  exact level_le (Finset.mem_filter.mp ha).1

theorem margin (G : GaugeBounds F m M) {f : Record} (hf : f ∈ triangles F J) :
    ChartMargin F (point f.2) (m/4) := by
  obtain ⟨i,b,a,u,ha,rfl⟩ := mem_triangles.mp hf
  exact good_margin G (by positivity) (Finset.mem_filter.mp ha).2 u

def repScale (f : Record) : Fin 3 → ℝ := scale (by positivity : 0 < 2^f.1) f.2
def repRay (f : Record) : Fin 3 → Fin 3 → ℤ := ray (by positivity : 0 < 2^f.1) f.2
def vertex (f : Record) (j : Fin 3) : E := repScale f j • point f.2 j

theorem repScale_ge (f : Record) (j : Fin 3) : 1 ≤ repScale f j :=
  (scale_bounds (by positivity : 0 < 2^f.1) f.2 j).1

theorem repRay_spec (f : Record) (j k : Fin 3) :
    (repRay f j k : ℝ) = vertex f j k :=
  ray_eq (by positivity : 0 < 2^f.1) f.2 j k

theorem repRay_primitive (f : Record) (j : Fin 3) (d : ℕ)
    (hd : ∀ k, (d : ℤ) ∣ repRay f j k) : d = 1 :=
  primitive (by positivity : 0 < 2^f.1) f.2 j d hd

theorem radius_bound {f : Record} (hf : f ∈ triangles F J) (j : Fin 3) :
    ‖vertex f j‖ ≤ Real.sqrt 3 * 2^J := by
  apply le_trans (radius (by positivity : 0 < 2^f.1) f.2 j)
  push_cast
  exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num) (level_bound hf))
    (Real.sqrt_nonneg _)

theorem chart_bound (f : Record) {h : ℝ} (hh : 0 < h) :
    ∃ n : E, ‖n‖ = 1 ∧
      (∀ j, ‖h • vertex f j‖ ≤ Real.sqrt 3 * ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ j, h ≤ ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ p, Simplex p → h ≤ ‖bary (fun j => h • vertex f j) p‖) :=
  ⟨_,normal_unit f.2.1 f.2.2.1,physical_chart (normal_unit _ _) (point_normal f.2)
    (point_norm (by positivity) f.2) (repScale_ge f) hh⟩

theorem cover (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    {h : ℝ} (hh : 0 < h) (d : E) (hd : d ≠ 0) :
    ∃ f ∈ triangles F J, ∃ (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (fun j => h • vertex f j) p = t • d := by
  obtain ⟨i,b,x,y,t,hx,hy,ht,he⟩ := chart_covers d hd
  obtain ⟨a,ha,u,v,hu,hv,ex,ey⟩ := keep_cover G hJ i b hx hy
  obtain ⟨upper,p,hp,hb⟩ := two_triangles i b a.2.1 a.2.2 hu hv
  let f := recFace i b a upper
  have hproj : bary (point f.2) p = t • d := hb.trans (by rw [ex,ey,he])
  have hs : ∀ j, 0 < h * repScale f j := fun j =>
    mul_pos hh (lt_of_lt_of_le zero_lt_one (repScale_ge f j))
  obtain ⟨q,R,hq,hR,eq⟩ := unproject (point f.2) hp hs
  rw [hproj,smul_smul] at eq
  exact ⟨f,mem_triangles.mpr ⟨i,b,a,upper,ha,rfl⟩,q,R*t,hq,mul_pos hR ht,
    by simpa only [vertex,mul_smul] using eq⟩

/-- Every possible accepted subface is covered by the same positive gap. -/
theorem active_gap (G : GaugeBounds F m M) {f : Record} (hf : f ∈ triangles F J)
    {h : ℝ} (hh : 0 < h) {d p : Fin 3 → ℝ} (hp : Simplex p)
    (hmin : ∀ q, Simplex q → (∀ j, p j = 0 → q j = 0) →
      action F h (point f.2) (repScale f) d p ≤ action F h (point f.2) (repScale f) d q)
    (j : Fin 3) (hj : 0 < p j) :
    d j + h * (m/4) ≤ action F h (point f.2) (repScale f) d p :=
  bucketGap G.sub G.hom hh (repScale_ge f) (div_nonneg G.positive.le (by norm_num))
    (margin G hf) hp hmin j hj

lemma zero_coord (hN : 0 < N) {l : Fin (2*N)} {u : ℝ}
    (hu : 0 ≤ u ∧ u ≤ 1) (he : coord l u = 0) : u = 0 ∨ u = 1 := by
  have hn : 0 < (N:ℝ) := by exact_mod_cast hN
  have he' : (l.val:ℝ) + u = N := by
    unfold coord at he
    have hz := (div_eq_iff hn.ne').mp (sub_eq_zero.mp he)
    simpa using hz
  have h1 : l.val ≤ N := by exact_mod_cast (show (l.val:ℝ) ≤ N by linarith [hu.1])
  have h2 : N ≤ l.val + 1 := by exact_mod_cast (show (N:ℝ) ≤ l.val + (1:ℝ) by linarith [hu.2])
  have : l.val = N ∨ N = l.val + 1 := by omega
  rcases this with e|e
  · left
    linarith [show (l.val:ℝ) = N by exact_mod_cast e]
  · right
    linarith [show (N:ℝ) = l.val + (1:ℝ) by exact_mod_cast e]

lemma axis_vertex (f : Record) (j : Fin 3) (i : Fin 3) (b : Bool)
    (he : point f.2 j = normal i b) : vertex f j = normal i b := by
  have hu : LatticeScale (point f.2 j) 1 := by
    refine ⟨Nat.zero_lt_one, fun k => ⟨if k = i then (if b then 1 else -1) else 0,?_⟩⟩
    simp [he, normal, sign]
  have hh : repScale f j ≤ 1 := by
    unfold repScale scale
    exact_mod_cast scaleNat_min (by positivity : 0 < 2^f.1) f.2 j 1 hu
  rw [vertex, le_antisymm hh (repScale_ge f j), one_smul, he]

theorem axes (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J) (i : Fin 3) (b : Bool) :
    ∃ f ∈ triangles F J, ∃ j, vertex f j = normal i b := by
  obtain ⟨a,ha,u,v,hu,hv,ex,ey⟩ := keep_cover G hJ i b
    (by norm_num : |(0:ℝ)| ≤ 1) (by norm_num : |(0:ℝ)| ≤ 1)
  have hbin : ∃ upper j, ξ upper j = u ∧ υ upper j = v := by
    rcases zero_coord (by positivity) hu ex with rfl|rfl <;>
      rcases zero_coord (by positivity) hv ey with rfl|rfl
    · exact ⟨false,0,rfl,rfl⟩
    · exact ⟨false,2,rfl,rfl⟩
    · exact ⟨false,1,rfl,rfl⟩
    · exact ⟨true,0,rfl,rfl⟩
  obtain ⟨upper,j,hx,hy⟩ := hbin
  refine ⟨recFace i b a upper, mem_triangles.mpr ⟨i,b,a,upper,ha,rfl⟩, j,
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

/-- Choose the dyadic terminal resolution with explicit linear dependence on κ. -/
theorem choose_depth (G : GaugeBounds F m M) :
    ∃ J : ℕ, 24*M ≤ m*2^J ∧ (2:ℝ)^J ≤ 48*(M/m) := by
  have h : 1 ≤ 24*M/m := (one_le_div G.positive).mpr (by linarith [G.positive,G.ordered])
  obtain ⟨n,hn,hup⟩ := exists_nat_pow_near h (by norm_num : (1:ℝ) < 2)
  refine ⟨n+1,?_,?_⟩
  · rw [mul_comm m]
    exact ((div_lt_iff₀ G.positive).mp hup).le
  · rw [pow_succ]
    rw [mul_div_assoc] at hn
    linarith only [hn]

end
end Finsler.Geometry.Cube.Adaptive
