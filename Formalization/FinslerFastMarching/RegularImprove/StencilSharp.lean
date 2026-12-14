import RegularImprove.StencilChart

/-! # Sharp-order primitive integer stencils without a normalization oracle

Every (possibly asymmetric or nonsmooth) 3D gauge with the stated lower
and upper bounds admits a finite causal Hopf–Lax stencil of O(√(M/m))
three-node records. The records cover all nonzero directions; overlaps
and repeated vertices are allowed, so this is not a conforming fan.
The theorem bounds the number of retained actions, their radius, and
their physical gauge cost. It makes no runtime claim about constructing
the cover: the proof uses exact compact maximizers, choices, clipping,
and an anchored cover of the padded hull. The numerical
prefactor is an existence bound, not a practical mesh recommendation.
-/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical InnerProductSpace
noncomputable section

variable {F : E → ℝ} {m M : ℝ}

/-- Add the six unit steps explicitly. Coverage of an axis by a convex
combination alone need not make that axis a vertex of a retained face. -/
theorem axis_record (G : GaugeBounds F m M) (i : Fin 3) (b : Bool) :
    ∃ f : Record, Good F m M f ∧ ∀ j, vertex f j = normal i b := by
  obtain ⟨a,j,hj⟩ := axis (N:=1) (by decide) i b
  let f : Record := fun _ => ⟨1,Nat.zero_lt_one,a,j⟩
  have hv (k : Fin 3) : vertex f k = normal i b := by
    ext l
    rw [← repRay_spec]
    change (ray Nat.zero_lt_one a j l:ℝ) = normal i b l
    simp [hj,normal,sign]
  have hs (k : Fin 3) : repScale f k = 1 := by
    apply le_antisymm _ (repScale_ge f k)
    have h := (scale_bounds Nat.zero_lt_one a j).2
    rw [Nat.cast_one] at h
    exact h
  have hp : proj f = fun _ => normal i b := by
    funext k
    simpa only [vertex,hs,one_smul] using hv k
  have hM := G.upper_pos
  have hm := G.positive
  refine ⟨f,⟨⟨normal i b,normal_unit i b,?_⟩,?_,?_,?_⟩,hv⟩
  · intro k
    rw [hp,real_inner_self_eq_norm_sq,normal_unit,one_pow]
  · intro k
    rw [hv,normal_unit]
    have h3 : 1 ≤ Real.sqrt 3 := by
      rw [← Real.sqrt_one]
      exact Real.sqrt_le_sqrt (by norm_num)
    exact one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le (by norm_num) h3)
      ((one_le_div hm).mpr G.ordered)
  · intro k
    rw [hv]
    have h := G.hi (normal i b)
    rw [normal_unit] at h
    linarith only [h,hM]
  · intro q hq k
    rw [hp,bary_const hq,show (2:ℝ) • normal i b - normal i b = normal i b by module]
    have h := G.lo (normal i b)
    rw [normal_unit] at h
    linarith only [h,hm]

theorem Good.physical {f : Record} (hf : Good F m M f) {h : ℝ} (hh : 0 < h) :
    ∃ n : E, ‖n‖ = 1 ∧
      (∀ j, ‖h • vertex f j‖ ≤ Real.sqrt 3 * ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ j, h ≤ ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ p, Simplex p → h ≤ ‖bary (fun j => h • vertex f j) p‖) := by
  obtain ⟨n,hn,hz⟩ := hf.plane
  have hu : ∀ j, ‖proj f j‖ ≤ Real.sqrt 3 :=
    fun j => point_norm (f j).pos (f j).face (f j).j
  exact ⟨n,hn,physical_chart hn hz hu (repScale_ge f) hh⟩

theorem physical_cover {T : Finset Record}
    (cover : ∀ i b x, ChartSet i b x → ∃ f ∈ T, Hit (proj f) x)
    {h : ℝ} (hh : 0 < h) (d : E) (hd : d ≠ 0) :
    ∃ f ∈ T, ∃ (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (fun j => h • vertex f j) p = t • d := by
  obtain ⟨i,b,x,y,t,hx,hy,ht,he⟩ := chart_covers d hd
  obtain ⟨f,hf,p,hp,hb⟩ := cover i b (t • d) ⟨x,y,hx,hy,he⟩
  have hs : ∀ j, 0 < h * repScale f j := fun j =>
    mul_pos hh (lt_of_lt_of_le zero_lt_one (repScale_ge f j))
  obtain ⟨q,R,hq,hR,eq⟩ := unproject (proj f) hp hs
  rw [hb,smul_smul] at eq
  exact ⟨f,hf,q,R*t,hq,mul_pos hR ht,by simpa only [vertex,mul_smul] using eq⟩

/-- Six chart covers and the six explicit unit-axis records. -/
def shellFactor : ℝ := 6 * (21 * 24192 * 34 * 18) + 6

theorem shellFactor_pos : 0 < shellFactor := by norm_num [shellFactor]

theorem shellFactor_eq : shellFactor = 1865493510 := by norm_num [shellFactor]

theorem shellFactor_le : shellFactor ≤ 1865493510 := shellFactor_eq.le

/-- An unconditional three-dimensional primitive integer directional
cover with explicit positive subface gap, radius and per-ray cost. -/
theorem compact_stencil (G : GaugeBounds F m M) :
    ∃ T, Certified F m M T ∧ (T.card:ℝ) ≤ shellFactor * Real.sqrt (M/m) := by
  choose S hc hs hx using fun a : Fin 3 × Bool => snapped_chart G a.1 a.2
  choose f hf hv using fun a : Fin 3 × Bool => axis_record G a.1 a.2
  let U := Finset.univ.biUnion S
  let A := Finset.univ.image f
  let T := U ∪ A
  have hgood : ∀ g ∈ T, Good F m M g := by
    intro g hg
    rcases Finset.mem_union.mp hg with hu|ha
    · obtain ⟨a,_,h⟩ := Finset.mem_biUnion.mp hu
      exact hs a g h
    · obtain ⟨a,_,rfl⟩ := Finset.mem_image.mp ha
      exact hf a
  have hcover : ∀ i b x, ChartSet i b x → ∃ g ∈ T, Hit (proj g) x := by
    intro i b x h
    obtain ⟨g,hg,hit⟩ := hx (i,b) x h
    exact ⟨g,Finset.mem_union_left _ (Finset.mem_biUnion.mpr ⟨(i,b),Finset.mem_univ _,hg⟩),hit⟩
  have hbound : (T.card:ℝ) ≤ shellFactor * Real.sqrt (M/m) := by
    have hcard : (T.card:ℝ) ≤ (U.card:ℝ) + (A.card:ℝ) := by
      exact_mod_cast Finset.card_union_le U A
    have hu := bound_union S hc
    have ha : A.card ≤ 6 := Finset.card_image_le.trans (by simp)
    have ha' : (A.card:ℝ) ≤ 6 := by exact_mod_cast ha
    have hk : 1 ≤ Real.sqrt (M/m) := by
      rw [← Real.sqrt_one]
      exact Real.sqrt_le_sqrt ((one_le_div G.positive).mpr G.ordered)
    rw [show Fintype.card (Fin 3 × Bool) = 6 by simp, Nat.cast_ofNat] at hu
    unfold U at hcard
    unfold shellFactor
    linarith only [hcard,hu,ha',hk]
  refine ⟨T,⟨hbound.trans (mul_le_mul_of_nonneg_right shellFactor_le (Real.sqrt_nonneg _)),
    fun g _ => repRay_spec g,fun g _ => repRay_primitive g,
    fun g h => (hgood g h).radius,fun g h => (hgood g h).cost,?_,
    fun g h _ hh => (hgood g h).physical hh,fun _ hh => physical_cover hcover hh,
    fun g h => (hgood g h).margin,?_⟩,hbound⟩
  · intro i b
    exact ⟨f (i,b),Finset.mem_union_right _ (Finset.mem_image.mpr
      ⟨(i,b),Finset.mem_univ _,rfl⟩),0,hv (i,b) 0⟩
  · intro g hg h hh d p hp hmin j hj
    exact bucketGap G.sub G.hom hh (repScale_ge g) (div_nonneg G.positive.le (by norm_num))
      (hgood g hg).margin hp hmin j hj

theorem exists_certified_stencil (G : GaugeBounds F m M) :
    ∃ T, Certified F m M T := by
  obtain ⟨T,h,_⟩ := compact_stencil G
  exact ⟨T,h⟩

end
end Finsler.StencilCount.Snap
