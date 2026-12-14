import RegularImprove.SharpSwitch

/-!
# Root-reachable dyadic fallback

The earlier frontier was a counting superset of the true quadtree. Here
only children of visited, failed cells are considered. The resulting
smaller set has the same coverage and per-record estimates. No reads
at unreachable cells are part of this alternative construction.
-/
noncomputable section
namespace Finsler.Regular.Hybrid.Pruned
open Finsler.Geometry Finsler.Geometry.Cube Finsler.Geometry.Cube.Adaptive
open Finsler.StencilCount
open scoped Classical InnerProductSpace
variable {N J j : ℕ} {F : E → ℝ} {m M : ℝ} {i : Fin 3} {b : Bool}

def level (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) : ℕ → Finset Cell
  | 0 => base
  | n+1 => (level F m M i b n).biUnion fun a =>
      if Pass F m M i b a.2 then ∅ else family a.1 a.2

def visited (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (J : ℕ) :=
  (Finset.range (J+1)).biUnion (level F m M i b)

def kept (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (J : ℕ) :=
  (visited F m M i b J).filter (fun a => Pass F m M i b a.2)

theorem enter {a : Cell} (hj : j ≤ J) (ha : a ∈ level F m M i b j) :
    a ∈ visited F m M i b J :=
  Finset.mem_biUnion.mpr ⟨j,Finset.mem_range.mpr (by omega),ha⟩

theorem depth_of {a : Cell} (ha : a ∈ level F m M i b j) : a.1 = j := by
  induction j generalizing a with
  | zero =>
    rw [level] at ha
    obtain ⟨c,_,rfl⟩ := Finset.mem_image.mp ha
    rfl
  | succ j ih =>
    rw [level] at ha
    obtain ⟨c,hc,he⟩ := Finset.mem_biUnion.mp ha
    split at he
    · simp at he
    · obtain ⟨r,_,rfl⟩ := Finset.mem_image.mp he
      exact congrArg Nat.succ (ih hc)

theorem subset_frontier : visited F m M i b J ⊆ frontier F m M i b J := by
  intro a ha
  obtain ⟨j,hj,he⟩ := Finset.mem_biUnion.mp ha
  cases j with
  | zero =>
    rw [level] at he
    exact Finset.mem_union_left _ he
  | succ j =>
    rw [level] at he
    obtain ⟨c,hc,he⟩ := Finset.mem_biUnion.mp he
    have hd := depth_of hc
    have hlt : c.1 < J := by have := Finset.mem_range.mp hj; omega
    split at he
    · simp at he
    · rename_i hf
      obtain ⟨r,_,rfl⟩ := Finset.mem_image.mp he
      exact child_mem hlt hf r

theorem kept_cover (F : E → ℝ) (hJ : 3*M/2 ≤ m*2^J)
    (i : Fin 3) (b : Bool) {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    ∃ a ∈ kept F m M i b J, Contains a.2 x y := by
  by_contra! h
  have step (n : ℕ) (hn : n ≤ J) :
      ∃ c : UnitCell (2^n), (⟨n,c⟩ : Cell) ∈ level F m M i b n ∧ Contains c x y := by
    induction n with
    | zero =>
      obtain ⟨l,u,hu,ex⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hx
      obtain ⟨k,v,hv,ey⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hy
      exact ⟨(l,k),by rw [level]; exact Finset.mem_image.mpr ⟨_,Finset.mem_univ _,rfl⟩,
        u,v,hu,hv,ex,ey⟩
    | succ n ih =>
      obtain ⟨c,hm,hc⟩ := ih (by omega)
      have hf : ¬Pass F m M i b c := fun hp => h ⟨n,c⟩
        (Finset.mem_filter.mpr ⟨enter (by omega : n ≤ J) hm,hp⟩) hc
      obtain ⟨r,hr⟩ := contained_child c hc
      refine ⟨subcell c r,?_,hr⟩
      rw [level]
      refine Finset.mem_biUnion.mpr ⟨⟨n,c⟩,hm,?_⟩
      rw [if_neg hf]
      exact Finset.mem_image.mpr ⟨r,Finset.mem_univ _,rfl⟩
  obtain ⟨c,hm,hc⟩ := step J le_rfl
  have hh : 3*M/2 ≤ m*((2^J:ℕ):ℝ) := by push_cast; exact hJ
  exact h ⟨J,c⟩ (Finset.mem_filter.mpr ⟨enter le_rfl hm,Or.inr (Or.inr hh)⟩) hc

def records (F : E → ℝ) (m M : ℝ) (J : ℕ) : Finset Record :=
  (Finset.univ : Finset (Fin 3 × Bool)).biUnion fun s =>
    (kept F m M s.1 s.2 J).biUnion fun a =>
      (Finset.univ : Finset Bool).image (recFace s.1 s.2 a)

theorem mem_records {f : Record} :
    f ∈ records F m M J ↔
      ∃ i b a u, a ∈ kept F m M i b J ∧ recFace i b a u = f := by
  constructor
  · intro h
    obtain ⟨s,_,h'⟩ := Finset.mem_biUnion.mp h
    obtain ⟨a,ha,h''⟩ := Finset.mem_biUnion.mp h'
    obtain ⟨u,_,e⟩ := Finset.mem_image.mp h''
    exact ⟨s.1,s.2,a,u,ha,e⟩
  · rintro ⟨i,b,a,u,ha,rfl⟩
    exact Finset.mem_biUnion.mpr ⟨(i,b),Finset.mem_univ _,Finset.mem_biUnion.mpr
      ⟨a,ha,Finset.mem_image.mpr ⟨u,Finset.mem_univ _,rfl⟩⟩⟩

theorem full_cover (F : E → ℝ) (hJ : 3*M/2 ≤ m*2^J)
    {h : ℝ} (hh : 0 < h) (d : E) (hd : d ≠ 0) :
    ∃ f ∈ records F m M J, ∃ (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (fun j => h • vertex f j) p = t • d := by
  obtain ⟨i,b,x,y,t,hx,hy,ht,he⟩ := chart_covers d hd
  obtain ⟨a,ha,u,v,hu,hv,ex,ey⟩ := kept_cover F hJ i b hx hy
  obtain ⟨upper,p,hp,hb⟩ := two_triangles i b a.2.1 a.2.2 hu hv
  let f := recFace i b a upper
  have hproj : bary (point f.2) p = t • d := hb.trans (by rw [ex,ey,he])
  have hs : ∀ j, 0 < h * repScale f j := fun j =>
    mul_pos hh (lt_of_lt_of_le zero_lt_one (repScale_ge f j))
  obtain ⟨q,R,hq,hR,eq⟩ := unproject (point f.2) hp hs
  rw [hproj,smul_smul] at eq
  exact ⟨f,mem_records.mpr ⟨i,b,a,upper,ha,rfl⟩,q,R*t,hq,mul_pos hR ht,
    by simpa only [vertex,mul_smul] using eq⟩

theorem full_axes (F : E → ℝ) (hJ : 3*M/2 ≤ m*2^J) (i : Fin 3) (b : Bool) :
    ∃ f ∈ records F m M J, ∃ j, vertex f j = normal i b := by
  obtain ⟨a,ha,u,v,hu,hv,ex,ey⟩ := kept_cover F hJ i b
    (by norm_num : |(0:ℝ)| ≤ 1) (by norm_num : |(0:ℝ)| ≤ 1)
  have hbin : ∃ upper j, ξ upper j = u ∧ υ upper j = v := by
    rcases zero_coord (by positivity) hu ex with rfl|rfl <;>
      rcases zero_coord (by positivity) hv ey with rfl|rfl
    · exact ⟨false,0,rfl,rfl⟩
    · exact ⟨false,2,rfl,rfl⟩
    · exact ⟨false,1,rfl,rfl⟩
    · exact ⟨true,0,rfl,rfl⟩
  obtain ⟨upper,j,hx,hy⟩ := hbin
  refine ⟨recFace i b a upper, mem_records.mpr ⟨i,b,a,upper,ha,rfl⟩, j,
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

def output (F : E → ℝ) (m M : ℝ) (J : ℕ) := (records F m M J).image embed

theorem output_subset : output F m M J ⊆ dyadicFaces F m M J := by
  apply Finset.image_mono
  intro f hf
  obtain ⟨i,b,a,u,ha,rfl⟩ := mem_records.mp hf
  obtain ⟨hmem,hp⟩ := Finset.mem_filter.mp ha
  exact mem_candidates.mpr ⟨i,b,a,u,Finset.mem_filter.mpr ⟨subset_frontier hmem,hp⟩,rfl⟩

theorem improved (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (hu : (2:ℝ)^J ≤ 3*(M/m)) (ok : moderate (M/m)) :
    Improved F m M (output F m M J) := by
  have h := dyadic_certificate G hJ hu ok
  have hc : ((output F m M J).card : ℝ) ≤ ((dyadicFaces F m M J).card : ℝ) :=
    Nat.cast_le.mpr (Finset.card_le_card output_subset)
  refine ⟨⟨hc.trans h.count,fun f hf => h.lattice f (output_subset hf),
    fun f hf => h.primitive f (output_subset hf),fun f hf => h.radius f (output_subset hf),
    fun f hf => h.cost f (output_subset hf),?_,fun f hf => h.normal f (output_subset hf),?_,
    fun f hf => h.margin f (output_subset hf),fun f hf => h.gap f (output_subset hf)⟩,
    ?_,?_,fun _ f hf => dyadic_radius F hu _ (output_subset hf),
    fun _ f hf => dyadic_cost G J _ (output_subset hf)⟩
  · intro i b
    obtain ⟨a,ha,k,hk⟩ := full_axes F hJ i b
    exact ⟨embed a,Finset.mem_image_of_mem _ ha,k,hk⟩
  · intro h hh d hd
    obtain ⟨a,ha,p,t,hp,ht,he⟩ := full_cover F hJ hh d hd
    exact ⟨embed a,Finset.mem_image_of_mem _ ha,p,t,hp,ht,he⟩
  · rw [budget,min_eq_left ok]
    exact hc.trans (dyadic_count G hJ hu)
  · intro _ f hf
    obtain ⟨a,_,he⟩ := Finset.mem_image.mp hf
    exact ⟨a,he⟩

end Finsler.Regular.Hybrid.Pruned
end
