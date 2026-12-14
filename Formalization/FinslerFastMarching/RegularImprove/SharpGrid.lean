import RegularImprove.StencilRecord
import Regular.Data
/-! # The sharp stencil on an actual finite three-dimensional lattice

The family depends on the location, including the support of the absorbing
halo. This intermediate record abstracts over a choice of certified face
families. The final sharpMesh constructor in SharpMain discharges that field
from analytic hypotheses alone; no precomputed neighbor map is required. -/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError
open scoped Classical InnerProductSpace
open Finsler.StencilCount.Snap

structure SharpGrid where
  input : Data
  h : ℝ
  positive : 0 < h
  make : ∀ {F : Cube.E → ℝ} {m M : ℝ}, GaugeBounds F m M → {T : Finset Record // Certified F m M T}

namespace SharpGrid
variable (B : SharpGrid)

/-- Only the point map and finite-interior lemma of the Cartesian construction
are reused; the resolution field K is irrelevant to the sharp family. -/
def baseGrid : Cartesian B.input.body := ⟨1,by decide,B.h,B.positive⟩

theorem local_gauge {x : Index3} (hx : x ∈ B.baseGrid.interior) :
    GaugeBounds (B.input.F (B.baseGrid.point x)) B.input.m B.input.M := by
  have hb := B.input.body.incl hx
  exact ⟨B.input.mpos,B.input.order,B.input.subadditive _ hb,
    B.input.hom _ hb,B.input.lower _ hb,B.input.upper _ hb⟩

def faces (x : Index3) : Finset Record :=
  if hx : x ∈ B.baseGrid.interior then
    (B.make (B.local_gauge hx)).val else ∅

theorem cert {x : Index3} (hx : x ∈ B.baseGrid.interior) :
    Certified (B.input.F (B.baseGrid.point x)) B.input.m B.input.M (B.faces x) := by
  rw [faces,dif_pos hx]
  exact (B.make (B.local_gauge hx)).property

def nodes : Set Index3 :=
  B.baseGrid.interior ∪ ⋃ x ∈ B.baseGrid.interior,
    ⋃ f ∈ B.faces x, Set.range (fun j => x + repRay f j)

theorem finite_nodes : B.nodes.Finite :=
  B.baseGrid.finite_interior.union (B.baseGrid.finite_interior.biUnion
    (fun x _ => (B.faces x).finite_toSet.biUnion fun _ _ => Set.finite_range _))

structure Site where
  index : Index3
  mem : index ∈ B.nodes
deriving DecidableEq

instance : Fintype B.Site := by
  letI : Fintype B.nodes := B.finite_nodes.fintype
  exact Fintype.ofEquiv (↥B.nodes) {
    toFun := fun x => ⟨x.1,x.2⟩
    invFun := fun i => ⟨i.index,i.mem⟩
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

def pos (i : B.Site) := B.baseGrid.point i.index
def active (i : B.Site) := i.index ∈ B.baseGrid.interior

theorem all_interior (x : Index3) (hx : B.baseGrid.point x ∈ B.input.Ω) :
    ∃ i : B.Site, B.active i ∧ i.index = x :=
  ⟨⟨x,Or.inl hx⟩,hx,rfl⟩

def neighbor (i : B.Site) (f : Record) (j : Fin 3) : B.Site :=
  if hi : B.active i ∧ f ∈ B.faces i.index then
    ⟨i.index + repRay f j, Or.inr (Set.mem_iUnion₂.mpr ⟨i.index,hi.1,
      Set.mem_iUnion₂.mpr ⟨f,hi.2,⟨j,rfl⟩⟩⟩)⟩ else i

theorem displacement {i : B.Site} (hi : B.active i) {f : Record}
    (hf : f ∈ B.faces i.index) (j : Fin 3) :
    B.pos (B.neighbor i f j) - B.pos i = B.h • vertex f j := by
  have he : B.baseGrid.point (repRay f j) = B.h • vertex f j := by
    apply PiLp.ext
    intro k
    rw [Cartesian.point_apply,repRay_spec,PiLp.smul_apply,smul_eq_mul]
    rfl
  unfold pos
  rw [neighbor,dif_pos ⟨hi,hf⟩]
  change B.baseGrid.point (i.index + repRay f j) - B.baseGrid.point i.index = _
  rw [Cartesian.point_add,he,add_sub_cancel_left]

def radius : ℝ := B.h * (17 * Real.sqrt 3 * (B.input.M / B.input.m))
theorem radius_pos : 0 < B.radius := by
  have hh := B.positive
  have hm := B.input.mpos
  have hM := lt_of_lt_of_le hm B.input.order
  unfold radius
  positivity

def grid : Grid B.input.body B.Site (FaceAction Record) where
  pos := B.pos
  active := B.active
  inside_iff := fun _ => Iff.rfl
  admissible := fun i a => a.1 ∈ B.faces i.index ∧ Simplex a.2
  next := fun i a => B.neighbor i a.1
  p := fun _ a => a.2
  δ := B.radius
  radius_pos := B.radius_pos
  pnn := fun _ _ _ ha => ha.2.1
  normalized := fun _ _ _ ha => ha.2.2
  offset_le := by
    intro i hi a ha j
    rw [B.displacement hi ha.1,norm_smul,Real.norm_of_nonneg B.positive.le]
    exact mul_le_mul_of_nonneg_left ((B.cert hi).radius _ ha.1 j) B.positive.le
  chart := by
    intro i hi a ha
    obtain ⟨n,hn,hu,_,_⟩ := (B.cert hi).normal _ ha.1 _ B.positive
    refine ⟨n,hn,fun j => ?_⟩
    rw [B.displacement hi ha.1]
    exact hu j
  nonzero := by
    intro i hi a ha
    obtain ⟨_,_,_,_,hm⟩ := (B.cert hi).normal _ ha.1 _ B.positive
    simp only [B.displacement hi ha.1]
    exact norm_pos_iff.mp (lt_of_lt_of_le B.positive (hm a.2 ha.2))
  cover := by
    intro i hi d hd
    have hne : d ≠ 0 := norm_pos_iff.mp (by rw [hd]; exact zero_lt_one)
    obtain ⟨f,hf,p,t,hp,ht,he⟩ := (B.cert hi).cover _ B.positive d hne
    refine ⟨(f,p),⟨hf,hp⟩,t,ht,?_⟩
    simp only [B.displacement hi hf]
    exact he

def fan : Triangles B.grid B.input.gauge where
  faces := fun i => B.faces i.index
  step := B.h
  margin := B.input.m / 32
  step_pos := B.positive
  margin_pos := div_pos B.input.mpos (by norm_num)
  chartPoint := fun _ f => proj f
  scale := fun _ => repScale
  subadd := fun i hi => B.input.interior_subadditive _ hi
  all_weights := fun _ _ _ _ => Iff.rfl
  weights := fun _ _ _ _ _ => rfl
  vertices := fun _ _ _ _ _ => rfl
  offsets := fun _ hi _ hf j => B.displacement hi hf j
  scale_ge := fun _ _ f _ => repScale_ge f
  certificate := fun _ hi _ hf => (B.cert hi).margin _ hf

theorem count (W : Finset B.Site) :
    (B.fan.faceCount W : ℝ) ≤ W.card * (1865493510 * Real.sqrt (B.input.M/B.input.m)) := by
  unfold Triangles.faceCount
  rw [Nat.cast_sum]
  have hi (i : B.Site) : ((B.fan.faces i).card : ℝ) ≤ 1865493510 * Real.sqrt (B.input.M/B.input.m) := by
    change ((B.faces i.index).card : ℝ) ≤ _
    by_cases h : i.index ∈ B.baseGrid.interior
    · exact (B.cert h).count
    · rw [faces,dif_neg h,Finset.card_empty,Nat.cast_zero]
      have hm := B.input.mpos
      have hM := lt_of_lt_of_le hm B.input.order
      positivity
  apply le_trans (Finset.sum_le_sum (fun i _ => hi i))
  rw [Finset.sum_const,nsmul_eq_mul]

end SharpGrid
end Finsler.Regular
end
