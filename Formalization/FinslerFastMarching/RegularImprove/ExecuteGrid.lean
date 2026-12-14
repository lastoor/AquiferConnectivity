import RegularImprove.ExecuteContinuous
import RegularError.Path

/-!
# From a rational signed-axis table to an actual 3D Finsler problem

The eight octants cover the sphere. Each face reads three axial neighbors.
No coordinate interpolation is assumed: the weights, complete directional
cover, common-normal bound and full real objective are derived here.
-/
namespace Finsler.Execute
open Finsler.RegularError Finsler.Geometry Finset
open scoped InnerProductSpace

abbrev Signs := Axis → Bool

def signs : List Signs :=
  [false,true].flatMap fun a => [false,true].flatMap fun b =>
    [false,true].map fun c => ![a,b,c]

theorem signs_size : signs.length = 8 := rfl

theorem signs_complete (s : Signs) : s ∈ signs := by
  have mem (b : Bool) : b ∈ [false,true] := by cases b <;> simp
  refine List.mem_flatMap.mpr ⟨s 0,mem _,List.mem_flatMap.mpr ⟨s 1,mem _,
    List.mem_map.mpr ⟨s 2,mem _,?_⟩⟩⟩
  funext j
  fin_cases j <;> rfl

structure Octants (I : Type*) where
  interior : List I
  neighbor : I → Axis → Bool → I
  b : I → ℚ
  c : I → Axis → Bool → ℚ

namespace Octants

variable {I : Type*} (O : Octants I)

def table : Table I Signs where
  interior := O.interior
  faces := fun _ => signs
  next := fun i f j => O.neighbor i j (f j)
  b := fun i _ => O.b i
  c := fun i f j => O.c i j (f j)

def solve [DecidableEq I] (g : I → ℚ) := O.table.solve g

noncomputable section
def sign (b : Bool) : ℝ := if b then 1 else -1

def direction (f : Signs) : E := (WithLp.equiv 2 (Fin 3 → ℝ)).symm (fun j => sign (f j))

def signed (f : Signs) (p : Axis → ℝ) : E := (WithLp.equiv 2 (Fin 3 → ℝ)).symm (fun j => p j * sign (f j))

def edge (h : ℝ) (j : Axis) (b : Bool) : E := EuclideanSpace.single j (h * sign b)

theorem sign_abs (b : Bool) : |sign b| = 1 := by cases b <;> simp [sign]

theorem sign_sq (b : Bool) : sign b * sign b = 1 := by cases b <;> simp [sign]

theorem norm_dir (f : Signs) : ‖direction f‖ = Real.sqrt 3 := by
  simp [EuclideanSpace.norm_eq, direction, Real.norm_eq_abs, sign_abs, Axis]

theorem edge_norm {h : ℝ} (hh : 0 < h) (j : Axis) (b : Bool) :
    ‖edge h j b‖ = h := by
  rw [edge, EuclideanSpace.norm_single,Real.norm_eq_abs,abs_mul,sign_abs,mul_one,
    abs_of_pos hh]

theorem projection (h : ℝ) (f : Signs) (j : Axis) :
    ⟪direction f,edge h j (f j)⟫_ℝ = h := by
  rw [edge,EuclideanSpace.inner_single_right]
  change h * sign (f j) * _ = h
  simp [direction,mul_assoc,sign_sq]

theorem bary_edge (h : ℝ) (f : Signs) (p : Axis → ℝ) :
    (∑ j, p j • edge h j (f j)) = h • signed f p := by
  apply PiLp.ext
  intro k
  change EuclideanSpace.proj k (∑ j, p j • edge h j (f j)) = _
  rw [map_sum,Finset.sum_eq_single k]
  · change (p k • edge h k (f k)) k = _
    simp only [PiLp.smul_apply, smul_eq_mul, edge, EuclideanSpace.single_apply,
      if_true, signed, WithLp.equiv_symm_pi_apply]
    ring
  · intro j _ hj
    change (p j • edge h j (f j)) k = 0
    simp [edge,Ne.symm hj]
  · simp

theorem strictly_moving {h : ℝ} (hh : 0 < h) (f : Signs) (p : Axis → ℝ)
    (hp : Simplex p) : (∑ j, p j • edge h j (f j)) ≠ 0 := by
  intro eq
  have hx := congrArg (fun v => ⟪direction f,v⟫_ℝ) eq
  simp only [inner_sum, real_inner_smul_right, projection, ← sum_mul, hp.2, one_mul,
    inner_zero_right] at hx
  exact hh.ne' hx

theorem chart {h : ℝ} (hh : 0 < h) (f : Signs) :
    ∃ n : E, ‖n‖ = 1 ∧ ∀ j, ‖edge h j (f j)‖ ≤
      Real.sqrt 3 * ⟪n,edge h j (f j)⟫_ℝ := by
  have hs : 0 < Real.sqrt 3 := by positivity
  refine ⟨(Real.sqrt 3)⁻¹ • direction f, ?_, ?_⟩
  · rw [norm_smul,Real.norm_of_nonneg (by positivity),norm_dir,inv_mul_cancel₀ hs.ne']
  · intro j
    rw [edge_norm hh, real_inner_smul_left, projection, ← mul_assoc, mul_inv_cancel₀ hs.ne',
      one_mul]

theorem cover {h : ℝ} (hh : 0 < h) (d : E) (hd : ‖d‖ = 1) :
    ∃ (f : Signs) (p : Axis → ℝ), Simplex p ∧ ∃ t : ℝ, 0 < t ∧ (∑ j, p j • edge h j (f j)) = t • d := by
  let L := ∑ j, |d j|
  have hL : 0 < L := by
    have hne : ∃ i, d i ≠ 0 := by
      by_contra! he
      have e : d = 0 := by ext i; exact he i
      simp [e] at hd
    obtain ⟨i,hi⟩ := hne
    exact sum_pos' (fun _ _ => abs_nonneg _) ⟨i,mem_univ _,abs_pos.mpr hi⟩
  let f : Signs := fun j => decide (0 ≤ d j)
  let p : Axis → ℝ := fun j => |d j| / L
  refine ⟨f,p,⟨fun j => div_nonneg (abs_nonneg _) hL.le,?_⟩,h/L,div_pos hh hL,?_⟩
  · unfold p
    rw [← sum_div]
    exact div_self hL.ne'
  · rw [bary_edge]
    apply PiLp.ext
    intro i
    change h * (p i * sign (f i)) = h/L * d i
    by_cases hp : 0 ≤ d i
    · simp [p,sign,f,hp,abs_of_nonneg hp]
      ring
    · simp [p,sign,f,hp,abs_of_neg (lt_of_not_ge hp)]
      ring

/-- For any active node, there is an actual asymmetric polyhedral cost
on *all* of ℝ³. The max coefficient b and signed coordinate coefficients
c are rational, inclusive of the spacing. -/
def gaugeCost (i : I) (v : E) :=
  (O.b i : ℝ) * top (fun j => |v j|) +
    ∑ j, ((O.c i j true : ℝ) * max (v j) 0 +
      (O.c i j false : ℝ) * max (-v j) 0)

theorem gauge_face (i : I) (f : Signs) (p : Axis → ℝ) (hp : Simplex p) :
    O.gaugeCost i (signed f p) =
    (O.b i : ℝ) * top p + ∑ j, p j * (O.c i j (f j) : ℝ) := by
  have h : (fun j => |signed f p j|) = p := by
    funext j
    change |p j * sign (f j)| = _
    rw [abs_mul,sign_abs,mul_one,abs_of_nonneg (hp.1 _)]
  rw [gaugeCost,h]
  congr 1
  apply sum_congr rfl
  intro j _
  change (O.c i j true:ℝ) * max (p j * sign (f j)) 0 +
    (O.c i j false:ℝ) * max (-(p j * sign (f j))) 0 = _
  cases he : f j <;> simp [sign,max_eq_left (hp.1 j),max_eq_right (neg_nonpos.mpr (hp.1 j)),mul_comm]

variable {D : Domain}

/-- Only geometric and rational input compatibility; no solution or
minimizer appears in this specification. -/
structure Layout (D : Domain) (O : Octants I) where
  pos : I → E
  h : ℝ
  pos_h : 0 < h
  inside : ∀ i, i ∈ O.interior ↔ pos i ∈ D.inside
  step : ∀ i ∈ O.interior, ∀ j b, pos (O.neighbor i j b) - pos i = edge h j b
  bnn : ∀ i ∈ O.interior, 0 ≤ O.b i
  cpos : ∀ i ∈ O.interior, ∀ j b, 0 < O.c i j b

namespace Layout
variable {O} (A : Layout D O)

include A in
theorem proper : O.table.Proper := by
  refine ⟨fun i hi _ _ => A.bnn i hi,fun i hi f _ j => A.cpos i hi j _,
    fun i => A.pos i 0,?_⟩
  intro i hi
  let f : Signs := fun _ => true
  refine ⟨f,signs_complete _,0,?_⟩
  have he := congrArg (fun v : E => v 0) (A.step i hi 0 true)
  have e : A.pos (O.neighbor i 0 true) 0 - A.pos i 0 = A.h := by
    simpa [edge,sign] using he
  exact sub_pos.mp (e.symm ▸ A.pos_h)

def grid : Grid D I (Signs × (Axis → ℝ)) where
  pos := A.pos
  active i := i ∈ O.interior
  inside_iff := A.inside
  admissible _ a := Simplex a.2
  next i a j := O.neighbor i j (a.1 j)
  p _ a := a.2
  δ := A.h
  radius_pos := A.pos_h
  pnn _ _ _ ha := ha.1
  normalized _ _ _ ha := ha.2
  offset_le i hi a _ j := by rw [A.step i hi,edge_norm A.pos_h]
  chart i hi a _ := by simpa only [A.step i hi] using chart A.pos_h a.1
  nonzero i hi a ha := by simpa only [A.step i hi] using strictly_moving A.pos_h a.1 a.2 ha
  cover i hi d hd := by
    obtain ⟨f,p,hp,t,ht,he⟩ := cover A.pos_h d hd
    exact ⟨(f,p),hp,t,ht,by simpa only [A.step i hi] using he⟩

end Layout
end
end Octants
end Finsler.Execute
