import RegularImprove.ExecuteFace
import RegularError.Rate

/-!
# A rational primal-dual checker for a full Randers triangle

For each vertex j use Yⱼ = T zⱼ and dⱼ = V(nextⱼ) − b·zⱼ.
The full continuous objective on this face is
  ‖Σ pⱼ Yⱼ‖₂ + Σ pⱼ dⱼ.
Any vector in the closed Euclidean unit ball underestimates the norm
by a linear functional. Thus three vertex inequalities certify a global
lower bound over *all* real barycentric weights, not just the samples
used by an optimizer. A feasible primal weight with a squared length
test gives the upper bound. No division or square root occurs in check.
This is a verifier of proposed witnesses, not a floating-point solver.
-/
namespace Finsler.Execute.Randers
open Finsler.RegularError Finsler.Geometry Finset
open scoped InnerProductSpace

abbrev Triple := Axis → ℚ

structure Face where
  y : Axis → Triple
  d : Triple

structure Witness where
  p : Triple
  dual : Triple
  radius : ℚ
  lo : ℚ
  hi : ℚ

def dot (u v : Triple) : ℚ := ∑ k, u k * v k

def mix (F : Face) (p : Triple) : Triple := fun k => ∑ j, p j * F.y j k

/-- Executable finite certificate. Does not use a real-valued gauge oracle. -/
def check (F : Face) (C : Witness) : Bool := decide (
  (∀ j, 0 ≤ C.p j) ∧ (∑ j, C.p j) = 1 ∧
  dot C.dual C.dual ≤ 1 ∧
  (∀ j, C.lo ≤ dot C.dual (F.y j) + F.d j) ∧
  0 ≤ C.radius ∧ dot (mix F C.p) (mix F C.p) ≤ C.radius ^ 2 ∧
  C.radius + dot C.p F.d ≤ C.hi)

noncomputable section
def vec (x : Triple) : E :=
  (WithLp.equiv 2 (Fin 3 → ℝ)).symm fun j => (x j : ℝ)

def realWeights (C : Witness) := fun j => (C.p j : ℝ)

def objective (F : Face) (p : Axis → ℝ) : ℝ :=
  ‖∑ j, p j • vec (F.y j)‖ + ∑ j, p j * (F.d j : ℝ)

theorem dot_eq (x y : Triple) : (dot x y : ℝ) = ⟪vec x,vec y⟫_ℝ := by
  rw [PiLp.inner_apply]
  simp [dot,vec,mul_comm]

theorem norm_le {x : Triple} {r : ℚ} (hr : 0 ≤ r) (hs : dot x x ≤ r^2) :
    ‖vec x‖ ≤ (r:ℝ) := by
  apply (sq_le_sq₀ (norm_nonneg _) (show 0 ≤ (r:ℝ) by exact_mod_cast hr)).mp
  rw [← real_inner_self_eq_norm_sq,← dot_eq]
  exact_mod_cast hs

theorem mix_eq (F : Face) (p : Triple) :
    vec (mix F p) = ∑ j, (p j:ℝ) • vec (F.y j) := by
  apply PiLp.ext
  intro k
  simp [vec,mix,Fin.sum_univ_three]

theorem bound_below (F : Face) (C : Witness) (hu : dot C.dual C.dual ≤ 1)
    (hl : ∀ j, C.lo ≤ dot C.dual (F.y j) + F.d j)
    {p : Axis → ℝ} (hp : Simplex p) :
    (C.lo:ℝ) ≤ objective F p := by
  have hnorm : ‖vec C.dual‖ ≤ 1 := by
    simpa using norm_le (x := C.dual) (r := 1) zero_le_one (by simpa using hu)
  calc
    _ = ∑ j, p j * (C.lo:ℝ) := by rw [← sum_mul,hp.2,one_mul]
    _ ≤ ∑ j, p j * (⟪vec C.dual,vec (F.y j)⟫_ℝ + (F.d j : ℝ)) := by
      apply sum_le_sum
      intro j _
      apply mul_le_mul_of_nonneg_left _ (hp.1 j)
      rw [← dot_eq]
      exact_mod_cast hl j
    _ = ⟪vec C.dual,∑ j, p j • vec (F.y j)⟫_ℝ + ∑ j, p j * (F.d j:ℝ) := by
      simp only [inner_sum,real_inner_smul_right,mul_add,sum_add_distrib]
    _ ≤ _ := add_le_add ((real_inner_le_norm _ _).trans
      (mul_le_of_le_one_left (norm_nonneg _) hnorm)) le_rfl

/-- Soundness, including feasibility and an explicit upper witness. -/
theorem check_sound {F : Face} {C : Witness} (h : check F C = true) :
    Simplex (realWeights C) ∧
    (∀ p, Simplex p → (C.lo:ℝ) ≤ objective F p) ∧
    objective F (realWeights C) ≤ (C.hi:ℝ) := by
  obtain ⟨hp,hs,hu,hl,hr,hq,hc⟩ := of_decide_eq_true h
  refine ⟨⟨fun j => by unfold realWeights; exact_mod_cast hp j,?_⟩,fun _ h => bound_below F C hu hl h,?_⟩
  · unfold realWeights
    exact_mod_cast hs
  · unfold objective realWeights
    rw [← mix_eq]
    apply (add_le_add (norm_le hr hq) le_rfl).trans
    unfold dot at hc
    exact_mod_cast hc

theorem enclosure {F : Face} {C : Witness} (h : check F C = true) :
    let m := sInf {t : ℝ | ∃ p, Simplex p ∧ objective F p = t}
    (C.lo:ℝ) ≤ m ∧ m ≤ (C.hi:ℝ) := by
  obtain ⟨hp,hl,hu⟩ := check_sound h
  let S := {t : ℝ | ∃ p, Simplex p ∧ objective F p = t}
  have hmem : objective F (realWeights C) ∈ S := ⟨_,hp,rfl⟩
  have lower : ∀ x ∈ S, (C.lo:ℝ) ≤ x := by
    rintro _ ⟨p,hp,rfl⟩
    exact hl p hp
  exact ⟨le_csInf ⟨_,hmem⟩ lower, (csInf_le ⟨_,lower⟩ hmem).trans hu⟩
end

/-- T = diag(2,3,6), axial offsets, b=(1/2,0,0), V=(29/6,3,1).
The offset term is V-b·z. All three weights are strictly positive. -/
def demoFace : Face := ⟨![![2,0,0],![0,3,0],![0,0,6]], ![13/3,3,1]⟩

def demoWitness : Witness := ⟨![1/3,4/9,2/9],![1/3,2/3,2/3],2,5,5⟩

theorem demo_verified : check demoFace demoWitness = true := by
  unfold check
  apply decide_eq_true
  have last {α : Type} (a b c : α) : ![a,b,c] 2 = c := rfl
  have last' {α : Type} (a : α) (s : Fin 2 → α) : Matrix.vecCons a s 2 = s 1 := rfl
  norm_num [demoWitness,demoFace,dot,mix,Fin.sum_univ_three,Fin.forall_fin_succ,last,last']

theorem demo_exact :
    sInf {t : ℝ | ∃ p, Simplex p ∧ objective demoFace p = t} = 5 := by
  obtain ⟨a,b⟩ := enclosure demo_verified
  norm_num [demoWitness] at a b
  exact le_antisymm b a

end Finsler.Execute.Randers
