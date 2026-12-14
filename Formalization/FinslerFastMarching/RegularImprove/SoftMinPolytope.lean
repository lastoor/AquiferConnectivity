import RegularImprove.SoftMinGlobal
import RegularImprove.AccuracySupport

/-!
# First-order estimate for a constant Randers gauge on a polytope

The half-spaces are given in dual-unit coordinates, a convenient way of
specifying an arbitrary bounded convex polytope. The fact that the minimum
of their signed affine distances equals the continuum path infimum is proved
below, not required as an input to the error estimate.
-/
namespace Finsler.SoftMin
open Finsler.RegularError Finsler.Accuracy
open scoped InnerProductSpace
noncomputable section

variable {D : Domain} {I A B : Type*} {Q : Gauge D} {G : Grid D I A}

/-- Signed travel time to a supporting plane. -/
def plane (T : E ≃ₗ[ℝ] E) (b u : E) (c : ℝ) (x : E) : ℝ :=
  c - (⟪u,T x⟫_ℝ - ⟪b,x⟫_ℝ)

/-- The interior is exactly a finite intersection of strict affine half-spaces.
The matrix and the drift can be anisotropic and asymmetric, respectively. -/
structure Polytope (Q : Gauge D) (B : Type*) where
  T : E ≃ₗ[ℝ] E
  b : E
  u : B → E
  c : B → ℝ
  constant : Q.L = 0
  metric : ∀ x ∈ D.body, ∀ w, Q.F x w = ‖T w‖ - ⟪b,w⟫_ℝ
  unit : ∀ d, ‖u d‖ = 1
  interior : ∀ x, x ∈ D.inside ↔ ∀ d, 0 < plane T b (u d) (c d) x

namespace Polytope
variable (P : Polytope Q B)

def branch (x : E) (d : B) : ℝ := plane P.T P.b (P.u d) (P.c d) x

theorem change_branch (x y : E) (d : B) :
    P.branch x d - P.branch y d = ⟪P.u d,P.T (y-x)⟫_ℝ - ⟪P.b,y-x⟫_ℝ := by
  simp only [branch,plane,map_sub,inner_sub_right]
  ring

theorem outer {x : E} (hx : x ∉ D.inside) : ∃ d, P.branch x d ≤ 0 := by
  by_contra! hn
  exact hx ((P.interior x).mpr hn)

include P in
theorem subadditive : Q.Subadditive := by
  intro x hx v w
  rw [P.metric x hx,P.metric x hx,P.metric x hx,map_add,inner_add_right]
  linarith only [norm_add_le (P.T v) (P.T w)]

theorem drop {x : E} (hx : x ∈ D.body) (y : E) (d : B) :
    P.branch x d - P.branch y d ≤ Q.F x (y-x) := by
  rw [P.change_branch,P.metric x hx]
  refine sub_le_sub ?_ le_rfl
  simpa only [P.unit,one_mul] using real_inner_le_norm (P.u d) (P.T (y-x))

/-- Travel towards the plane along the minimizing ray. The endpoint can lie
past the physical boundary; chord_exit stops early in that case. -/
theorem below_branch {x : E} (hx : x ∈ D.inside) (d : B) :
    Q.pathValue x ≤ P.branch x d := by
  let v := P.T.symm (P.u d)
  have hv : 0 < ‖v‖ := by
    apply norm_pos_iff.mpr
    apply (map_ne_zero_iff P.T.symm P.T.symm.injective).mpr
    exact norm_pos_iff.mp (by rw [P.unit]; exact zero_lt_one)
  have hf := (mul_pos Q.mpos hv).trans_le (Q.lower x (D.incl hx) v)
  have hℓ : 0 < P.branch x d := (P.interior x).mp hx d
  let t := P.branch x d / Q.F x v
  have ht : 0 < t := div_pos hℓ hf
  have price : Q.F x (t • v) = P.branch x d := by
    rw [Q.hom x (D.incl hx) t ht.le]
    exact div_mul_cancel₀ _ hf.ne'
  have endpt : x + t • v ∉ D.inside := by
    intro hm
    have pos : 0 < P.branch (x + t • v) d := (P.interior _).mp hm d
    have eq := P.change_branch x (x + t • v) d
    have hv' : P.T v = P.u d := P.T.apply_symm_apply _
    rw [add_sub_cancel_left,map_smul,hv',real_inner_smul_right,
        real_inner_self_eq_norm_sq,P.unit] at eq
    rw [P.metric x (D.incl hx),map_smul,hv',norm_smul,
        Real.norm_of_nonneg ht.le,P.unit] at price
    linarith only [pos,eq,price]
  rw [Q.pathValue_eq_polyValue P.subadditive]
  have h := chord_exit Q hx (t • v)
  simpa only [P.constant, zero_mul, price, Q.poly_zero endpt, add_zero] using h

/-- Any continuous exit route pays at least the minimum plane price. -/
theorem minimum [Fintype B] [Nonempty B] {x : E} (hx : x ∈ D.inside) :
    ∃ d, Q.pathValue x = P.branch x d := by
  obtain ⟨d,_,hd⟩ := Finset.exists_min_image Finset.univ (P.branch x) Finset.univ_nonempty
  refine ⟨d, le_antisymm (P.below_branch hx d) ?_⟩
  rw [Q.pathValue_eq_polyValue P.subadditive]
  apply le_csInf (Q.tickets_ne x)
  intro c hc
  obtain ⟨y,_,hout,hcost⟩ := straight_exit P.subadditive P.constant (D.incl hx) hc (D.incl hx)
  obtain ⟨e,he⟩ := P.outer hout
  exact (hd e (Finset.mem_univ e)).trans
    (((le_sub_self_iff _).mpr he).trans ((P.drop (D.incl hx) y e).trans hcost))

/-- The homogeneous chart has exactly zero Taylor remainder. -/
def chart {i : I} (hi : G.active i) {σ : ℝ}
    (ha : ∀ a, G.admissible i a → ∀ j,
      Aperture σ (axis (P.T (G.w i a))) (P.T (G.z i a j))) :
    Chart G Q (fun k => P.branch (G.pos k)) σ 0 i where
  T := P.T
  drift := P.b
  u := P.u
  t := fun _ _ => 0
  metric := P.metric _ (G.mem hi)
  unit := P.unit
  aperture := ha
  expansion := by
    intro a _ j d
    simp only [P.change_branch,Grid.z,sub_self,abs_zero,le_refl]
  budget := by simp

/-- **First-order estimate across shocks**. The error constants are the
maximum one-jump collar penalty and the transformed aperture budget times
log of the number of planes; no factor depending on the number of steps. -/
theorem error [Fintype B] [Nonempty B] [Fintype I] {U : I → ℝ}
    (s : G.Solves Q U) {σ b : ℝ} (hσ : 0 < σ)
    (angle : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j,
      Aperture σ (axis (P.T (G.w i a))) (P.T (G.z i a j)))
    (collar : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j d,
      -b ≤ P.branch (G.pos (G.next i a j)) d)
    (k : I) (hk : G.active k) :
    |U k - Q.pathValue (G.pos k)| ≤ max b (σ * Real.log (Fintype.card B)) := by
  have hx := (G.inside_iff k).mp hk
  have h := branch_error (ℓ := fun i => P.branch (G.pos i)) s hσ
    le_rfl zero_lt_one (fun i hi => ⟨P.chart hi (angle i hi)⟩)
    (fun i hn => P.outer (fun hx => hn ((G.inside_iff i).mpr hx)))
    collar k hk (P.below_branch hx) (P.minimum hx)
  simp only [zero_mul,add_zero,sub_zero,div_one] at h
  rw [abs_le]
  exact ⟨by linarith only [h.1,le_max_right b (σ * Real.log (Fintype.card B))],
    h.2.trans (le_max_left _ _)⟩
end Polytope
end
end Finsler.SoftMin
