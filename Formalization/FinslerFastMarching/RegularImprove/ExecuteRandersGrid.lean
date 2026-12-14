import RegularImprove.ExecuteRanders

/-!
# Heterogeneous Randers: from executable face checks to a full grid residual

The local transformed coordinates and signed costs may be represented
with a certified per-vertex error allowance. The real coefficients Tᵢ,bᵢ
can vary at every site. The finite checker handles all competitors on all
faces. The external data-fidelity hypothesis is separate: it relates the
submitted rational intervals to the intended physical field and geometry.
This theorem certifies returned labels, not an inexact acceptance order.
-/
namespace Finsler.Execute.Randers
open Finsler.RegularError Finsler.Geometry Finsler.Regular Finset
open scoped InnerProductSpace

variable {I J : Type*}

structure Submission (I J : Type*) where
  interior : List I
  faces : I → List J
  label : I → ℚ
  data : I → J → Face
  witness : I → J → Witness
  slack : I → J → ℚ
  residual : ℚ

namespace Submission
variable (A : Submission I J)

/-- For each listed node all faces must give a lower bound and one
face must give the upper bound. The list may not omit any physical face. -/
def atSite (i : I) : Bool :=
  ((A.faces i).all fun f =>
    check (A.data i f) (A.witness i f) &&
    decide (A.label i - A.residual ≤ (A.witness i f).lo - A.slack i f)) &&
  ((A.faces i).any fun f =>
    decide ((A.witness i f).hi + A.slack i f ≤ A.label i + A.residual))

def audit : Bool := decide (0 ≤ A.residual) && A.interior.all A.atSite

noncomputable section

def V (i : I) : ℝ := A.label i

variable {D : Domain} {G : Grid D I (FaceAction J)} {Q : Gauge D}
variable (T : Triangles G Q)

/-- Fidelity concerns only the metric, geometry, submitted labels and
rounding allowances. No minimizer or Bellman property is assumed. -/
structure Faithful : Prop where
  sites : ∀ i, G.active i ↔ i ∈ A.interior
  faces : ∀ i, G.active i → ∀ f, f ∈ T.faces i ↔ f ∈ A.faces i
  zero : ∀ i, ¬G.active i → A.V i = 0
  inputs : ∀ i, G.active i → ∃ (M : E →ₗ[ℝ] E) (b : E),
    (∀ v, Q.F (G.pos i) v = ‖M v‖ - ⟪b,v⟫_ℝ) ∧
    ∀ f ∈ T.faces i, ∀ j,
      ‖vec ((A.data i f).y j) - M (G.z i (f,0) j)‖ +
      |((A.data i f).d j : ℝ) - (A.V (G.next i (f,0) j) - ⟪b,G.z i (f,0) j⟫_ℝ)| ≤
        (A.slack i f : ℝ)

end
end Submission

noncomputable section
variable {D : Domain} {G : Grid D I (FaceAction J)} {Q : Gauge D}

/-- Uniform stability of a continuum of barycentric competitors, including
edges and vertices. No angular net or sampling premise is used. -/
theorem objective_close {F : Face} {y : Axis → E} {d : Axis → ℝ} {τ : ℝ}
    (h : ∀ j, ‖vec (F.y j) - y j‖ + |(F.d j:ℝ) - d j| ≤ τ)
    {p : Axis → ℝ} (hp : Simplex p) :
    |objective F p - (‖∑ j, p j • y j‖ + ∑ j, p j * d j)| ≤ τ := by
  unfold objective
  rw [add_sub_add_comm]
  apply (abs_add_le _ _).trans
  apply (add_le_add (abs_norm_sub_norm_le _ _) le_rfl).trans
  rw [← sum_sub_distrib,← sum_sub_distrib]
  simp only [← smul_sub,← mul_sub]
  apply (add_le_add (norm_sum_le _ _) (Finset.abs_sum_le_sum_abs _ _)).trans
  rw [← sum_add_distrib]
  calc
    _ ≤ ∑ j, p j * τ := by
      apply sum_le_sum
      intro j _
      rw [norm_smul,Real.norm_eq_abs,abs_mul,abs_of_nonneg (hp.1 _),← mul_add]
      exact mul_le_mul_of_nonneg_left (h j) (hp.1 j)
    _ = _ := by rw [← sum_mul,hp.2,one_mul]

namespace Submission
variable {A : Submission I J} {T : Triangles G Q}

theorem Faithful.close (H : A.Faithful T) {i : I} (hi : G.active i)
    {f : J} (hf : f ∈ T.faces i) {p : Axis → ℝ} (hp : Simplex p) :
    |objective (A.data i f) p - G.trial Q i (f,p) A.V| ≤ (A.slack i f:ℝ) := by
  obtain ⟨M,b,hM,hfit⟩ := H.inputs i hi
  have eq : G.trial Q i (f,p) A.V =
      ‖∑ j, p j • M (G.z i (f,0) j)‖ +
        ∑ j, p j * (A.V (G.next i (f,0) j) - ⟪b,G.z i (f,0) j⟫_ℝ) := by
    simp only [Grid.trial,Grid.w,Grid.avg,Grid.z,T.weights i hi f hf p,
      T.vertices i hi f hf p,hM,map_sum,map_smul,inner_sum,real_inner_smul_right,
      mul_sub,sum_sub_distrib]
    ring
  rw [eq]
  exact objective_close (hfit f hf) hp

theorem full_residual (H : A.Faithful T) (ha : A.audit = true) :
    G.Residual Q A.V (A.residual:ℝ) := by
  have test (i : I) (hi : G.active i) : A.atSite i = true :=
    List.all_eq_true.mp (Bool.and_eq_true_iff.mp ha).2 i ((H.sites i).mp hi)
  have upper (i : I) (hi : G.active i) (f : J) (hf : f ∈ T.faces i) :=
    Bool.and_eq_true_iff.mp (List.all_eq_true.mp
      (Bool.and_eq_true_iff.mp (test i hi)).1 f ((H.faces i hi f).mp hf))
  refine ⟨H.zero,?_,?_⟩
  · rintro i hi ⟨f,p⟩ had
    obtain ⟨hf,hp⟩ := (T.all_weights i hi f p).mp had
    obtain ⟨hc,hl⟩ := upper i hi f hf
    have h := (check_sound hc).2.1 _ hp
    have fit := (abs_le.mp (H.close hi hf hp)).2
    have low : A.V i - (A.residual : ℝ) ≤ ((A.witness i f).lo:ℝ) - A.slack i f := by
      unfold V
      exact_mod_cast of_decide_eq_true hl
    linarith only [h,fit,low]
  · intro i hi
    obtain ⟨f,hf,he⟩ := List.any_eq_true.mp (Bool.and_eq_true_iff.mp (test i hi)).2
    have hf' := (H.faces i hi f).mpr hf
    obtain ⟨hp,_,hu⟩ := check_sound (upper i hi f hf').1
    refine ⟨(f,realWeights (A.witness i f)),(T.all_weights i hi _ _).mpr ⟨hf',hp⟩,?_⟩
    have fit := (abs_le.mp (H.close hi hf' hp)).1
    have high : ((A.witness i f).hi:ℝ) + A.slack i f ≤ A.V i + A.residual := by
      unfold V
      exact_mod_cast of_decide_eq_true he
    linarith only [fit,hu,high]

/-- A verified numerical error budget is additive to *any* geometric
path-value bound for this same grid and metric. -/
theorem certified_path_error [Fintype I] {U : I → ℝ} (s : G.Solves Q U)
    (H : A.Faithful T) (ha : A.audit = true)
    {h : ℝ} (hh : 0 < h) (step : ∀ i, G.active i → ∀ a, G.admissible i a → h ≤ ‖G.w i a‖)
    (small : (A.residual:ℝ) < Q.m*h)
    {k : I} (hk : G.active k) {E₀ : ℝ} (geometric : |U k - Q.pathValue (G.pos k)| ≤ E₀) :
    |A.V k - Q.pathValue (G.pos k)| ≤
      (A.residual:ℝ) / (Q.m*h) * (Q.M * D.r + Q.M * G.δ) + E₀ := by
  have hρ : 0 ≤ (A.residual:ℝ) := by exact_mod_cast of_decide_eq_true (Bool.and_eq_true_iff.mp ha).1
  exact (abs_sub_le _ _ _).trans (add_le_add
    (Grid.residual_error s (full_residual H ha) hh step hρ small
      (mul_nonneg Q.Mpos.le G.radius_pos.le) (G.general_shield Q) k hk) geometric)

end Submission
end
end Finsler.Execute.Randers
