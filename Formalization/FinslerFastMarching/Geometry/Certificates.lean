import Geometry.Causality
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Positivity

/-! # Quantitative certificates for cube charts

The estimates here hold for any real normed space, without symmetry of the
cost. They explain how a finite corner check, a mesh diameter bound, or the
rounded layer test can replace the abstract hypothesis of `activeGap`.
-/
namespace Finsler.Geometry
noncomputable section
open scoped InnerProductSpace

variable {I : Type*} [Fintype I] {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Uniform comparison with a fixed ambient norm. For the 3D construction the
ambient norm is the Euclidean norm. -/
structure GaugeBounds (F : V → ℝ) (m M : ℝ) : Prop where
  positive : 0 < m
  ordered : m ≤ M
  sub : ∀ x y, F (x + y) ≤ F x + F y
  hom : ∀ (t : ℝ), 0 ≤ t → ∀ x, F (t • x) = t * F x
  lo : ∀ x, m * ‖x‖ ≤ F x
  hi : ∀ x, F x ≤ M * ‖x‖

variable {F : V → ℝ} {m M : ℝ}

lemma GaugeBounds.upper_pos (G : GaugeBounds F m M) : 0 < M :=
  lt_of_lt_of_le G.positive G.ordered

lemma GaugeBounds.shift (G : GaugeBounds F m M) (x y : V) :
    F x ≤ F y + M * ‖x - y‖ := by
  have h := G.sub y (x - y)
  rw [add_sub_cancel] at h
  exact le_trans h (add_le_add_left (G.hi _) _)

lemma GaugeBounds.weighted (G : GaugeBounds F m M) (z : I → V) (p : I → ℝ)
    (hp : ∀ i, 0 ≤ p i) :
    F (bary z p) ≤ ∑ i, p i * F (z i) := by
  classical
  have aux : ∀ s : Finset I, F (∑ i ∈ s, p i • z i) ≤ ∑ i ∈ s, p i * F (z i) := by
    intro s
    induction s using Finset.induction_on with
    | empty =>
      simpa using (G.hom 0 le_rfl 0).le
    | @insert i t hi ih =>
      rw [Finset.sum_insert hi, Finset.sum_insert hi]
      apply le_trans (G.sub _ _)
      rw [G.hom _ (hp i)]
      exact add_le_add_left ih _
  exact aux Finset.univ

lemma bary_sub (z y : I → V) (p : I → ℝ) :
    bary z p - bary y p = bary (fun i => z i - y i) p := by
  simp only [bary, smul_sub, Finset.sum_sub_distrib]

lemma bary_const {p : I → ℝ} (hp : Simplex p) (x : V) :
    bary (fun _ => x) p = x := by rw [bary, ← Finset.sum_smul, hp.2, one_smul]

lemma norm_bary_le {p : I → ℝ} (hp : Simplex p) {z : I → V} {r : ℝ}
    (hz : ∀ i, ‖z i‖ ≤ r) : ‖bary z p‖ ≤ r := by
  calc
    _ ≤ ∑ i, ‖p i • z i‖ := norm_sum_le _ _
    _ ≤ ∑ i, p i * r := Finset.sum_le_sum fun i _ => by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hp.1 i)]
      exact mul_le_mul_of_nonneg_left (hz i) (hp.1 i)
    _ = r := by rw [← Finset.sum_mul, hp.2, one_mul]

lemma bary_near {p : I → ℝ} (hp : Simplex p) {z : I → V} {v : V} {r : ℝ}
    (hz : ∀ i, ‖z i - v‖ ≤ r) : ‖bary z p - v‖ ≤ r := by
  simpa only [← bary_sub z (fun _ => v) p, bary_const hp] using
    norm_bary_le (z := fun i => z i - v) hp hz

/-- The planar inset argument only needs two geometric checks: the triangle
belongs to the layer where F ≥ t, and its 2T−T reflection belongs to the
outer sublevel. No differentiability is used. -/
theorem layer_margin {z : I → V} {m t : ℝ}
    (hlt : 8 * m / 9 ≤ t)
    (hin : ∀ q, Simplex q → t ≤ F (bary z q))
    (hout : ∀ q, Simplex q → ∀ i, F ((2 : ℝ) • bary z q - z i) ≤ 3 * t / 2) :
    ChartMargin F z (4 * m / 9) := by
  intro q hq i
  linarith only [hlt, hin q hq, hout q hq i]

/-- Perturbation of a triangle may lose at most 5Mη in the reflection
certificate. Every rounded barycenter is perturbed by at most η. -/
theorem perturb_margin (G : GaugeBounds F m M) {z y : I → V} {γ η : ℝ}
    (hγ : ChartMargin F z γ) (hz : ∀ i, ‖z i - y i‖ ≤ η) :
    ChartMargin F y (γ - 5 * M * η) := by
  intro q hq i
  have hb : ‖bary z q - bary y q‖ ≤ η := by
    rw [bary_sub]
    exact norm_bary_le hq hz
  have he : ‖((2 : ℝ) • bary y q - y i) - ((2 : ℝ) • bary z q - z i)‖ ≤ 3 * η := by
    rw [show ((2 : ℝ) • bary y q - y i) - ((2 : ℝ) • bary z q - z i) =
         (z i - y i) - (2 : ℝ) • (bary z q - bary y q) by rw [smul_sub]; abel]
    apply le_trans (norm_sub_le _ _)
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    linarith only [hz i, hb]
  have hg := G.shift (bary z q) (bary y q)
  have hf := G.shift ((2 : ℝ) • bary y q - y i) ((2 : ℝ) • bary z q - z i)
  linarith only [hg, hf, hγ q hq i,
    mul_le_mul_of_nonneg_left hb G.upper_pos.le, mul_le_mul_of_nonneg_left he G.upper_pos.le]

/-- Explicit 7m/36 in the sharp layer construction, for a mesh satisfying
the stated layer and rounding inequalities. This does not presume the
existence or size of a planar subdivision. -/
theorem round_layer (G : GaugeBounds F m M) {z y : I → V} {t η : ℝ}
    (hlt : 8 * m / 9 ≤ t)
    (hin : ∀ q, Simplex q → t ≤ F (bary z q))
    (hout : ∀ q, Simplex q → ∀ i, F ((2 : ℝ) • bary z q - z i) ≤ 3 * t / 2)
    (hz : ∀ i, ‖z i - y i‖ ≤ η) (hη : 20 * M * η ≤ m) :
    ChartMargin F y (7 * m / 36) := by
  have h := perturb_margin G (layer_margin hlt hin hout) hz
  intro q hq i
  linarith only [h q hq i, hη]

/-- A mesh can instead be certified using its diameter. -/
theorem diameter_margin (G : GaugeBounds F m M) {z : I → V} {r : ℝ}
    (hlo : ∀ q, Simplex q → 1 ≤ ‖bary z q‖)
    (hd : ∀ i j, ‖z i - z j‖ ≤ r) : ChartMargin F z (m - M * r) := by
  intro q hq i
  have hb : ‖bary z q - z i‖ ≤ r := bary_near hq (fun j => hd j i)
  have h := G.shift ((2 : ℝ) • bary z q - z i) (bary z q)
  rw [show (2 : ℝ) • bary z q - z i - bary z q = bary z q - z i by rw [two_smul]; abel] at h
  linarith only [h, G.lo (bary z q), mul_le_mul_of_nonneg_left hb G.upper_pos.le,
    le_mul_of_one_le_right G.positive.le (hlo q hq)]

/-- A finite corner test is sufficient for a quadtree cell.  Membership
in the larger square is expressed using convex combinations of its four
corners; the cell may be split into arbitrarily many triangular pieces. -/
theorem quadtree_margin (G : GaugeBounds F m M) {z : I → V} {c : V}
    {corner : Fin 4 → V} (hc : 1 ≤ ‖c‖)
    (htest : ∀ j, F (corner j) ≤ 5 * F c / 4)
    (href : ∀ q, Simplex q → ∃ r, Simplex r ∧
      (2 : ℝ) • c - bary z q = bary corner r)
    (hout : ∀ q, Simplex q → ∀ i, ∃ r, Simplex r ∧
      (2 : ℝ) • bary z q - z i = bary corner r) :
    ChartMargin F z (m / 4) := by
  have huv : ∀ r, Simplex r → F (bary corner r) ≤ 5 * F c / 4 := by
    intro r hr
    apply le_trans (G.weighted corner r hr.1)
    calc
      _ ≤ ∑ j, r j * (5 * F c / 4) :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (htest j) (hr.1 j)
      _ = _ := by rw [← Finset.sum_mul, hr.2, one_mul]
  intro q hq i
  obtain ⟨u, hu, eu⟩ := href q hq
  obtain ⟨v, hv, ev⟩ := hout q hq i
  have h := G.sub (bary z q) ((2 : ℝ) • c - bary z q)
  rw [add_sub_cancel, G.hom 2 (by norm_num), eu] at h
  rw [ev]
  linarith only [h, huv u hu, huv v hv, G.lo c, le_mul_of_one_le_right G.positive.le hc]

section Normal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

lemma chart_normal_bary {n : E} {z : I → E} {p : I → ℝ}
    (hz : ∀ i, ⟪n,z i⟫_ℝ = 1) (hp : Simplex p) : ⟪n, bary z p⟫_ℝ = 1 := by
  simpa only [bary, inner_sum, real_inner_smul_right, hz, mul_one] using hp.2

lemma chart_no_cancel {n : E} {z : I → E} {p : I → ℝ}
    (hn : ‖n‖ = 1) (hz : ∀ i, ⟪n,z i⟫_ℝ = 1) (hp : Simplex p) :
    1 ≤ ‖bary z p‖ := by
  have h := real_inner_le_norm n (bary z p)
  simpa only [chart_normal_bary hz hp, hn, one_mul] using h

/-- Signed chart normals convert diameter control into the moment estimate
used by the regular error theorem. Physical offsets may have different
primitive lengths. -/
theorem physical_chart {n : E} {z : I → E} {s : I → ℝ} {h : ℝ}
    (hn : ‖n‖ = 1) (hz : ∀ i, ⟪n,z i⟫_ℝ = 1)
    (hupper : ∀ i, ‖z i‖ ≤ Real.sqrt 3)
    (hs : ∀ i, 1 ≤ s i) (hh : 0 < h) :
    (∀ i, ‖h • s i • z i‖ ≤ Real.sqrt 3 * ⟪n,h • s i • z i⟫_ℝ) ∧
    (∀ i, h ≤ ⟪n,h • s i • z i⟫_ℝ) ∧
    (∀ p, Simplex p → h ≤ ‖bary (fun i => h • s i • z i) p‖) := by
  have hs' : ∀ i, 0 ≤ s i := fun i => le_trans zero_le_one (hs i)
  have hb : ∀ i, h ≤ ⟪n,h • s i • z i⟫_ℝ := by
    intro i
    rw [real_inner_smul_right, real_inner_smul_right, hz, mul_one]
    exact le_mul_of_one_le_right hh.le (hs i)
  refine ⟨?_, hb, ?_⟩
  · intro i
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_pos hh, abs_of_nonneg (hs' i), real_inner_smul_right,
      real_inner_smul_right, hz, mul_one, ← mul_assoc, mul_comm (Real.sqrt 3)]
    exact mul_le_mul_of_nonneg_left (hupper i) (mul_nonneg hh.le (hs' i))
  · intro p hp
    apply le_trans _ (show ⟪n,bary (fun i => h • s i • z i) p⟫_ℝ ≤
      ‖bary (fun i => h • s i • z i) p‖ by
        simpa only [hn, one_mul] using real_inner_le_norm n
          (bary (fun i => h • s i • z i) p))
    rw [bary, inner_sum]
    calc
      h = ∑ i, p i * h := by rw [← Finset.sum_mul, hp.2, one_mul]
      _ ≤ _ := Finset.sum_le_sum fun i _ => by
        rw [real_inner_smul_right]
        exact mul_le_mul_of_nonneg_left (hb i) (hp.1 i)

end Normal
end
end Finsler.Geometry
