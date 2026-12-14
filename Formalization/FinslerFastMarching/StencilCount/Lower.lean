import Geometry.Certificates
import Mathlib.Analysis.Convex.Cone.Extension

/-!
# An obstruction for all-data causal simplex updates

The rays below may have arbitrary lengths; the grid scale is absorbed into the rays.
We use a *necessary*, non-strict consequence of strict causality, for every minimizing
weight vector. This is the local, all-data model, not a lower bound for arbitrary
algorithms which merely write travel-time values.

The key observation is derivative-free. A cone with this property is monotone for
the gauge in its own partial order: if x and y are in the cone then F(x) ≤ F(x+y).
Choose a supporting form at x+t y; test the solver with labels given by the negative
of that form plus a constant. Then take t small. There is no differentiability or
generic-position assumption, even when x is on a boundary ray.
-/

namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
variable {I : Type*} [Fintype I] {F : V → ℝ} {m M : ℝ}

def InCone (z : I → V) (x : V) : Prop :=
  ∃ p : I → ℝ, (∀ i, 0 ≤ p i) ∧ bary z p = x

def cost (F : V → ℝ) (z : I → V) (d p : I → ℝ) : ℝ :=
  F (bary z p) + ∑ i, p i * d i

def Causal (F : V → ℝ) (z : I → V) : Prop :=
  ∀ d, (∀ i, 0 ≤ d i) → ∀ p, Simplex p →
    (∀ q, Simplex q → cost F z d p ≤ cost F z d q) →
    ∀ i, 0 < p i → d i ≤ cost F z d p

lemma gauge_nonneg (G : GaugeBounds F m M) (x : V) : 0 ≤ F x :=
  (mul_nonneg G.positive.le (norm_nonneg x)).trans (G.lo x)

lemma support (G : GaugeBounds F m M) (x : V) :
    ∃ L : V →ₗ[ℝ] ℝ, L x = F x ∧ ∀ y, L y ≤ F y := by
  by_cases hx : x = 0
  · subst x
    refine ⟨0, ?_, gauge_nonneg G⟩
    simpa using (G.hom 0 le_rfl 0).symm
  let f : V →ₗ.[ℝ] ℝ := LinearPMap.mkSpanSingleton x (F x) hx
  have hf : ∀ y : f.domain, f y ≤ F y := by
    rintro ⟨y, hy⟩
    obtain ⟨r, rfl⟩ := Submodule.mem_span_singleton.mp hy
    rw [LinearPMap.mkSpanSingleton'_apply]
    change r * F x ≤ F (r • x)
    rcases le_total 0 r with hr | hr
    · exact (G.hom _ hr _).symm.le
    · exact (mul_nonpos_of_nonpos_of_nonneg hr (gauge_nonneg G _)).trans (gauge_nonneg G _)
  obtain ⟨L, hL, hle⟩ :=
    exists_extension_of_le_sublinear f F (fun r hr => G.hom r hr.le) G.sub hf
  refine ⟨L, ?_, hle⟩
  rw [← f.domain.coe_mk x (Submodule.mem_span_singleton_self _), hL,
      LinearPMap.mkSpanSingleton'_apply_self]

lemma support_labels (z : I → V) (L : V →ₗ[ℝ] ℝ) (c : ℝ)
    {p : I → ℝ} (hp : Simplex p) :
    cost F z (fun i => c - L (z i)) p =
      F (bary z p) + (c - L (bary z p)) := by
  simp only [cost, bary, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.2,
    one_mul, map_sum, map_smul, smul_eq_mul]

lemma support_active (G : GaugeBounds F m M) {z : I → V} (hc : Causal F z)
    (p : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    (L : V →ₗ[ℝ] ℝ) (he : L (bary z p) = F (bary z p)) (hL : ∀ y, L y ≤ F y)
    (i : I) (hi : 0 < p i) : 0 ≤ L (z i) := by
  classical
  let R := ∑ j, p j
  have hR : 0 < R := hi.trans_le (Finset.single_le_sum (f := p) (fun j _ => hp j)
    (Finset.mem_univ i))
  let q := fun j => R⁻¹ * p j
  have hq : Simplex q := simplex_normalize hR hp rfl
  have hqe : L (bary z q) = F (bary z q) := by
    unfold q
    rw [bary_scale, map_smul, smul_eq_mul, G.hom _ (inv_pos.mpr hR).le, he]
  let c := ∑ j, |L (z j)|
  have hd : ∀ j, 0 ≤ c - L (z j) := by
    intro j
    exact sub_nonneg.mpr ((le_abs_self _).trans (Finset.single_le_sum
      (f := fun k => |L (z k)|) (fun k _ => abs_nonneg _) (Finset.mem_univ j)))
  have hval : cost F z (fun j => c - L (z j)) q = c := by
    rw [support_labels _ _ _ hq, hqe]
    ring
  have hv := hc _ hd q hq (by
    intro r hr
    rw [hval, support_labels _ _ _ hr]
    linarith only [hL (bary z r)]) i (mul_pos (inv_pos.mpr hR) hi)
  rw [hval] at hv
  linarith only [hv]

/-- A necessary cone monotonicity condition, even on lower-dimensional subfaces. -/
theorem cone_mono (G : GaugeBounds F m M) {z : I → V} (hc : Causal F z)
    {x y : V} (hx : InCone z x) (hy : InCone z y) : F x ≤ F (x + y) := by
  by_contra! bad
  obtain ⟨t, ht, ts⟩ := exists_pos_mul_lt (sub_pos.mpr bad) (F (-y) + (F x - F (x+y)))
  have htn := mul_nonneg (gauge_nonneg G (-y)) ht.le
  have ht1 : t < 1 := by
    by_contra! ht1
    linarith only [ts, htn, le_mul_of_one_le_right (sub_pos.mpr bad).le ht1]
  have hts : t * F (-y) < F x - F (x+y) := by
    linarith only [ts, mul_pos (sub_pos.mpr bad) ht]
  obtain ⟨p, hp, ex⟩ := hx
  obtain ⟨q, hq, ey⟩ := hy
  let r := fun i => p i + t * q i
  have hr : ∀ i, 0 ≤ r i := fun i => add_nonneg (hp i) (mul_nonneg ht.le (hq i))
  have er : bary z r = x + t • y := by
    rw [← ex, ← ey, ← bary_scale]
    simp only [bary, r, add_smul, Finset.sum_add_distrib]
  obtain ⟨L, he, hL⟩ := support G (bary z r)
  have hLy : 0 ≤ L y := by
    rw [← ey, bary, map_sum]
    refine Finset.sum_nonneg (fun i _ => ?_)
    rw [map_smul, smul_eq_mul]
    rcases (hq i).eq_or_lt with h | h
    · rw [← h, zero_mul]
    · exact mul_nonneg h.le (support_active G hc r hr L he hL i
        (add_pos_of_nonneg_of_pos (hp i) (mul_pos ht h)))
  rw [er, map_add, map_smul, smul_eq_mul] at he
  have hl := hL (x + y)
  rw [map_add] at hl
  have hlo := G.sub (x + t • y) (t • (-y))
  rw [G.hom _ ht.le, smul_neg, add_neg_cancel_right] at hlo
  linarith only [hlo, hts, hl, he, mul_nonneg (sub_pos.mpr ht1).le hLy]

/-- Any set of n mutually obstructing directions requires at least n faces. -/
theorem face_packing (G : GaugeBounds F m M)
    {A B : Type*} [Fintype A] [Fintype B]
    (z : A → I → V) (hc : ∀ a, Causal F (z a))
    (w : B → V) (cover : ∀ i, ∃ a, InCone (z a) (w i))
    (sep : ∀ i j, i ≠ j → F (w i + w j) < F (w i)) :
    Fintype.card B ≤ Fintype.card A := by
  choose f hf using cover
  apply Fintype.card_le_of_injective f
  intro i j hij
  by_contra hne
  have h := hf i
  rw [hij] at h
  exact not_le_of_gt (sep i j hne) (cone_mono G (hc _) h (hf j))

end
end Finsler.StencilCount
