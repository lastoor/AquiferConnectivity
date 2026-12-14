import StencilCount.RingGauge

/-!
# A rotation-independent, quantitative √κ face-count obstruction

The original note uses gradients on the unit ring. Here we work slightly higher
in the horizontal-to-vertical ratio (z = 1 − 6 ε), and use cone monotonicity
instead. This avoids all limiting arguments at cone edges.

If F(x+y) < F(x), x and y cannot lie in a common all-data causal cone.
The separated test points on a quarter-ring below are pairwise incompatible.
They work for arbitrary real rays; there is no lattice-orientation restriction.
-/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

def OnRing (ε : ℝ) (x : Space) : Prop :=
  (x 0)^2 + (x 1)^2 = 1 ∧ x 2 = 1 - 6 * ε

lemma OnRing.ne {ε : ℝ} {x : Space} (hx : OnRing ε x) : x ≠ 0 := by
  intro h
  have h1 := hx.1
  rw [h] at h1
  norm_num at h1

lemma norm_ring {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1 / 128)
    {x : Space} (hx : OnRing ε x) : ‖x‖ ≤ 3/2 := by
  apply (sq_le_sq₀ (norm_nonneg _) (by norm_num : (0:ℝ) ≤ 3/2)).mp
  rw [coord_sq, hx.1, hx.2]
  have hz : 0 ≤ 1 - 6 * ε := by linarith
  have hz1 : (1 - 6 * ε)^2 ≤ 1 := by nlinarith
  linarith

lemma ring_high {ε : ℝ} (he : 0 < ε) {x : Space} (hx : OnRing ε x) :
    6 * ε ≤ ringGauge ε x := by
  have h : 1 ≤ ‖flat ε x‖ := by
    apply (sq_le_sq₀ (by norm_num : (0:ℝ) ≤ 1) (norm_nonneg _)).mp
    rw [flat_sq, hx.1]
    nlinarith only [sq_nonneg (ε * x 2)]
  apply le_trans _ (ring_bend he x)
  unfold bend
  rw [hx.2]
  linarith

lemma bend_nonpos {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1 / 128)
    {x y : Space} (hx : OnRing ε x) (hy : OnRing ε y)
    (hd : 128 * ε ≤ (x 0 - y 0)^2) : bend ε (x + y) ≤ 0 := by
  have hz : (x+y) 2 = 2 - 12 * ε := by
    rw [PiLp.add_apply, hx.2, hy.2]
    ring
  have hz0 : 0 ≤ (x+y) 2 := by linarith
  have hsmall : (ε * (x+y) 2)^2 ≤ 4 * ε := by
    have h1 : ε * (x+y) 2 ≤ 2 * ε := by nlinarith
    have h2 : 0 ≤ ε * (x+y) 2 := mul_nonneg he.le hz0
    have h3 : (ε * (x+y) 2)^2 ≤ (2 * ε)^2 :=
      (sq_le_sq₀ h2 (by positivity)).mpr h1
    nlinarith
  have hxy : ((x+y) 0)^2 + ((x+y) 1)^2 ≤ 4 - 128 * ε := by
    simp only [PiLp.add_apply]
    nlinarith only [hx.1, hy.1, hd, sq_nonneg (x 1 - y 1)]
  unfold bend
  apply sub_nonpos.mpr
  apply (sq_le_sq₀ (norm_nonneg _) hz0).mp
  rw [flat_sq]
  have hz2 : 4 - 48 * ε ≤ ((x+y) 2)^2 := by
    rw [hz]
    nlinarith only [sq_nonneg ε]
  linarith

lemma ring_low {ε : ℝ} (he : 0 < ε) {v : Space} (h : bend ε v ≤ 0) :
    ringGauge ε v ≤ 3/2 * (ε * ‖v‖) := by
  have hb : 0 ≤ base ε v := mul_nonneg he.le (norm_nonneg _)
  have ht := hyp_upper (bend ε v) (base ε v)
  rw [abs_of_nonpos h, abs_of_nonneg hb] at ht
  change ringGauge ε v ≤ 3/2 * base ε v
  unfold ringGauge
  linarith only [ht]

/-- Explicit cost reversal for two separated directions. -/
theorem ring_separated {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1 / 128)
    {x y : Space} (hx : OnRing ε x) (hy : OnRing ε y)
    (hd : 128 * ε ≤ (x 0 - y 0)^2) :
    ringGauge ε (x+y) < ringGauge ε x := by
  have hn : ‖x+y‖ ≤ 3 := by
    linarith only [norm_add_le x y, norm_ring he he1 hx, norm_ring he he1 hy]
  have hlo := ring_low he (bend_nonpos he he1 hx hy hd)
  linarith only [hlo, mul_le_mul_of_nonneg_left hn he.le, he, ring_high he hx]

def point (ε t : ℝ) : Space := !₂[t, Real.sqrt (1-t^2), 1 - 6*ε]

lemma point_ring (ε : ℝ) {t : ℝ} (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    OnRing ε (point ε t) := by
  refine ⟨?_, rfl⟩
  change t^2 + Real.sqrt (1-t^2)^2 = 1
  rw [Real.sq_sqrt (by nlinarith : 0 ≤ 1 - t^2)]
  ring

lemma mesh_separated {n : ℕ} (hn : 0 < n) {ε : ℝ} (hs : 128 * ε * n^2 ≤ (1:ℝ))
    {i j : Fin (n+1)} (hne : i ≠ j) :
    128 * ε ≤ ((i.val:ℝ) / n - (j.val:ℝ) / n)^2 := by
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  rw [← sub_div, div_pow, le_div_iff₀ (by positivity)]
  apply hs.trans
  rcases lt_or_gt_of_ne hne with h | h
  · have hlt : (i.val:ℝ) + 1 ≤ j.val := by exact_mod_cast (show i.val + 1 ≤ j.val from h)
    nlinarith only [hlt]
  · have hlt : (j.val:ℝ) + 1 ≤ i.val := by exact_mod_cast (show j.val + 1 ≤ i.val from h)
    nlinarith only [hlt]

/-- No orientation, conformity, unimodularity, integrality, or bounded length
assumption is imposed on the rays. The global coverage assumption could be
weakened to coverage of our shifted test ring alone. -/
theorem ring_face_lower {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1 / 128)
    {A I : Type*} [Fintype A] [Fintype I]
    (z : A → I → Space) (hc : ∀ a, Causal (ringGauge ε) (z a))
    (cover : ∀ x : Space, x ≠ 0 → ∃ a, InCone (z a) x) :
    1 < 128 * ε * (Fintype.card A : ℝ)^2 := by
  let n := Fintype.card A
  have hn : 0 < n := by
    obtain ⟨a, _⟩ := cover _ (point_ring ε (t := 0) le_rfl zero_le_one).ne
    exact Fintype.card_pos_iff.mpr ⟨a⟩
  by_contra! bad
  let w : Fin (n+1) → Space := fun i => point ε ((i.val:ℝ)/n)
  have hw (i : Fin (n+1)) : OnRing ε (w i) := by
    apply point_ring ε (by positivity)
    rw [div_le_iff₀ (by exact_mod_cast hn : (0:ℝ) < n), one_mul]
    exact_mod_cast (show i.val ≤ n by omega)
  have pack := face_packing (ring_bounds he (by linarith)) z hc w
    (fun i => cover _ (hw i).ne)
    (fun i j hij => ring_separated he he1 (hw i) (hw j) (mesh_separated hn bad hij))
  rw [Fintype.card_fin] at pack
  exact Nat.not_succ_le_self n pack

open scoped ContDiff

/-- For each prescribed κ ≥ 512 there is a smooth off-zero, uniformly
bounded gauge with parameters m=4/κ and M=4 for which **every** complete
all-data causal triangular cover has more than √(κ/512) faces. -/
theorem sharp_lower (κ : ℝ) (hk : 512 ≤ κ) :
    ∃ F : Space → ℝ, GaugeBounds F (4/κ) 4 ∧
      (∀ x : Space, x ≠ 0 → ContDiffAt ℝ ∞ F x) ∧
      ∀ (A : Type) [Fintype A] (z : A → Fin 3 → Space),
        (∀ a, Causal F (z a)) →
        (∀ x : Space, x ≠ 0 → ∃ a, InCone (z a) x) →
        Real.sqrt (κ / 512) < (Fintype.card A : ℝ) := by
  have hp : 0 < κ := by linarith
  have he : 0 < 4/κ := by positivity
  have he1 : 4/κ ≤ 1/128 := (div_le_iff₀ hp).mpr (by linarith)
  refine ⟨ringGauge (4/κ), ring_bounds he (by linarith), fun _ hx => ring_smooth he hx, ?_⟩
  intro A inst z hc cover
  have h := ring_face_lower he he1 z hc cover
  rw [← mul_div_assoc, div_mul_eq_mul_div, lt_div_iff₀ hp] at h
  apply (sq_lt_sq₀ (Real.sqrt_nonneg _) (Nat.cast_nonneg _)).mp
  rw [Real.sq_sqrt (by positivity : 0 ≤ κ/512)]
  linarith only [h]

end
end Finsler.StencilCount
