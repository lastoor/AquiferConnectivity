import RegularImprove.StencilRound

/-! # The shell-adapted denominator

In a layer of gauge size t we need resolution only M/t, not M/m.
After clipping, every snapped triple uses the same signed chart and
lies within 3/(2N) of three points of the original triangle. These
points need not surround the high witness: the reflection inequality
on the *whole* original triangle suffices for a positive causal margin.
The same argument controls the gauge cost of every primitive ray. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical InnerProductSpace
noncomputable section

variable {F : E → ℝ} {m M t : ℝ} {i : Fin 3} {b : Bool}
  {z : Fin 3 → E} {N : ℕ}

/-- The properties required later, with no reliance on shape regularity
or a conforming simplicial complex. -/
structure Good (F : E → ℝ) (m M : ℝ) (f : Record) : Prop where
  plane : ∃ n : E, ‖n‖ = 1 ∧ ∀ j, ⟪n,proj f j⟫_ℝ = 1
  radius : ∀ j, ‖vertex f j‖ ≤ 17 * Real.sqrt 3 * (M / m)
  cost : ∀ j, F (vertex f j) ≤ 23 * M
  margin : ChartMargin F (proj f) (m/32)

theorem patch_bound (G : GaugeBounds F m M)
    (href : ∀ j k, F ((2:ℝ) • z j - z k) ≤ 7*t/6)
    {x y : E} (hx : Hit z x) (hy : Hit z y) :
    F ((2:ℝ) • x - y) ≤ 7*t/6 := by
  obtain ⟨p,hp,rfl⟩ := hx
  obtain ⟨q,hq,rfl⟩ := hy
  exact vertex_to_patch G href hp hq

theorem subpatch_margin (G : GaugeBounds F m M)
    (href : ∀ j k, F ((2:ℝ) • z j - z k) ≤ 7*t/6)
    (w : E) (hw : Hit z w) (hh : t ≤ F w)
    {y : Fin 3 → E} (hy : ∀ j, Hit z (y j)) :
    ChartMargin F y (t/2) := by
  intro p hp j
  have hu : Hit z (bary y p) := hull_hit (bary_mem hp (fun k => hit_mem (hy k)))
  have hs := G.sub ((2:ℝ) • w - bary y p) (bary y p)
  rw [sub_add_cancel,G.hom _ (by norm_num : (0:ℝ) ≤ 2)] at hs
  linarith only [hh,hs,patch_bound G href hw hu,patch_bound G href hu (hy j)]

theorem scale_choice (G : GaugeBounds F m M) (ht : m ≤ t) (hcap : t ≤ 2*M) :
    ∃ N : ℕ, 0 < N ∧ (N:ℝ) ≤ 17 * (M / m) ∧ 16*M ≤ (N:ℝ)*t ∧ (N:ℝ)*t ≤ 18*M := by
  have hm := G.positive
  have ht' := hm.trans_le ht
  have hM := G.upper_pos
  let N := ⌈16*M/t⌉₊
  have hlo : 16*M/t ≤ (N:ℝ) := Nat.le_ceil _
  have hhi : (N:ℝ) < 16*M/t + 1 := Nat.ceil_lt_add_one (by positivity)
  have hn : 0 < (N:ℝ) := lt_of_lt_of_le (by positivity) hlo
  refine ⟨N,by exact_mod_cast hn,?_,(div_le_iff₀ ht').mp hlo,?_⟩
  · rw [← mul_div_assoc,le_div_iff₀ hm]
    have ha := (lt_div_iff₀ ht').mp (show (N:ℝ)-1 < 16*M/t by linarith only [hhi])
    have hb : (0:ℝ) ≤ N - 1 := sub_nonneg.mpr (by
      exact_mod_cast Nat.succ_le_of_lt (show 0 < N by exact_mod_cast hn))
    linarith only [ha,mul_le_mul_of_nonneg_left ht hb,G.ordered]
  · have ha := (lt_div_iff₀ ht').mp (show (N:ℝ)-1 < 16*M/t by linarith only [hhi])
    linarith only [ha,hcap]

theorem snapped_margin (G : GaugeBounds F m M) (ht : m ≤ t)
    (hN : 0 < N) (hlo : 16*M ≤ (N:ℝ)*t)
    {f : Record} {y : Fin 3 → E}
    (h : ChartMargin F y (t/2)) (hy : ∀ j, shadow (f j) i b N (y j)) :
    ChartMargin F (proj f) (m/32) := by
  have hn : 0 < (N:ℝ) := by exact_mod_cast hN
  have hnear : ∀ j, ‖y j - proj f j‖ ≤ 3*(N:ℝ)⁻¹/2 := fun j => (hy j).2.2
  have htr : 16*M*(N:ℝ)⁻¹ ≤ t := by
    rw [← div_eq_mul_inv,div_le_iff₀ hn,mul_comm t]
    exact hlo
  intro q hq j
  apply le_trans _ (perturb_margin G h hnear q hq j)
  linarith only [htr,ht]

theorem snapped_cost (G : GaugeBounds F m M)
    (href : ∀ j k, F ((2:ℝ) • z j - z k) ≤ 7*t/6)
    (hN : 0 < N) (hhi : (N:ℝ)*t ≤ 18*M)
    {f : Record} {y : Fin 3 → E}
    (hy : ∀ j, Hit z (y j)) (hs : ∀ j, shadow (f j) i b N (y j)) (j : Fin 3) :
    F (vertex f j) ≤ 23 * M := by
  have hn : 0 < (N:ℝ) := by exact_mod_cast hN
  have hM := G.upper_pos
  have hδ : ‖proj f j - y j‖ ≤ 3*(N:ℝ)⁻¹/2 := by
    rw [norm_sub_rev]
    exact (hs j).2.2
  have hy' := patch_bound G href (hy j) (hy j)
  rw [show (2:ℝ) • y j - y j = y j by module] at hy'
  have hf : F (proj f j) ≤ 7*t/6 + M*(3*(N:ℝ)⁻¹/2) :=
    (G.shift _ _).trans (add_le_add hy' (mul_le_mul_of_nonneg_left hδ hM.le))
  have hscale : repScale f j ≤ (N:ℝ) := by
    rw [← (hs j).2.1]
    exact (scale_bounds (f j).pos (f j).face (f j).j).2
  have hpos : 0 ≤ F (proj f j) :=
    (mul_nonneg G.positive.le (norm_nonneg _)).trans (G.lo _)
  rw [vertex,G.hom _ (zero_le_one.trans (repScale_ge f j))]
  apply (mul_le_mul hscale hf hpos hn.le).trans
  rw [show (N:ℝ)*(7*t/6 + M*(3*(N:ℝ)⁻¹/2)) = 7*((N:ℝ)*t)/6 + 3*M/2 by
    field_simp; ring]
  linarith only [hhi,hM]

theorem round_triangle (G : GaugeBounds F m M) (ht : m ≤ t) (hcap : t ≤ 2*M)
    (hz : ∀ j, Same i b (z j))
    (href : ∀ j k, F ((2:ℝ) • z j - z k) ≤ 7*t/6)
    (w : E) (hw : Hit z w) (hh : t ≤ F w) :
    ∃ T : Finset Record, T.card ≤ 21 ∧ (∀ f ∈ T, Good F m M f) ∧
      ∀ x, Hit z x → ChartSet i b x → ∃ f ∈ T, Hit (proj f) x := by
  obtain ⟨N,hN,hr,hlo,hhi⟩ := scale_choice G ht hcap
  obtain ⟨T,hcard,hshadow,hcover⟩ := round_cut hN hz
  refine ⟨T,hcard,?_,hcover⟩
  intro f hf
  choose y hy hs using hshadow f hf
  refine ⟨⟨normal i b,normal_unit i b,?_⟩,?_,snapped_cost G href hN hhi hy hs,
    snapped_margin G ht hN hlo (subpatch_margin G href w hw hh hy) hs⟩
  · intro j
    obtain ⟨u,v,he⟩ := (hs j).1
    change ⟪normal i b,coordOf (f j)⟫_ℝ = _
    rw [← he,normal_chart]
  · intro j
    apply (Finsler.Geometry.Cube.radius (f j).pos (f j).face (f j).j).trans
    rw [(hs j).2.1,show 17 * Real.sqrt 3 * (M / m) = Real.sqrt 3 * (17 * (M / m)) by ring]
    exact mul_le_mul_of_nonneg_left hr (Real.sqrt_nonneg _)

end
end Finsler.StencilCount.Snap
