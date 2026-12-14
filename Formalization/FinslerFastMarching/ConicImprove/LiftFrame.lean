import ConicImprove.LiftGrid
import Mathlib.Analysis.InnerProductSpace.Dual

/-!
# Locally varying transverse frames

The node's two-dimensional tangent plane may rotate in an arbitrary
ambient Hilbert space. No globally continuous frame is required. The
finite list is sampled in a different local isometry at each node.
A bounded tilt in the ambient Bellman comparison pulls back to a tilt
of no larger norm in that plane. This makes the action exponent depend
on the intrinsic, not the embedding, dimension.
-/

noncomputable section
namespace Conic.Lift.Frame
open scoped InnerProductSpace
open MeasureTheory Clock
variable {E I Y A C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k J : ℕ} {D : Slab E Y I A C (Index k)} {m : Mesh} {B δ V T : ℝ}

abbrev Chart (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] := Plane →ₗᵢ[ℝ] E

/-- Pull back an ambient comparison slope to the two-dimensional plane. -/
def pull (L : Chart E) (p : E) : Plane :=
  (InnerProductSpace.toDual ℝ Plane).symm ((innerSL ℝ p).comp L.toContinuousLinearMap)

theorem pairing (L : Chart E) (p : E) (u : Plane) : ⟪pull L p,u⟫_ℝ = ⟪p,L u⟫_ℝ := by
  rw [pull,InnerProductSpace.toDual_symm_apply]
  rfl

theorem nonexpansive (L : Chart E) (p : E) : ‖pull L p‖ ≤ ‖p‖ := by
  rcases eq_or_lt_of_le (norm_nonneg (pull L p)) with hz | hp
  · exact hz.ge.trans (norm_nonneg _)
  apply (mul_le_mul_iff_of_pos_right hp).mp
  rw [← sq, ← real_inner_self_eq_norm_sq, pairing]
  simpa only [L.norm_map] using (abs_le.mp (abs_real_inner_le_norm p (L (pull L p)))).2

theorem score_map (L : Chart E) (B : ℝ) (p v : Plane) (c : ℝ) :
    score B (L p) (L v) c = score B p v c := by
  rw [score, L.norm_map, L.inner_map_map]
  rfl

/-- Local support oracle at each layer and node. The sample is pushed
into the appropriate tangent plane, not a single ambient direction. -/
def LocalOracle (D : Slab E Y I A C (Index k)) (J : ℕ) (B δ V : ℝ)
    (F : ℕ → I → Chart E) : Prop :=
  ∀ n < J, ∀ i q a,
    let tilt := F n i (grid k (B+2*B*V) q)
    score B tilt (D.b n (D.node i) (D.represented n i q))
      (D.ell n (D.node i) (D.represented n i q)) ≤
      score B tilt (D.b n (D.node i) a) (D.ell n (D.node i) a) + δ

/-- Exact support lists exist for every compact nonempty physical
graph. The proof is not an algorithm for evaluating an arbitrary oracle. -/
theorem local_list [Nonempty A] {f : ℕ → I → A → E × ℝ}
    (h : ∀ n < J, ∀ i, IsCompact (Set.range (f n i)))
    (B V : ℝ) (k : ℕ) (F : ℕ → I → Chart E) :
    ∃ rep : ℕ → I → Index k → A, ∀ n < J, ∀ i q a,
      let tilt := F n i (grid k (B+2*B*V) q)
      score B tilt (f n i (rep n i q)).1 (f n i (rep n i q)).2 ≤
      score B tilt (f n i a).1 (f n i a).2 := by
  classical
  let p := fun n i q => F n i (grid k (B+2*B*V) q)
  let rep := fun (n : ℕ) (i : I) (q : Index k) =>
    if hn : n < J then Classical.choose (score_min (h n hn i) B (p n i q))
    else Classical.arbitrary A
  refine ⟨rep, ?_⟩
  intro n hn i q a
  simp only [rep, dif_pos hn]
  exact Classical.choose_spec (score_min (h n hn i) B (p n i q)) a

theorem covers {F : ℕ → I → Chart E} (hk : 0 < k) (hB : 0 < B) (hV : 0 ≤ V)
    (tangent : ∀ n < J, ∀ i a, D.b n (D.node i) a ∈ Set.range (F n i))
    (speed : ∀ n < J, ∀ i a, ‖D.b n (D.node i) a‖ ≤ V)
    (oracle : LocalOracle D J B δ V F)
    (acc : (((B+2*B*V)/k)/2)^2 ≤ B*(m.η-δ)) : Covers D J m B := by
  intro n hn i a p hp
  let L := F n i
  obtain ⟨v,hv⟩ := tangent n hn i a
  change L v = _ at hv
  have hvel : ‖v‖ ≤ V := by rw [← L.norm_map v,hv]; exact speed n hn i a
  have h : ‖pull L p - (2*B) • v‖ ≤ B+2*B*V := by
    apply (norm_sub_le _ _).trans
    rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg (by positivity : 0 ≤ 2*B)]
    exact add_le_add ((nonexpansive L p).trans hp)
      (mul_le_mul_of_nonneg_left hvel (by positivity))
  obtain ⟨q,hq⟩ := grid_cover hk (by positivity : 0 < B+2*B*V) _ h
  obtain ⟨w,hw⟩ := tangent n hn i (D.represented n i q)
  change L w = _ at hw
  have ho := oracle n hn i q a
  dsimp only at ho
  rw [← hw,← hv,score_map,score_map] at ho
  have hs := support hB (hq.trans (by linarith only [acc] :
    2*((B+2*B*V)/k/2)^2 ≤ 2*B*(m.η-δ))) ho
  refine ⟨q,?_⟩
  dsimp only
  rw [← hw, ← hv, ← map_sub, L.norm_map, ← pairing]
  exact hs

/-- Intrinsic-dimensional support list with a fully grid-independent
continuum reference. Geometric stencil construction and the support
oracle remain separately costed. -/
theorem conic_error [MeasurableSpace A] [CompleteSpace E] {allow : A → Prop}
    {D' : Slab E Y I A (Segment A) (Index k)} {P : Arcs E Y A (Segment A) UnitTime}
    {L : Law E Y A} {V' : ℝ} {F : ℕ → I → Chart E}
    [Nonempty (Segment A)] [Nonempty (Subtype (valid allow))]
    (H : Global.Calendar D' P L J m T) (h : D'.Integrated P volume J m V')
    (inj : Function.Injective D'.coord) (hd : Geometry D' J m)
    (hB : budget m T ≤ B) (hk : 0 < k) (hV : 0 ≤ V)
    (tangent : ∀ n < J, ∀ i a, D'.b n (D'.node i) a ∈ Set.range (F n i))
    (speed : ∀ n < J, ∀ i a, ‖D'.b n (D'.node i) a‖ ≤ V)
    (oracle : LocalOracle D' J B δ V F)
    (acc : (((B+2*B*V)/k)/2)^2 ≤ B*(m.η-δ))
    (hi : D'.Inward P J m (valid allow))
    (small : 2*m.L*m.τ ≤ 1) (hT : (J:ℝ)*m.τ = T)
    (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D'.scheme m).sweep n i -
      L.value D'.coord D'.exact.terminal allow (T - n*m.τ) T (D'.node i)| ≤
      m.prefactor T * (m.rate + m.τ) :=
  Lift.conic_error H h inj hd
    (covers hk ((budget_pos m T).trans_le hB) hV tangent speed oracle acc) hB hi small hT n hn i

end Conic.Lift.Frame
