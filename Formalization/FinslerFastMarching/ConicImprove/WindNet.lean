import ConicImprove.WindSlab

/-!
# A complete instance of the original measurable-control theorem

Physical-pair nets exist for every positive tolerance, uniformly over
progress. We first sample the *whole* graph at progress one (where the
variation of the fee is largest). This compactness argument has no sharp
cardinality claim. It is conceptually separate from lifted tilts, which
do not require physical-pair nets.
-/

noncomputable section
namespace Conic.Wind
open MeasureTheory Set Clock
variable {Q : Type} {m : Mesh} {J n : ℕ} {g : E → ℝ}

def Net (η : ℝ) (rep : Q → A) : Prop :=
  ∀ a : A, ∃ q, ‖(rep q).val - a.val‖ + |fee 1 (rep q) - fee 1 a| ≤ η

private def fromGraph (z : E × ℝ) : A :=
  if h : ‖z.1‖ ≤ 1 then ⟨z.1,h⟩ else origin

private theorem fromGraph_pair (a : A) : fromGraph (a.val, fee 1 a) = a := by
  simp only [fromGraph, dif_pos a.2]

/-- A common finite net for all layers and all transverse sites. -/
theorem net_exists {η : ℝ} (hη : 0 < η) :
    ∃ f : Finset A, f.Nonempty ∧ Net η (fun q : ↥f => q.val) := by
  classical
  obtain ⟨t, ht, hf, hcover⟩ := (cap_graph_compact 1).finite_cover_balls
    (show 0 < η/2 by positivity)
  let f := (hf.image fromGraph).toFinset
  have hn : Net η (fun q : ↥f => q.val) := by
    intro a
    obtain ⟨z, hz⟩ := mem_iUnion.mp (hcover (mem_range_self a))
    obtain ⟨hz', hc⟩ := mem_iUnion.mp hz
    obtain ⟨b, rfl⟩ := ht hz'
    have hb : b ∈ f := by
      apply (hf.image fromGraph).mem_toFinset.mpr
      exact ⟨_, hz', fromGraph_pair b⟩
    refine ⟨⟨b,hb⟩, ?_⟩
    rw [Metric.mem_ball, dist_comm, dist_eq_norm, Prod.norm_def, Prod.fst_sub,
      Prod.snd_sub, Real.norm_eq_abs] at hc
    change ‖b.val - a.val‖ + |fee 1 b - fee 1 a| ≤ η
    linarith only [(max_lt_iff.mp hc).1, (max_lt_iff.mp hc).2]
  obtain ⟨q, _⟩ := hn origin
  exact ⟨f, ⟨q.val, q.2⟩, hn⟩

theorem fee_diff {s : ℝ} (hs : s ∈ Icc (0:ℝ) 1) (a b : A) :
    |fee s a - fee s b| ≤ |fee 1 a - fee 1 b| := by
  unfold fee
  rw [← mul_sub, ← mul_sub, abs_mul, abs_mul, abs_of_nonneg (by linarith [hs.1] : 0 ≤ 1+s),
    abs_of_nonneg (by norm_num : (0:ℝ) ≤ 1+1)]
  exact mul_le_mul_of_nonneg_right (by linarith [hs.2]) (abs_nonneg _)

theorem discretization (hs : Setup m g J) {rep : Q → A} (hnet : Net m.η rep) :
    (slab m g (fun _ _ => rep)).Discretization J m := by
  have h := geometry m g (fun _ _ => rep) J
  refine ⟨?_, h.triangle, h.bias, h.retract⟩
  intro l hl _ a
  obtain ⟨q, hq⟩ := hnet a
  exact ⟨q, (add_le_add le_rfl (fee_diff (entry_range hs.horizon hl).1 (rep q) a)).trans hq⟩

/-- Specialization of `Global.conic_error` with concrete dynamics, no
assumed control approximation, and the **strict** cone in the infimum. -/
theorem net_error [Fintype Q] [Nonempty Q] (hs : Setup m g J)
    {rep : Q → A} (hnet : Net m.η rep) (small : 2*m.L*m.τ ≤ 1)
    (hn : n ≤ J) (i : I) :
    |((slab m g (fun _ _ => rep)).scheme m).sweep n i -
      law.value id g allow (1 - n*m.τ) 1 (site m i)| ≤ m.prefactor 1 * m.rate :=
  Global.conic_error (calendar m g (fun _ _ => rep) J)
    (integrated hs (fun _ _ => rep)) Function.injective_id (discretization hs hnet)
    (inward m g (fun _ _ => rep) J hs.horizon) small hs.horizon n hn i

/-- Every positive physical-pair tolerance admits a finite action
sweep satisfying the grid-independent error theorem at *all* nodes. -/
theorem finite_sweep (hs : Setup m g J) (hη : 0 < m.η) (small : 2*m.L*m.τ ≤ 1) :
    ∃ f : Finset A, ∃ _ : Nonempty (↥f), ∀ n ≤ J, ∀ i : I,
      |((slab m g (fun _ _ (q : ↥f) => q.val)).scheme m).sweep n i -
        law.value id g allow (1 - n*m.τ) 1 (site m i)| ≤ m.prefactor 1 * m.rate := by
  obtain ⟨f, hf, hn⟩ := net_exists hη
  letI : Nonempty (↥f) := ⟨⟨hf.choose, hf.choose_spec⟩⟩
  exact ⟨f, inferInstance, fun _ h i => net_error hs hn small h i⟩

/-- Strict/relaxed equality at arbitrary initial locations, not only
at grid nodes; the actual physical-pair net plays no role. -/
theorem strict_relaxed (hs : Setup m g J) (small : 2*m.L*m.τ ≤ 1)
    (hn : n ≤ J) (x : E) :
    law.value id g allow (1-n*m.τ) 1 x = law.value id g (fun _ => True) (1-n*m.τ) 1 x := by
  let r : ℕ → I → Unit → A := fun _ _ _ => origin
  have H := calendar m g r J
  have h := integrated hs r
  have hi := inward m g r J hs.horizon
  have all : (slab m g r).Inward (arcs m) J m (valid (fun _ : A => True)) := by
    refine ⟨hi.fieldLip, ?_⟩
    intro c ε _ _
    refine ⟨⟨c, fun _ => trivial⟩, fun _ _ t _ => ⟨c.val t, ?_, ?_⟩⟩
    · dsimp [arcs]
      rw [← add_smul, sub_add_cancel, one_smul]
    · dsimp [arcs]
      exact le_of_eq (by ring)
  letI : Nonempty (Subtype (valid (fun _ : A => True))) :=
    ⟨⟨⟨fun _ => origin, measurable_const⟩, fun _ => trivial⟩⟩
  exact (Global.continuum_value H h Function.injective_id hi small hn x).trans
    ((Global.value_eq H h allow hn x).trans ((h.strict_eq hi small n hn x).trans
      ((h.strict_eq all small n hn x).symm.trans ((Global.value_eq H h _ hn x).symm.trans
        (Global.continuum_value H h Function.injective_id all small hn x).symm))))

end Conic.Wind
