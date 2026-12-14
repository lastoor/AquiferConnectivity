import Completion.Support

/-!
# An obstruction to an unrestricted conic theorem

For the flat critical Kropina example we prove the exact distance and
reachability statements for nonempty polygonal paths. This already gives
a value function on the forward half-space that is unbounded in every
neighborhood of the source. No statement about ODE existence is needed.
-/

namespace Finsler.Completion.Kropina
open scoped InnerProductSpace
noncomputable section

/-- These are the first two orthonormal axes in Euclidean three-space. -/
def e : E := EuclideanSpace.single 0 1
def f : E := EuclideanSpace.single 1 1

theorem norm_e : ‖e‖ = 1 := by simp [e]
theorem norm_f : ‖f‖ = 1 := by simp [f]
theorem orthogonal : ⟪e,f⟫_ℝ = 0 := by
  simp [e, f, EuclideanSpace.inner_single_left, EuclideanSpace.single_apply]

/-- This expression is used only on the positive cone. -/
def cost (v : E) : ℝ := ‖v‖^2 / (2 * ⟪e,v⟫_ℝ)

/-- A finite nonempty concatenation of straight admissible segments.
The index carries total displacement and total cost. -/
inductive Travel : E → ℝ → Prop
| segment (v : E) (hv : 0 < ⟪e,v⟫_ℝ) : Travel v (cost v)
| join {v w : E} {c d : ℝ} : Travel v c → Travel w d → Travel (v+w) (c+d)

private theorem scalar_triangle {a b r s d : ℝ} (ha : 0 < a) (hb : 0 < b)
    (h : 0 ≤ (b*r)^2 - 2*(b*(a*d)) + (a*s)^2) :
    (r^2 + 2*d + s^2) / (2*(a+b)) ≤ r^2/(2*a) + s^2/(2*b) := by
  have hab := add_pos ha hb
  rw [div_add_div _ _ (by positivity : (2*a) ≠ 0) (by positivity : (2*b) ≠ 0)]
  rw [div_le_div_iff₀ (by positivity : 0 < 2*(a+b)) (by positivity : 0 < 2*a*(2*b))]
  linarith only [h]

theorem triangle {v w : E} (hv : 0 < ⟪e,v⟫_ℝ) (hw : 0 < ⟪e,w⟫_ℝ) :
    cost (v+w) ≤ cost v + cost w := by
  have h := sq_nonneg ‖⟪e,w⟫_ℝ • v - ⟪e,v⟫_ℝ • w‖
  rw [norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right,
    norm_smul, norm_smul, Real.norm_of_nonneg hw.le, Real.norm_of_nonneg hv.le] at h
  unfold cost
  rw [norm_add_sq_real, inner_add_right]
  exact scalar_triangle hv hw h

/-- All admissible polygonal trajectories move forward; a straight
segment to the same endpoint is never more expensive. -/
theorem Travel.lower {v : E} {c : ℝ} (t : Travel v c) :
    0 < ⟪e,v⟫_ℝ ∧ cost v ≤ c := by
  induction t with
  | segment _ hv => exact ⟨hv,le_rfl⟩
  | join _ _ ih jh =>
    rw [inner_add_right]
    exact ⟨add_pos ih.1 jh.1, (triangle ih.1 jh.1).trans (add_le_add ih.2 jh.2)⟩

theorem upstream_unreachable {v : E} (hv : ⟪e,v⟫_ℝ ≤ 0) : ¬ ∃ c, Travel v c := by
  rintro ⟨_,h⟩
  exact (not_lt_of_ge hv) h.lower.1

theorem distance_formula {v : E} (hv : 0 < ⟪e,v⟫_ℝ) :
    IsLeast {c | Travel v c} (‖v‖^2 / (2 * ⟪e,v⟫_ℝ)) :=
  ⟨Travel.segment v hv, fun _ h => Travel.lower h |>.2⟩

def probe (t : ℝ) : E := t^3 • e + t • f

theorem probe_progress (t : ℝ) : ⟪e,probe t⟫_ℝ = t^3 := by
  rw [probe, inner_add_right, real_inner_smul_right, real_inner_smul_right,
    real_inner_self_eq_norm_sq, norm_e, orthogonal]
  ring

theorem probe_sq {t : ℝ} (ht : 0 < t) : ‖probe t‖^2 = t^6 + t^2 := by
  rw [probe, norm_add_sq_real, real_inner_smul_left, real_inner_smul_right,
    orthogonal, norm_smul, norm_smul, Real.norm_of_nonneg (pow_nonneg ht.le 3),
    Real.norm_of_nonneg ht.le, norm_e, norm_f]
  ring

/-- Even limiting to reachable targets, arbitrarily close points
can require arbitrarily large finite time. -/
theorem unbounded_near_source {r M : ℝ} (hr : 0 < r) (hm : 0 < M) :
    ∃ v : E, ‖v‖ < r ∧ 0 < ⟪e,v⟫_ℝ ∧ ∃ c, IsLeast {s | Travel v s} c ∧ M < c := by
  have hpos : 0 < min 1 (min (r/2) (1/(2*M))) := by positivity
  obtain ⟨t,ht,hl⟩ := exists_between hpos
  obtain ⟨ht1,hsmall⟩ := lt_min_iff.mp hl
  obtain ⟨htr,htm⟩ := lt_min_iff.mp hsmall
  have hp : 0 < ⟪e,probe t⟫_ℝ := by rw [probe_progress]; exact pow_pos ht _
  refine ⟨probe t, ?_, hp, _, distance_formula hp, ?_⟩
  · apply lt_of_le_of_lt (norm_add_le (t^3 • e) (t • f))
    rw [norm_smul, norm_smul, Real.norm_of_nonneg (pow_nonneg ht.le 3),
      Real.norm_of_nonneg ht.le, norm_e, norm_f]
    have h1 : t^3 ≤ t := by
      have h2 := mul_le_mul_of_nonneg_left ht1.le ht.le
      linarith only [mul_le_mul_of_nonneg_left h2 ht.le,h2]
    linarith only [h1,htr]
  · rw [probe_progress, probe_sq ht, lt_div_iff₀ (by positivity : 0 < 2*t^3)]
    have h1 := (lt_div_iff₀ (by positivity : 0 < 2*M)).mp htm
    linarith only [mul_lt_mul_of_pos_right h1 (pow_pos ht 2), pow_nonneg ht.le 6]

end
end Finsler.Completion.Kropina
