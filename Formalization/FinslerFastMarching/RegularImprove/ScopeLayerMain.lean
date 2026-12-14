import RegularImprove.ScopeLayerSolve
import RegularImprove.ScopeLayerValue
import RegularImprove.ExecuteWork

/-!
# A fully executable, sharp discontinuous test family

The field is s(x) F₀(v) with the interface x₀=1/2. The upstream and
downstream slownesses are a ≥ b > 0. This is not a claim about arbitrary
interfaces, refraction angles, or prescribed data. The calibration uses
a planar target and an expensive lateral trace. In particular this is
not obtained by inserting L = 0 in a theorem requiring spatial regularity.

For n³ interior locations and h=1/(n+1), the output is exact at every
interior site for odd n. For even n ≥ 2, the *maximum* absolute error
over the active sites is exactly 2(a−b)h. Thus misalignment contributes
a real first-order error, even with exact arithmetic. The count is of
readiness probes, not total machine instructions or bit operations.
-/
noncomputable section
namespace Finsler.Regular.Layer.Medium
open Finsler.Execute Finsler.Execute.Octants Finsler.Execute.Cube Finsler.RegularError

variable (S : Medium) {n : ℕ}

/-- Both the density and the terminal data are sampled from the actual
physical problem, not from the effective-plane profile. -/
theorem sampled_physics (i : Site n) :
    (∀ v : E, S.F (point i) ((step n:ℝ) • v) = (S.data n).gaugeCost i v) ∧
    (S.boundary n i:ℝ) = S.fee (point i) := by
  constructor
  · intro v
    rw [F,slowness,← S.slow_eq,fare_hom _ (step_real n).le,fare,mul_add,mul_add,
      Finset.mul_sum,Finset.mul_sum]
    simp only [gaugeCost,data,height,Rat.cast_mul,Rat.cast_ofNat,
      Bool.false_eq_true,if_false,if_true,Rat.cast_one,axisCost]
    congr 1
    · ring
    · apply Finset.sum_congr rfl
      intro j _
      ring
  · rw [boundary,fee]
    push_cast
    rfl

theorem error_formula {i : Site n} (hi : i ∈ active n) :
    ((S.solve n).2 i:ℝ) - S.pathValue (point i) =
      4 * ((S.a:ℝ)-S.b) * (max (plane n - point i 0) 0 - max (1/2 - point i 0) 0) := by
  rw [S.solve_formula hi,S.pathValue_eq ((inside_iff i).mp hi),profile,profile]
  ring

theorem error {i : Site n} (hi : i ∈ active n) :
    0 ≤ ((S.solve n).2 i:ℝ) - S.pathValue (point i) ∧
    ((S.solve n).2 i:ℝ) - S.pathValue (point i) ≤ 2 * ((S.a:ℝ) - S.b) * step n := by
  rw [S.error_formula hi]
  have h := (plane_bounds n)
  have l : max (1/2 - point i 0) 0 ≤ max (plane n - point i 0) 0 :=
    max_le_max (sub_le_sub_right h.1 _) le_rfl
  have u : max (plane n - point i 0) 0 ≤ max (1/2 - point i 0) 0 + (step n:ℝ)/2 := by
    apply max_le
    · linarith only [h.2.1,(le_max_left (1/2 - point i 0) 0)]
    · exact add_nonneg (le_max_right _ _) (half_pos (step_real n)).le
  have hn := sub_nonneg.mpr S.order_real
  exact ⟨mul_nonneg (mul_nonneg (by norm_num) hn) (sub_nonneg.mpr l),by
    linarith only [mul_le_mul_of_nonneg_left u hn]⟩

theorem exact_aligned {k : ℕ} {i : Site (2*k+1)} (hi : i ∈ active (2*k+1)) :
    ((S.solve _).2 i:ℝ) = S.pathValue (point i) := by
  rw [S.solve_formula hi,S.pathValue_eq ((inside_iff i).mp hi),aligned]

theorem off_plane (k : ℕ) : plane (2*k) = 1/2 + (step (2*k):ℝ)/2 := by
  have h : 2 * ((((2*k)+2)/2 : ℕ) : ℝ) = ((2*k:ℕ) : ℝ)+2 := by
    exact_mod_cast (by omega : 2 * (((2*k)+2)/2) = 2*k+2)
  unfold plane
  linarith only [congrArg (fun x => x * (step (2*k):ℝ)) h,span (2*k)]

theorem sharp (k : ℕ) (hk : 0 < k) :
    IsGreatest {e : ℝ | ∃ i ∈ active (2*k),
      |((S.solve (2*k)).2 i:ℝ) - S.pathValue (point i)| = e}
      (2 * ((S.a:ℝ)-S.b) * step (2*k)) := by
  constructor
  · let i : Site (2*k) := fun _ => ⟨1, by omega⟩
    have hi : i ∈ active (2*k) := (active_iff i).mpr fun _ => ⟨by simp [i],by simp [i];omega⟩
    have hx : point i 0 ≤ 1/2 := by
      have h : 2 ≤ (↑(2*k:ℕ):ℝ)+1 := by exact_mod_cast (by omega : 2 ≤ 2*k+1)
      have he : point i 0 = (step (2*k):ℝ) := by simp [i,point]
      rw [he]
      linarith only [mul_le_mul_of_nonneg_right h (step_real (2*k)).le,span (2*k)]
    refine ⟨i,hi,?_⟩
    rw [abs_of_nonneg (S.error hi).1,S.error_formula hi,
      max_eq_left (sub_nonneg.mpr (hx.trans (plane_bounds _).1)),
      max_eq_left (sub_nonneg.mpr hx),off_plane]
    ring
  · rintro _ ⟨i,hi,rfl⟩
    rw [abs_of_nonneg (S.error hi).1]
    exact (S.error hi).2

/-- A single finite run, all real barycentric competitors, and the
infimum of piecewise-C¹ trajectories on the same physical cube. -/
theorem transmission_3d (n : ℕ) :
    let R := (S.data n).report (S.boundary n)
    R.result = S.solve n ∧ R.probes = 28 * n^3 * (n^3+1) ∧ R.amounts ≤ R.probes ∧
    (S.solve n).1.Nodup ∧ (S.solve n).1.toFinset = (active n).toFinset ∧
    (S.solve n).1.length = n^3 ∧
    (∀ u, (S.data n).table.SolvesReal (Table.lift (S.boundary n)) u ↔
      u = Table.lift (S.solve n).2) ∧
    ∀ i ∈ active n, 0 ≤ ((S.solve n).2 i:ℝ) - S.pathValue (point i) ∧
      ((S.solve n).2 i:ℝ) - S.pathValue (point i) ≤ 2 * ((S.a:ℝ)-S.b) * step n := by
  have hd : (active n).Nodup := List.nodup_dedup _
  have hl : (S.data n).interior.length = n^3 :=
    (List.toFinset_card_of_nodup hd).symm.trans (node_count n)
  obtain ⟨he,hp,ha⟩ := (S.data n).report_spec (S.layout n).proper hd (S.boundary n)
  rw [hl] at hp
  obtain ⟨nd,eq,len⟩ := (S.data n).table.write_once (S.layout n).proper (S.boundary n)
  exact ⟨he,hp,ha,nd,eq,len.trans (node_count n),
    (S.data n).table.solve_real (S.layout n).proper (S.boundary n),fun _ hi => S.error hi⟩

end Finsler.Regular.Layer.Medium
end
