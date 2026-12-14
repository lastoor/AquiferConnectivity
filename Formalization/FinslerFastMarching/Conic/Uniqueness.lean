import Conic.Trajectory

/-!
# A short-interval uniqueness argument for integral trajectories

Applied to the difference of two admissible curves with the same
measurable input. This avoids assuming that a particular solution map
is the only physically available one.
-/

noncomputable section
namespace Conic.Clock
open MeasureTheory Set

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {s T a b : ℝ} {f g : ℝ → E}

theorem integral_ico (f : ℝ → E) (hab : a ≤ b) :
    (∫ t in a..b, f t) = ∫ t in Ico a b, f t := by
  rw [intervalIntegral.integral_of_le hab, integral_Ioc_eq_integral_Ioo,
    integral_Ico_eq_integral_Ioo]

theorem integral_ext (hab : a ≤ b) (he : EqOn f g (Ico a b)) :
    (∫ r in a..b, f r) = ∫ r in a..b, g r := by
  rw [integral_ico f hab, integral_ico g hab]
  exact setIntegral_congr_fun measurableSet_Ico he

theorem integral_bound (hab : a ≤ b) {B : ℝ} (h : ∀ r ∈ Ico a b, ‖f r‖ ≤ B) :
    ‖∫ r in a..b, f r‖ ≤ B * (b-a) := by
  rw [integral_ico f hab, ← Real.volume_real_Ico_of_le hab]
  exact norm_setIntegral_le_of_norm_le_const measure_Ico_lt_top h

omit [NormedSpace ℝ E] in
theorem integrable_sub {u v : ℝ} (hf : IntervalIntegrable f volume s T)
    (hu : s ≤ u) (hm : u ≤ v) (hv : v ≤ T) : IntervalIntegrable f volume u v := by
  apply hf.mono_set
  rw [uIcc_of_le hm, uIcc_of_le (hu.trans (hm.trans hv))]
  exact Icc_subset_Icc hu hv

/-- If the drift difference is bounded by L times the displacement,
and the displacement itself is the integral of that difference, it is
identically zero. The finite interval is covered by equal short cells. -/
theorem integral_unique (n : ℕ) {τ L B : ℝ} (ht : 0 < τ) (hT : start s τ n = T)
    (hL : 0 ≤ L) (small : 2 * L * τ ≤ 1) (hB : 0 ≤ B)
    (hf : IntervalIntegrable f volume s T)
    (bounded : ∀ r ∈ Ico s T, ‖f r‖ ≤ B)
    (d : ℝ → ℝ) (eq : ∀ r ∈ Ico s T, d r = ‖∫ z in s..r, f z‖)
    (lip : ∀ r ∈ Ico s T, ‖f r‖ ≤ L * d r) :
    ∀ r ∈ Ico s T, d r = 0 := by
  have a₀ : ∀ k, s ≤ start s τ k := fun k =>
    le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg k) ht.le)
  have a₁ : ∀ k ≤ n, start s τ k ≤ T := by
    intro k hk
    rw [← hT]
    exact add_le_add_left (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hk) ht.le) s
  have uniq : ∀ k ≤ n, ∀ r ∈ Ico s (start s τ k), d r = 0 := by
    intro k hk
    induction k with
    | zero => simp [start]
    | succ k ih =>
      have prior := ih (Nat.le_of_succ_le hk)
      let u := start s τ k
      let v := start s τ (k+1)
      have su : s ≤ u := a₀ k
      have vu : v = τ + u := start_succ _ _ _
      have uv : u < v := by rw [vu]; exact lt_add_of_pos_left u ht
      have vT : v ≤ T := a₁ _ hk
      have inside : Ico u v ⊆ Ico s T := Ico_subset_Ico su vT
      have earlier : (∫ z in s..u, f z) = 0 := by
        rw [← intervalIntegral.integral_zero (a := s) (b := u) (μ := volume) (E := E)]
        apply integral_ext su
        intro r hr
        have e := lip r (Ico_subset_Ico_right (uv.le.trans vT) hr)
        rw [prior r hr, mul_zero] at e
        exact norm_le_zero_iff.mp e
      have short : ∀ r ∈ Ico u v, d r = ‖∫ z in u..r, f z‖ := by
        intro r hr
        rw [eq r (inside hr)]
        have h₁ := integrable_sub hf le_rfl su (uv.le.trans vT)
        have h₂ := integrable_sub hf su hr.1 (hr.2.le.trans vT)
        rw [← intervalIntegral.integral_add_adjacent_intervals h₁ h₂, earlier, zero_add]
      let M := sSup (d '' Ico u v)
      have bdd : BddAbove (d '' Ico u v) := by
        refine ⟨B * τ, ?_⟩
        rintro _ ⟨r, hr, rfl⟩
        rw [short r hr]
        refine (integral_bound hr.1 (fun z hz =>
          bounded z (inside (Ico_subset_Ico_right hr.2.le hz)))).trans ?_
        exact mul_le_mul_of_nonneg_left (by linarith only [hr.2, vu]) hB
      have sup_le : ∀ r ∈ Ico u v, d r ≤ M := fun r hr => le_csSup bdd ⟨r, hr, rfl⟩
      have nn : 0 ≤ M := by
        have hu : u ∈ Ico u v := ⟨le_rfl, uv⟩
        have hu' := sup_le u hu
        rw [short u hu] at hu'
        exact (norm_nonneg _).trans hu'
      have fix : M ≤ (L * M) * τ := by
        apply csSup_le (image_nonempty.mpr (nonempty_Ico.mpr uv))
        rintro _ ⟨r, hr, rfl⟩
        rw [short r hr]
        calc
          _ ≤ (L * M) * (r - u) := by
            apply integral_bound hr.1
            intro z hz
            have hz' := Ico_subset_Ico_right hr.2.le hz
            exact (lip z (inside hz')).trans (mul_le_mul_of_nonneg_left (sup_le z hz') hL)
          _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith only [hr.2, vu]) (mul_nonneg hL nn)
      have mz : M ≤ 0 := by linarith only [fix, mul_le_mul_of_nonneg_right small nn]
      intro r hr
      by_cases hu : r < u
      · exact prior r ⟨hr.1, hu⟩
      · have hh : r ∈ Ico u v := ⟨not_lt.mp hu, hr.2⟩
        exact le_antisymm ((sup_le r hh).trans mz) ((short r hh).symm ▸ norm_nonneg _)
  simpa only [hT] using uniq n le_rfl

end Conic.Clock
