import StencilCount.Sectors

/-! # An actual finite interval cover at the requested scale -/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

def width (j : ℕ) : ℝ := 1 / 2^j

def intervals (g : ℝ → ℝ) (d : ℝ) (J : ℕ) : Finset (ℕ × ℕ) :=
  ({(0,0)} ∪ (Finset.range J).biUnion (fun j => (failures g d j).biUnion
    (fun i => {(j+1,2*i), (j+1,2*i+1)}))).filter
    (fun a => 2*width a.1 ≤ 1/32 ∧ defect g (center (width a.1) a.2) (width a.1) ≤ d/128)

lemma interval_size {g p : ℝ → ℝ} (hp : Slopes g p) {d : ℝ}
    (hd : 0 < d) (hd1 : d ≤ 1) (J : ℕ) :
    ((intervals g d J).card : ℝ) ≤ 50181 * Real.sqrt (1/d) := by
  have h : (intervals g d J).card ≤ 1 + 2 * ∑ j ∈ Finset.range J, (failures g d j).card := by
    unfold intervals
    apply (Finset.card_filter_le _ _).trans
    apply (Finset.card_union_le _ _).trans
    rw [Finset.card_singleton, Finset.mul_sum]
    apply Nat.add_le_add_left
    apply Finset.card_biUnion_le.trans
    apply Finset.sum_le_sum
    intro j _
    apply Finset.card_biUnion_le.trans
    calc
      _ ≤ ∑ _i ∈ failures g d j, (2:ℕ) := by
        apply Finset.sum_le_sum
        intro i _
        exact (Finset.card_insert_le _ _).trans (by simp)
      _ = _ := by simp [mul_comm]
  have h' : ((intervals g d J).card : ℝ) ≤
      1 + 2 * ((∑ j ∈ Finset.range J, (failures g d j).card : ℕ) : ℝ) := by
    exact_mod_cast h
  have hx : 1 ≤ Real.sqrt (1/d) := by
    apply (Real.le_sqrt (by norm_num) (by positivity)).mpr
    rw [le_div_iff₀ hd]
    linarith
  linarith only [hx,h',angular_count hp hd hd1 J]

theorem interval_coverage {g p : ℝ → ℝ} (hp : Slopes g p)
    {d : ℝ} (hd : 0 < d) (hd1 : d ≤ 1) {J : ℕ} (hJ : 12544/d < (2:ℝ)^J)
    {t : ℝ} (ht : |t| ≤ 1) :
    ∃ a ∈ intervals g d J, |t - center (width a.1) a.2| ≤ width a.1 := by
  let S : Finset (ℕ × ℕ) := {(0,0)} ∪ (Finset.range J).biUnion
    (fun j => (failures g d j).biUnion (fun i => {(j+1,2*i), (j+1,2*i+1)}))
  by_contra! bad
  have hf (j i : ℕ) (hi : i < 2^j) (hm : (j,i) ∈ S)
      (hx : |t - center (width j) i| ≤ width j) : i ∈ failures g d j := by
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_range.mpr hi, ?_⟩
    by_contra! ng
    exact not_lt_of_ge hx (bad (j,i) (Finset.mem_filter.mpr ⟨hm,ng⟩))
  have step (j : ℕ) (hj : j ≤ J) :
      ∃ i : ℕ, i < 2^j ∧ (j,i) ∈ S ∧ |t - center (width j) i| ≤ width j := by
    induction j with
    | zero =>
      refine ⟨0,by simp,Finset.mem_union_left _ (Finset.mem_singleton_self _),?_⟩
      simpa [center,width]
    | succ j ih =>
      obtain ⟨i,hi,hm,hx⟩ := ih (by omega)
      have hf' := hf j i hi hm hx
      have mem (k : ℕ) (hk : k = 2*i ∨ k = 2*i+1) : (j+1,k) ∈ S := by
        exact Finset.mem_union_right _ (Finset.mem_biUnion.mpr
          ⟨j, Finset.mem_range.mpr hj, Finset.mem_biUnion.mpr
            ⟨i, hf', by simpa using hk⟩⟩)
      have hw : width (j+1) = width j / 2 := by
        unfold width
        rw [pow_succ, ← div_div]
      have hlr := abs_le.mp hx
      rcases le_total t (center (width j) i) with h | h
      · refine ⟨2*i, by rw [pow_succ]; omega, mem _ (Or.inl rfl), ?_⟩
        rw [hw, show center (width j / 2) (2*i) = center (width j) i - width j / 2 by
          unfold center; push_cast; ring]
        exact abs_le.mpr ⟨by linarith, by linarith⟩
      · refine ⟨2*i+1, by rw [pow_succ]; omega, mem _ (Or.inr rfl), ?_⟩
        rw [hw, show center (width j / 2) (2*i+1) = center (width j) i + width j / 2 by
          unfold center; push_cast; ring]
        exact abs_le.mpr ⟨by linarith, by linarith⟩
  obtain ⟨i,hi,hm,hx⟩ := step J le_rfl
  have fail := hf J i hi hm hx
  rw [angular_stop hp hd hd1 hJ] at fail
  simp at fail

end
end Finsler.StencilCount
