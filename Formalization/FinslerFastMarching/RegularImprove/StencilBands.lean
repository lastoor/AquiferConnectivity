import RegularImprove.StencilRadial

/-! # Broad radial schedule

Near the boundary the depth increases by 4/3 between layers. The
remaining central region has a fixed thirteen-layer cover, the last
patch including the origin. Both estimates include overlap explicitly. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry
open scoped Classical
noncomputable section

structure Band where
  d : ℝ
  lo : ℝ
  hi : ℝ

namespace Band

def covers (b : Band) (ρ : ℝ) := b.lo ≤ ρ ∧ ρ * (1+b.d/8) ≤ b.hi
def valid (b : Band) := Radial b.d b.lo b.hi
def weight (b : Band) := Real.sqrt (1/b.d)
def dep (d : ℝ) (j : ℕ) := d * (4/3)^j
def outer (d : ℝ) (j : ℕ) : Band := ⟨dep d j,1 - 3*dep d j/2,1 - dep d j⟩
def rad (j : ℕ) : ℝ := 3/4 * (4/5)^j
def inner (j : ℕ) : Band := ⟨1/3,if j < 12 then 3*rad j/4 else 0,rad j⟩

variable {d ρ : ℝ} {n j : ℕ}

theorem outer_ok (hd : 0 < d) (hs : dep d j ≤ 1/3) : (outer d j).valid := by
  have hp : 0 < dep d j := by unfold dep; positivity
  unfold valid outer
  dsimp
  refine ⟨hp,hs,by linarith,by linarith,Or.inr ⟨by linarith,?_⟩⟩
  nlinarith

theorem outer_depth (hd : 0 < d) (hs : d ≤ 1/576) :
    ∃ n : ℕ, 1/5 ≤ dep d n ∧ dep d n ≤ 1/3 := by
  obtain ⟨k,h₁,h₂⟩ := exists_nat_pow_near
    (show 1 ≤ (1/5)/d by rw [le_div_iff₀ hd]; linarith) (by norm_num : (1:ℝ) < 4/3)
  rw [le_div_iff₀ hd] at h₁
  rw [div_lt_iff₀ hd] at h₂
  exact ⟨k+1,by unfold dep; linarith,by unfold dep; rw [pow_succ]; linarith⟩

theorem outer_covers (hd : 0 < d) (hlo : 1/5 ≤ dep d n)
    (hr : 7/10 ≤ ρ) (hr' : ρ ≤ 1-9*d/8) :
    ∃ j ∈ Finset.range (n+1), (outer d j).covers ρ := by
  by_contra! bad
  have step (j : ℕ) (hj : j ≤ n) : ρ ≤ 1 - 9*dep d j/8 := by
    induction j with
    | zero => simpa [dep] using hr'
    | succ j ih =>
      have hprev := ih (by omega)
      have he : dep d (j+1) = dep d j * (4/3) := by unfold dep; rw [pow_succ,mul_assoc]
      rw [he]
      by_contra! h
      have hpos : 0 < dep d j := by unfold dep; positivity
      exact bad j (Finset.mem_range.mpr (by omega)) ⟨by change 1 - 3*dep d j/2 ≤ ρ; linarith,
        by change ρ * (1+dep d j/8) ≤ 1 - dep d j; nlinarith⟩
  have hh := step n le_rfl
  have hp : 0 < dep d n := by unfold dep; positivity
  exact bad n (Finset.mem_range.mpr (by omega)) ⟨by change 1 - 3*dep d n/2 ≤ ρ; linarith,
    by change ρ * (1+dep d n/8) ≤ 1 - dep d n; nlinarith⟩

theorem outer_sum (hd : 0 < d) (n : ℕ) :
    (∑ j ∈ Finset.range n, (outer d j).weight) ≤ 8 * Real.sqrt (1/d) := by
  have hv (j : ℕ) (_ : j < n) : 1 / dep d j ≤ (1/d) * ((7/8)^2)^j := by
    rw [show 1 / dep d j = (1/d) * (3/4)^j by
      unfold dep; rw [one_div,mul_inv,one_div,← inv_pow,inv_div]]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num)
      (by norm_num : (3/4:ℝ) ≤ (7/8)^2) j) (by positivity)
  apply (geometric_sqrt_sum (by positivity : 0 ≤ 1/d) (by norm_num : (0:ℝ) ≤ 7/8)
    (by norm_num) n _ hv).trans
  rw [div_le_iff₀ (by norm_num : (0:ℝ) < 1 - 7/8)]
  exact le_of_eq (by ring)

theorem inner_ok (hj : j < 13) : (inner j).valid := by
  have hp : 0 < rad j := by unfold rad; positivity
  have hu : rad j ≤ 3/4 := mul_le_of_le_one_right (by norm_num)
    (pow_le_one₀ (by norm_num) (by norm_num))
  unfold valid inner
  dsimp
  by_cases he : j < 12
  · rw [if_pos he]
    exact ⟨by norm_num,le_rfl,by linarith,by linarith,Or.inr ⟨by linarith,by linarith⟩⟩
  · have h : j = 12 := by omega
    subst j
    norm_num [rad]
    exact ⟨by norm_num,le_rfl,by norm_num,by norm_num,Or.inl (by norm_num)⟩

theorem inner_covers (hr : 0 ≤ ρ) (hr' : ρ ≤ 7/10) :
    ∃ j ∈ Finset.range 13, (inner j).covers ρ := by
  by_contra! bad
  have step (j : ℕ) (hj : j ≤ 12) : ρ*(1+(1/3)/8) ≤ rad j := by
    induction j with
    | zero => unfold rad; norm_num; linarith
    | succ j ih =>
      have hprev := ih (by omega)
      have he : rad (j+1) = rad j * (4/5) := by unfold rad; rw [pow_succ,mul_assoc]
      rw [he]
      by_contra! h
      apply bad j (Finset.mem_range.mpr (by omega))
      exact ⟨by change (if j<12 then 3*rad j/4 else 0) ≤ ρ
                rw [if_pos (show j < 12 by omega)]
                linarith, hprev⟩
  exact bad 12 (Finset.mem_range.mpr (by omega)) ⟨by simpa [inner],step 12 le_rfl⟩

theorem inner_sum (hd : 0 < d) (hs : d ≤ 1/576) :
    (∑ j ∈ Finset.range 13, (inner j).weight) ≤ Real.sqrt (1/d) := by
  simp only [weight,inner,Finset.sum_const,nsmul_eq_mul,Finset.card_range]
  apply (Real.le_sqrt (by positivity) (by positivity)).mpr
  rw [mul_pow,Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 1 / (1/3)),le_div_iff₀ hd]
  norm_num
  linarith

end Band
end
end Finsler.StencilCount.Snap
