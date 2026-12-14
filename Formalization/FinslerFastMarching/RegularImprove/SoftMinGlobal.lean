import RegularImprove.SoftMinFace

/-!
# Two-sided finite-branch error estimate

The two directions are deliberately separate: the bound for u−U remains
valid on coarse meshes with ρ ≥ 1, and the opposite direction uses no
angle bound in its proof. Only grid points actually hit by a step from
the interior need the lower overshoot bound on each branch.
-/

namespace Finsler.SoftMin
open Finsler.RegularError
noncomputable section
variable {D : Domain} {I A B : Type*} [Fintype I]
variable {G : Grid D I A} {Q : Gauge D} {ℓ : I → B → ℝ} {σ ρ b : ℝ} {U : I → ℝ}

/-- Lower estimate on the computed value. -/
theorem underestimate [Fintype B] [Nonempty B] (s : G.Solves Q U)
    (hσ : 0 < σ) (hρ : 0 ≤ ρ)
    (charts : ∀ i, G.active i → Nonempty (Chart G Q ℓ σ ρ i))
    (out : ∀ i, ¬ G.active i → ∃ d, ℓ i d ≤ 0)
    (k : I) {x : ℝ} (hx : ∀ d, x ≤ ℓ k d) :
    x - U k ≤ (σ * Real.log (Fintype.card B) + ρ*x) / (1+ρ) := by
  have pos : 0 < 1+ρ := by linarith
  have bound : soft σ (ℓ k) ≤ (1+ρ) * U k := by
    apply G.discrete_compare (fun i => soft σ (ℓ i)) (fun i => (1+ρ) * U i)
      (fun i a => (1+ρ) * Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => mul_pos pos (G.cost_pos Q hi ha)) _ _ _ k
    · intro i hn
      obtain ⟨d,hd⟩ := out i hn
      exact ⟨(soft_upper hσ _ d).trans hd,by simp [s.terminal i hn]⟩
    · intro i hi
      obtain ⟨C⟩ := charts i hi
      exact C.sub hσ hi
    · intro i hi
      obtain ⟨a,ha,e⟩ := s.attains i hi
      refine ⟨a,ha,?_⟩
      rw [G.avg_mul,← mul_add]
      exact le_of_eq (congrArg (fun z => (1+ρ)*z) e.symm)
  rw [le_div_iff₀ pos]
  linarith only [bound,soft_lower hσ _ hx]

/-- Upper estimate on the computed value, using a calibrated branch. -/
theorem overestimate (s : G.Solves Q U) (hρ : ρ < 1)
    (charts : ∀ i, G.active i → Nonempty (Chart G Q ℓ σ ρ i))
    (k : I) (hk : G.active k) (d : B)
    (collar : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j, -b ≤ ℓ (G.next i a j) d) :
    U k - ℓ k d ≤ (b + ρ * ℓ k d) / (1-ρ) := by
  classical
  let V := fun i => if G.active i then ℓ i d + b else 0
  have pos : 0 < 1-ρ := sub_pos.mpr hρ
  have bound : (1-ρ) * U k ≤ V k := by
    apply G.discrete_compare (fun i => (1-ρ)*U i) V
      (fun i a => (1-ρ)*Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => mul_pos pos (G.cost_pos Q hi ha)) _ _ _ k
    · intro i hn
      simp only [V,s.terminal i hn,mul_zero,if_neg hn,le_refl,and_self]
    · intro i hi a ha
      rw [G.avg_mul,← mul_add]
      exact mul_le_mul_of_nonneg_left (s.sub i hi a ha) pos.le
    · intro i hi
      obtain ⟨C⟩ := charts i hi
      obtain ⟨a,ha,he⟩ := C.sup hi d
      refine ⟨a,ha,?_⟩
      have hv : G.avg i a V ≤ G.avg i a (fun j => ℓ j d + b) := by
        apply G.avg_le hi ha
        intro j
        unfold V
        split
        · exact le_rfl
        · linarith only [collar i hi a ha j]
      have add : G.avg i a (fun j => ℓ j d + b) = G.avg i a (fun j => ℓ j d) + b := by
        simp only [Grid.avg,mul_add,Finset.sum_add_distrib,G.weighted_const hi ha]
      rw [add] at hv
      rw [show V i = ℓ i d + b by simp [V,hi]]
      dsimp only
      linarith only [hv,he]
  rw [show V k = ℓ k d + b by simp [V,hk]] at bound
  rw [le_div_iff₀ pos]
  linarith only [bound]

/-- Finite minimum of smooth branches. The value x is identified by
its order property; no discrete residual is among the assumptions. -/
theorem branch_error [Fintype B] [Nonempty B] (s : G.Solves Q U)
    (hσ : 0 < σ) (hρ : 0 ≤ ρ) (hlt : ρ < 1)
    (charts : ∀ i, G.active i → Nonempty (Chart G Q ℓ σ ρ i))
    (out : ∀ i, ¬ G.active i → ∃ d, ℓ i d ≤ 0)
    (collar : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j d, -b ≤ ℓ (G.next i a j) d)
    (k : I) (hk : G.active k) {x : ℝ} (hx : ∀ d, x ≤ ℓ k d) (att : ∃ d, x = ℓ k d) :
    x - U k ≤ (σ * Real.log (Fintype.card B) + ρ*x) / (1+ρ) ∧
    U k - x ≤ (b + ρ*x) / (1-ρ) := by
  refine ⟨underestimate s hσ hρ charts out k hx,?_⟩
  obtain ⟨d,rfl⟩ := att
  exact overestimate s hlt charts k hk d (fun i hi a ha j => collar i hi a ha j d)

end
end Finsler.SoftMin
