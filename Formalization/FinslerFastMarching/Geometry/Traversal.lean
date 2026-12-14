import Geometry.AdaptiveSolve

/-! # Construction work: counting distinct cells of the actual quadtree

Refining only visited failed cells produces a smaller cover than the finite
existence pool. Count one center plus four probes per distinct visited square.
We do not charge for arithmetic, deduplication, lattice reduction, memory
management, or a general oracle's internal implementation.
-/
noncomputable section
namespace Finsler.Geometry.Cube.Adaptive
open scoped Classical
variable {F : E → ℝ} {m M : ℝ} {J : ℕ} {i : Fin 3} {b : Bool}

/-- Direct refinement rule, with no artificial depth cap. -/
inductive Visit (F : E → ℝ) (i : Fin 3) (b : Bool) : Cell → Prop
  | root (c : UnitCell (2^0)) : Visit F i b ⟨0,c⟩
  | refine {j : ℕ} {c : UnitCell (2^j)} (prev : Visit F i b ⟨j,c⟩)
      (fail : ¬Good F i b c) (r : Digit × Digit) :
      Visit F i b ⟨j+1,subcell c r⟩

theorem visit_subset (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    {a : Cell} (h : Visit F i b a) : a ∈ pool F i b J := by
  cases h with
  | root c => exact base_mem _ _ _ _ _
  | @refine j c _ hf r =>
    have hj : j < J := by
      by_contra! hge
      have he : 24*M ≤ m*((2^j:ℕ):ℝ) := by
        push_cast
        exact hJ.trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num) hge) G.positive.le)
      exact hf (fine_good G (by positivity) he i b c)
    exact subcell_mem hj hf r

def visited (F : E → ℝ) (i : Fin 3) (b : Bool) (J : ℕ) :=
  (pool F i b J).filter (Visit F i b)

theorem visits_exact (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J) (a : Cell) :
    a ∈ visited F i b J ↔ Visit F i b a :=
  ⟨fun h => (Finset.mem_filter.mp h).2, fun h => Finset.mem_filter.mpr ⟨visit_subset G hJ h,h⟩⟩

theorem visit_count (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    (i : Fin 3) (b : Bool) : (visited F i b J).card ≤ 1156*2^J :=
  (Finset.card_filter_le _ _).trans (pool_count G hJ i b)

/-- The actual recursively visited leaves already cover each chart. -/
theorem leaves_cover (G : GaugeBounds F m M) (hJ : 24*M ≤ m*2^J)
    (i : Fin 3) (b : Bool) {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    ∃ a ∈ visited F i b J, Good F i b a.2 ∧ Contains a.2 x y := by
  by_contra! h
  have hstep (j : ℕ) (hj : j ≤ J) :
      ∃ c : UnitCell (2^j), Visit F i b ⟨j,c⟩ ∧ Contains c x y := by
    induction j with
    | zero =>
      obtain ⟨l,u,hu,ex⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hx
      obtain ⟨k,v,hv,ey⟩ := coord_covers (by norm_num : 0 < (2:ℕ)^0) hy
      exact ⟨(l,k),.root _,u,v,hu,hv,ex,ey⟩
    | succ j ih =>
      obtain ⟨c,hm,hc⟩ := ih (by omega)
      have hf : ¬Good F i b c :=
        fun hg => h ⟨j,c⟩ ((visits_exact G hJ _).mpr hm) hg hc
      obtain ⟨r,hr⟩ := contained_child c hc
      exact ⟨subcell c r,.refine hm hf r,hr⟩
  obtain ⟨c,hm,hc⟩ := hstep J le_rfl
  have hh : 24*M ≤ m*((2^J:ℕ):ℝ) := by push_cast; exact hJ
  exact h ⟨J,c⟩ ((visits_exact G hJ _).mpr hm) (fine_good G (by positivity) hh i b c) hc

/-- At five evaluations per square, all six chart searches together use no
more than 1664640 κ gauge evaluations, with a loose explicit constant. -/
theorem probe_count (G : GaugeBounds F m M) :
    ∃ J : ℕ, 24*M ≤ m*2^J ∧
      (∑ s : Fin 3 × Bool, 5 * ((visited F s.1 s.2 J).card : ℝ)) ≤ 1664640*(M/m) := by
  obtain ⟨J,hJ,hupper⟩ := choose_depth G
  refine ⟨J,hJ,?_⟩
  have hb (s : Fin 3 × Bool) :
      5 * ((visited F s.1 s.2 J).card : ℝ) ≤ 5* (1156 * (2:ℝ)^J) := by
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    exact_mod_cast visit_count G hJ s.1 s.2
  apply le_trans (Finset.sum_le_sum (fun s _ => hb s))
  rw [Finset.sum_const,nsmul_eq_mul,Finset.card_univ,Fintype.card_prod,Fintype.card_fin,Fintype.card_bool]
  push_cast
  linarith only [hupper]

end Finsler.Geometry.Cube.Adaptive
end
