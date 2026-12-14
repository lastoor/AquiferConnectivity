import ConicImprove.BoundaryAligned

/-!
# Positive-part ball transform for a strong-wind terminal payoff

The longitudinal summary statistics A,S of the medium vary across
starting slices. The score below does not depend on those statistics:
each plane of scores can therefore be reused for all the slices.
A positive part makes the test monotone even after t passes a site's
payoff. We use strict comparisons, so a grazing endpoint is never an
admissible witness. This file proves a first-hit certificate in exact
arithmetic, not a complexity or floating-point theorem.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned.Ball

/-- One site's squared distance in a shifted-time sublevel query. -/
def score (c : ℝ) (d : Y) (g t : ℝ) := c * ‖d‖^2 + (c * max (g-t) 0)^2

variable {c S t g : ℝ} {d : Y}

/-- The strict score sublevel exactly detects a reachable site whose
time plus payoff is below the queried threshold shifted by A+S/c. -/
theorem score_iff (hc : 0 < c) (hS : 0 < S) :
    score c d g t < S^2 ↔ 0 < rad c S d ∧ g + extra c S d < t + S/c := by
  have hh : score c d g t < S^2 ↔ c * max (g-t) 0 < Real.sqrt (rad c S d) := by
    rw [Real.lt_sqrt (mul_nonneg hc.le (le_max_right _ _)),score,rad]
    constructor <;> intro h <;> linarith only [h]
  rw [hh]
  constructor
  · intro hp
    have hr := Real.sqrt_pos.mp ((mul_nonneg hc.le (le_max_right _ _)).trans_lt hp)
    have ht := (mul_le_mul_of_nonneg_left (le_max_left (g-t) 0) hc.le).trans_lt hp
    rw [← extra_slack hS hr.le] at ht
    refine ⟨hr,?_⟩
    rw [← sub_lt_iff_lt_add',lt_div_iff₀ hc]
    linarith only [ht]
  · rintro ⟨hr,ht⟩
    rw [← lt_div_iff₀' hc, max_lt_iff]
    refine ⟨?_,div_pos (Real.sqrt_pos.mpr hr) hc⟩
    rw [lt_div_iff₀ hc,← extra_slack hS hr.le]
    rw [← sub_lt_iff_lt_add',lt_div_iff₀ hc] at ht
    linarith only [ht]

/-- Monotonicity despite the square in the test. -/
theorem score_mono (hc : 0 < c) (hS : 0 < S) {u : ℝ} (htu : t ≤ u)
    (hhit : score c d g t < S^2) : score c d g u < S^2 := by
  obtain ⟨hr,ht⟩ := (score_iff hc hS).mp hhit
  exact (score_iff hc hS).mpr ⟨hr,ht.trans_le (add_le_add htu le_rfl)⟩

def Hit (c S : ℝ) (sites : Set Y) (x : Y) (G : Y → ℝ) (t : ℝ) :=
  ∃ z ∈ sites, score c (z-x) (G z) t < S^2

variable {sites : Set Y} {x : Y} {G : Y → ℝ} {b δ : ℝ}

theorem no_hit (hc : 0 < c) (hS : 0 < S) {Smax : ℝ}
    (hmax : S ≤ Smax) (hb : ∀ z ∈ sites, b ≤ G z) :
    ¬Hit c S sites x G (b-Smax/c) := by
  rintro ⟨z,hz,h⟩
  have hq := ((score_iff hc hS).mp h).2
  linarith only [div_le_div_of_nonneg_right hmax hc.le, hb z hz,hq,extra_nonneg c hS (z-x)]

theorem self_hit (hS : 0 < S) (hx : x ∈ sites) (ht : G x ≤ t) :
    Hit c S sites x G t := by
  refine ⟨x,hx,?_⟩
  simpa [score,max_eq_right (sub_nonpos.mpr ht)] using sq_pos_of_pos hS

/-- Consecutive levels producing a first-hit certificate always exist
within the prescribed finite range. The upper end may equal G(x). -/
theorem first_hit (hc : 0 < c) (hS : 0 < S) {Smax : ℝ} {n : ℕ}
    (hmax : S ≤ Smax) (hb : ∀ z ∈ sites, b ≤ G z) (hx : x ∈ sites)
    (ht : G x ≤ b-Smax/c + (n:ℝ)*δ) :
    ∃ j : ℕ, j < n ∧
      ¬Hit c S sites x G (b-Smax/c + (j:ℝ)*δ) ∧
      Hit c S sites x G (b-Smax/c + (j:ℝ)*δ + δ) := by
  classical
  let P := fun j : ℕ => Hit c S sites x G (b-Smax/c + (j:ℝ)*δ)
  have hp : P n := self_hit hS hx ht
  have hex : ∃ j, P j := ⟨n,hp⟩
  have hne : ¬ P 0 := by simpa [P] using no_hit (x:=x) hc hS hmax hb
  have hu := Nat.find_spec hex
  have he := Nat.find_min' hex hp
  have hn : Nat.find hex ≠ 0 := by
    intro hz
    rw [hz] at hu
    exact hne hu
  let j := Nat.find hex - 1
  have hj : j+1 = Nat.find hex := Nat.sub_add_cancel (Nat.one_le_iff_ne_zero.mpr hn)
  refine ⟨j,Nat.lt_of_succ_le (hj.le.trans he),Nat.find_min hex (by rw [← hj]; exact Nat.lt_succ_self _),?_⟩
  rw [← hj] at hu
  unfold P at hu
  rw [Nat.cast_succ, add_mul, one_mul, ← add_assoc] at hu
  exact hu

/-- At a first hit, any witnessing site is strictly admissible and its
exact recovered cost is within δ of *every* admissible site on the grid. -/
theorem witness {w : Y} (hc : 0 < c) (hS : 0 < S)
    (hbefore : ¬Hit c S sites x G (t-δ))
    (hhit : score c (w-x) (G w) t < S^2) :
    0 < rad c S (w-x) ∧
    ∀ z ∈ sites, 0 < rad c S (z-x) →
      G w + extra c S (w-x) < G z + extra c S (z-x) + δ := by
  obtain ⟨hr,hu⟩ := (score_iff hc hS).mp hhit
  refine ⟨hr,?_⟩
  intro z hz hq
  have hlow : t-δ + S/c ≤ G z + extra c S (z-x) := by
    by_contra! h
    exact hbefore ⟨z,hz,(score_iff hc hS).mpr ⟨hq,h⟩⟩
  linarith only [hlow,hu]

end ConicImprove.Boundary.Aligned.Ball
