import ConicImprove.BoundaryBall

/-!
# Toward-source spatial quantization

Coordinatewise rounding toward the source stays in the rectangle,
cannot increase distance from the source, and therefore preserves strict
feasibility. A nearest-neighbor rule with the same spatial resolution
could cross the reachability front.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned.Ball

def rect (lo hi : Y) : Set Y := {x | ∀ i, lo i ≤ x i ∧ x i ≤ hi i}

/-- The origin of this grid is a source node, not necessarily 0. -/
def grid (lo hi x : Y) (h : ℝ) : Set Y :=
  {z | z ∈ rect lo hi ∧ ∀ i, ∃ j : ℤ, z i - x i = (j:ℝ)*h}

def trunc (h d : ℝ) : ℤ := if 0 ≤ d then ⌊d/h⌋ else -⌊(-d)/h⌋

def snap (h : ℝ) (x z : Y) : Y :=
  (WithLp.equiv 2 _).symm (fun i => x i + (trunc h (z i - x i) : ℝ)*h)

variable {h c S : ℝ} {x z lo hi : Y}

theorem rect_convex (lo hi : Y) : Convex ℝ (rect lo hi) := by
  intro u hu v hv a b ha hb hab i
  change lo i ≤ a * u i + b * v i ∧ a * u i + b * v i ≤ hi i
  constructor
  · have h0 := add_le_add (mul_le_mul_of_nonneg_left (hu i).1 ha)
      (mul_le_mul_of_nonneg_left (hv i).1 hb)
    rwa [← add_mul,hab,one_mul] at h0
  · have h0 := add_le_add (mul_le_mul_of_nonneg_left (hu i).2 ha)
      (mul_le_mul_of_nonneg_left (hv i).2 hb)
    rwa [← add_mul,hab,one_mul] at h0

theorem source_grid (hx : x ∈ rect lo hi) (h : ℝ) : x ∈ grid lo hi x h :=
  ⟨hx,fun _ => ⟨0,by simp⟩⟩

private theorem step {d : ℝ} (hh : 0 < h) (hd : 0 ≤ d) :
    0 ≤ (⌊d/h⌋:ℝ)*h ∧ (⌊d/h⌋:ℝ)*h ≤ d ∧ d < (⌊d/h⌋:ℝ)*h + h := by
  have hi := (div_lt_iff₀ hh).mp (Int.lt_floor_add_one (d/h))
  rw [add_mul,one_mul] at hi
  exact ⟨mul_nonneg (Int.cast_nonneg.mpr (Int.floor_nonneg.mpr (div_nonneg hd hh.le))) hh.le,
    (le_div_iff₀ hh).mp (Int.floor_le (d/h)),hi⟩

theorem scalar_round (hh : 0 < h) (d : ℝ) :
    min d 0 ≤ (trunc h d:ℝ)*h ∧ (trunc h d:ℝ)*h ≤ max d 0 ∧
    |(trunc h d:ℝ)*h| ≤ |d| ∧ |(trunc h d:ℝ)*h - d| ≤ h := by
  by_cases hd : 0 ≤ d
  · obtain ⟨h0,h1,h2⟩ := step hh hd
    rw [trunc,if_pos hd,min_eq_right hd,max_eq_left hd,abs_of_nonneg h0,abs_of_nonneg hd,
      abs_of_nonpos (sub_nonpos.mpr h1)]
    exact ⟨h0,h1,h1,by linarith only [h2]⟩
  · have hn := le_of_not_ge hd
    obtain ⟨h0,h1,h2⟩ := step hh (neg_nonneg.mpr hn)
    rw [trunc,if_neg hd,Int.cast_neg,neg_mul,min_eq_left hn,max_eq_right hn,abs_neg,
      abs_of_nonneg h0,abs_of_nonpos hn,abs_of_nonneg (by linarith only [h1] :
        0 ≤ -(↑⌊-d/h⌋ * h) - d)]
    exact ⟨by linarith only [h1],neg_nonpos.mpr h0,h1,by linarith only [h2]⟩

theorem snap_grid (hh : 0 < h) (hx : x ∈ rect lo hi) (hz : z ∈ rect lo hi) :
    snap h x z ∈ grid lo hi x h := by
  constructor
  · intro i
    obtain ⟨ha,hb,_⟩ := scalar_round hh (z i - x i)
    have hl : lo i-x i ≤ min (z i - x i) 0 :=
      le_min (sub_le_sub_right (hz i).1 _) (sub_nonpos.mpr (hx i).1)
    have hu : max (z i - x i) 0 ≤ hi i - x i :=
      max_le (sub_le_sub_right (hz i).2 _) (sub_nonneg.mpr (hx i).2)
    change lo i ≤ x i + (trunc h (z i-x i):ℝ)*h ∧ x i + (trunc h (z i-x i):ℝ)*h ≤ hi i
    constructor <;> linarith only [ha,hb,hl,hu]
  · intro i
    exact ⟨trunc h (z i-x i), add_sub_cancel_left _ _⟩

private theorem norm2 (z : Y) : ‖z‖^2 = |z 0|^2 + |z 1|^2 := by
  simp only [PiLp.norm_sq_eq_of_L2,Fin.sum_univ_two,Real.norm_eq_abs]

theorem snap_bounds (hh : 0 < h) (x z : Y) :
    ‖snap h x z - x‖ ≤ ‖z-x‖ ∧ ‖snap h x z - z‖ ≤ Real.sqrt 2 * h := by
  have hi (i : Fin 2) :
      |(snap h x z - x) i| ≤ |(z-x) i| ∧ |(snap h x z - z) i| ≤ h := by
    have he := (scalar_round hh (z i-x i)).2.2
    change |x i + (trunc h (z i-x i):ℝ)*h - x i| ≤ |z i - x i| ∧
      |x i + (trunc h (z i-x i):ℝ)*h - z i| ≤ h
    rw [add_sub_cancel_left,add_comm,add_sub_assoc,← neg_sub (z i),← sub_eq_add_neg]
    exact he
  constructor
  · rw [← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),norm2,norm2]
    exact add_le_add (pow_le_pow_left₀ (abs_nonneg _) (hi 0).1 2)
      (pow_le_pow_left₀ (abs_nonneg _) (hi 1).1 2)
  · rw [← sq_le_sq₀ (norm_nonneg _) (by positivity : 0 ≤ √2 * h),norm2,mul_pow,
      Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2),two_mul]
    exact add_le_add (pow_le_pow_left₀ (abs_nonneg _) (hi 0).2 2)
      (pow_le_pow_left₀ (abs_nonneg _) (hi 1).2 2)

/-- No loss of the reachability margin under snapping. -/
theorem snap_feasible (hh : 0 < h) (hc : 0 < c) (hS : 0 < S)
    (hf : 0 < rad c S (z-x)) :
    0 < rad c S (snap h x z-x) ∧ extra c S (snap h x z-x) ≤ extra c S (z-x) := by
  have hr : rad c S (z-x) ≤ rad c S (snap h x z-x) :=
    sub_le_sub_left (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (norm_nonneg _) (snap_bounds hh x z).1 2) hc.le) _
  have hp := hf.trans_le hr
  have hu := Real.sqrt_le_sqrt hr
  rw [← extra_slack hS hf.le, ← extra_slack hS hp.le] at hu
  exact ⟨hp,le_of_mul_le_mul_left ((sub_le_sub_iff_left _).mp hu) hc⟩

end ConicImprove.Boundary.Aligned.Ball
