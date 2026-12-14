import Conic.Global

/-!
# Concatenating the integral equations

The measurable trajectory used in the travel comparison is assembled
from the supplied integral curves. On every prefix of the full interval
it obeys the same controlled integral equation in ambient coordinates.
-/

noncomputable section
namespace Conic
open MeasureTheory Set

namespace Clock

theorem cover {s τ r : ℝ} {n : ℕ} (ht : 0 < τ) (hr : s ≤ r) (hs : r < start s τ n) :
    ∃ k < n, ∃ t : UnitTime, r = time s τ k t := by
  have hp := div_nonneg (sub_nonneg.mpr hr) ht.le
  refine ⟨layer s τ r, (Nat.floor_lt hp).mpr ((div_lt_iff₀ ht).mpr ?_), phase s τ r, ?_⟩
  · rw [start] at hs
    linarith only [hs]
  · have e := Int.fract_add_floor ((r - s)/τ)
    rw [← Int.natCast_floor_eq_floor hp, Int.cast_natCast] at e
    have e' := (eq_div_iff ht.ne').mp e
    dsimp only [time, phase, start, layer]
    linarith only [e']

theorem in_cell {τ : ℝ} (s : ℝ) (ht : 0 < τ) (k : ℕ) (t : UnitTime) :
    start s τ k ≤ time s τ k t ∧ time s τ k t < start s τ (k+1) := by
  rw [time, start_succ]
  exact ⟨le_add_of_nonneg_left (mul_nonneg ht.le t.2.1),
    add_lt_add_right (mul_lt_of_lt_one_right ht t.2.2) _⟩

variable {B : Type*} [NormedAddCommGroup B] [NormedSpace ℝ B]

theorem integral_prefix (s τ : ℝ) (k : ℕ) (t : UnitTime) (f : ℝ → B) :
    (∫ r in start s τ k..time s τ k t, f r) =
       τ • ∫ v in Iio t, f (time s τ k v) := by
  let g := fun v : ℝ => f (τ * v + start s τ k)
  have e : (Iio t).indicator (fun v => f (time s τ k v)) =
      fun v : UnitTime => (Iio t.val).indicator g v.val := by
    funext v
    by_cases hv : v < t
    · rw [indicator_of_mem (show v ∈ Iio t from hv), indicator_of_mem (show v.val ∈ Iio t.val from hv)]
      rfl
    · rw [indicator_of_not_mem (show v ∉ Iio t from hv), indicator_of_not_mem
        (show v.val ∉ Iio t.val from hv)]
  rw [← integral_indicator measurableSet_Iio, e, integral_subtype measurableSet_Ico,
    setIntegral_indicator measurableSet_Iio, Ico_inter_Iio, min_eq_right t.2.2.le,
    integral_Ico_eq_integral_Ioo, ← integral_Ioc_eq_integral_Ioo,
    ← intervalIntegral.integral_of_le t.2.1]
  have h := intervalIntegral.smul_integral_comp_mul_add (a := 0) (b := t.val)
    f τ (start s τ k)
  rw [mul_zero, zero_add] at h
  exact h.symm

end Clock

namespace Global
open Clock

variable {E I Q Y A : Type*} [MeasurableSpace A]
    {T : ℝ} {J n : ℕ} {m : Mesh} {V : ℝ} {allow : A → Prop}
    {D : Slab E Y I A (Segment A) Q} {P : Arcs E Y A (Segment A) UnitTime}
    {L : Law E Y A}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

omit [CompleteSpace E] in
theorem velocity_integrable (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hn : n ≤ J) (x : Y) (u : Input allow) (k : ℕ) (hk : k < n) :
    Integrable (fun t : UnitTime =>
      (integrand D P L T m n x u (time (first T m n) m.τ k t)).1) := by
  simp_rw [at_time H hn x u k hk]
  exact (h.integrable _ (by omega) _ _).fst

/-- Endpoint formula at each mesh layer, including the terminal slice. -/
theorem node_ode (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hn : n ≤ J) (x : Y) (u : Input allow) (k : ℕ) (hk : k ≤ n) :
    D.coord (D.exact.walk n x (actions T m n u) k) - D.coord x =
      ∫ r in first T m n..start (first T m n) m.τ k,
        L.b r (path D P T m n x u r) (u.val r) := by
  let a := actions T m n u
  let X := fun i => D.coord (D.exact.walk n x a i)
  let f := fun r => (integrand D P L T m n x u r).1
  have pf := integral_partition (s := first T m n) m.time_pos f k (fun l hl =>
    velocity_integrable H h hn x u l (hl.trans_le hk))
  refine Eq.trans ?_ pf.symm
  refine (Finset.sum_range_sub X k).symm.trans (Finset.sum_congr rfl ?_)
  intro l hl
  have hl' := (Finset.mem_range.mp hl).trans_le hk
  dsimp only [f]
  simp_rw [at_time H hn x u l hl']
  exact (h.endpoint_split (n := n-(l+1)) (by omega) (D.exact.walk n x a l) (a l)).1

/-- The state along the entire physical progress interval solves the
integral ODE driven by the single measurable input. -/
theorem path_ode (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hn : n ≤ J) (x : Y) (u : Input allow) (r : ℝ)
    (hr : first T m n ≤ r) (hr' : r < T) :
    D.coord (path D P T m n x u r) - D.coord x =
      ∫ z in first T m n..r, L.b z (path D P T m n x u z) (u.val z) := by
  let s := first T m n
  let a := actions T m n u
  let f := fun z => (integrand D P L T m n x u z).1
  have hend : start s m.τ n = T := by simp [start, s, first]
  obtain ⟨k, hk, t, rfl⟩ := Clock.cover m.time_pos hr (show r < start s m.τ n by rwa [hend])
  have ic : ∀ l < n, IntervalIntegrable f volume (start s m.τ l) (start s m.τ (l+1)) :=
    fun l hl => integrable_cell m.time_pos l f (velocity_integrable H h hn x u l hl)
  have i₁ := IntervalIntegrable.trans_iterate (a := start s m.τ) (n := k)
    (fun l hl => ic l (hl.trans hk))
  rw [start_zero] at i₁
  have i₂ : IntervalIntegrable f volume (start s m.τ k) (time s m.τ k t) := by
    obtain ⟨hl, hu⟩ := Clock.in_cell s m.time_pos k t
    apply (ic k hk).mono_set
    rw [uIcc_of_le hl, uIcc_of_le (hl.trans hu.le)]
    exact Icc_subset_Icc le_rfl hu.le
  have integral := intervalIntegral.integral_add_adjacent_intervals i₁ i₂
  rw [integral_prefix] at integral
  have cell : (fun v => f (time s m.τ k v)) =
      fun v => (P.running (n-(k+1)) (D.exact.walk n x a k) (a k) v).1 := by
    funext v
    exact congrArg Prod.fst (at_time H hn x u k hk v)
  rw [cell, ← H.prior, ← h.path _ (by omega)] at integral
  have node : D.coord (D.exact.walk n x a k) - D.coord x =
      ∫ z in s..start s m.τ k, f z := node_ode H h hn x u k hk.le
  rw [← node] at integral
  refine Eq.trans ?_ integral
  rw [path, paste_time m.time_pos]
  dsimp only [a]
  abel

theorem arrival_ode (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hn : n ≤ J) (x : Y) (u : Input allow) :
    D.coord (arrival D T m n x u) - D.coord x =
      ∫ r in first T m n..T, L.b r (path D P T m n x u r) (u.val r) := by
  have e := node_ode H h hn x u n le_rfl
  rw [show start (first T m n) m.τ n = T by simp [start, first]] at e
  exact e

end Global
end Conic
