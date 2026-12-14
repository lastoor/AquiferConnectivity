import ConicImprove.BoundaryAverage

/-!
# Exact point-target solution in heterogeneous critical and strong wind

Controls parameterize the graph (s,z(s)) by downstream progress, not
physical time. `fast_root` verifies that the integrated clock is the fast
physical branch. The state is confined to a transverse domain D at every
progress value; the target is one prescribed point at the final section.
No optimization over the final section is made. For a convex transverse
domain, including a closed finite rectangle, the solver exactly separates
reachable from unreachable targets. Lateral walls are state constraints,
not free exits, and a nonconvex wall can invalidate the upper bound.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned
open MeasureTheory

abbrev seg (l r : ℝ) := volume.restrict (Set.Ioc l r)

/-- Finite progress, positive integrable relative speed, finite time for
the axial path. No continuity or common lower speed bound is assumed. -/
structure Medium (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) : Prop where
  gap : 0 ≤ c
  forward : l < r
  positive : ∀ᵐ s ∂seg l r, 0 < a s
  speed : Integrable a (seg l r)
  clock : Integrable (fun s => base c (a s)) (seg l r)

def width (a : ℝ → ℝ) (l r : ℝ) := ∫ s, a s ∂seg l r
def axial (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) := ∫ s, base c (a s) ∂seg l r
def time (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) (d : Y) :=
  axial c a l r + extra c (width a l r) d

/-- Finite-cost integral curves. Progress is the path parameter; each
slope is subject to its *local* critical or strong wind cone. -/
def Flight (strict : Bool) (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) (D : Set Y)
    (x y : Y) (T : ℝ) :=
  ∃ v : ℝ → Y, Integrable v (seg l r) ∧
    (∀ᵐ s ∂seg l r, Test strict (rad c (a s) (v s))) ∧
    (∀ s ∈ Set.Icc l r, x + (∫ t, v t ∂seg l s) ∈ D) ∧
    (∫ t, v t ∂seg l r) = y-x ∧
    Integrable (fun s => cost c (a s) (v s)) (seg l r) ∧
    T = ∫ s, cost c (a s) (v s) ∂seg l r

variable {strict : Bool} {c l r T : ℝ} {a : ℝ → ℝ} {D : Set Y} {x y : Y}

theorem Medium.mass (h : Medium c a l r) : 0 < seg l r Set.univ := by
  rw [seg, Measure.restrict_apply_univ,Real.volume_Ioc]
  exact ENNReal.ofReal_pos.mpr (sub_pos.mpr h.forward)

theorem Medium.width_pos (h : Medium c a l r) : 0 < width a l r :=
  integral_pos h.mass h.speed h.positive

theorem Flight.lower (h : Medium c a l r) (p : Flight strict c a l r D x y T) :
    Test strict (rad c (width a l r) (y-x)) ∧ time c a l r (y-x) ≤ T := by
  obtain ⟨v,hv,hr,_,hd,hi,ht⟩ := p
  have he : Integrable (fun t => extra c (a t) (v t)) (seg l r) := by
    apply (hi.sub h.clock).congr
    exact Filter.Eventually.of_forall (fun t => add_sub_cancel_left _ _)
  have hg := average h.gap h.mass h.speed h.positive hv he hr
  rw [hd] at hg
  refine ⟨hg.1,?_⟩
  rw [time,ht]
  unfold cost
  rw [integral_add h.clock he]
  exact add_le_add le_rfl hg.2

/-- The minimizing slope is proportional to the local speed, not a
constant slope in geometric coordinates. -/
def steer (a : ℝ → ℝ) (l r : ℝ) (d : Y) (s : ℝ) :=
  (a s / width a l r) • d

theorem steer_integral (a : ℝ → ℝ) (l r : ℝ) (d : Y) (s : ℝ) :
    (∫ t, steer a l r d t ∂seg l s) = (width a l s / width a l r) • d := by
  unfold steer
  rw [integral_smul_const,integral_div]
  rfl

theorem Medium.fraction (h : Medium c a l r) {s : ℝ} (hs : s ≤ r) :
    width a l s / width a l r ∈ Set.Icc (0:ℝ) 1 := by
  have hm : seg l s ≤ seg l r := Measure.restrict_mono_set _ (Set.Ioc_subset_Ioc le_rfl hs)
  have ha : 0 ≤ᵐ[seg l r] a := h.positive.mono (fun _ h' => h'.le)
  exact ⟨div_nonneg (integral_nonneg_of_ae (ae_mono hm ha)) h.width_pos.le,
    (div_le_one h.width_pos).mpr (integral_mono_measure hm ha h.speed)⟩

theorem steer_cost (h : Medium c a l r) {d : Y} (hf : Test strict (rad c (width a l r) d)) :
    ∀ᵐ t ∂seg l r,
      Test strict (rad c (a t) (steer a l r d t)) ∧
      cost c (a t) (steer a l r d t) =
        base c (a t) + (a t / width a l r) * extra c (width a l r) d := by
  filter_upwards [h.positive] with t ht
  have hp := div_pos ht h.width_pos
  have hs := scale hp h.width_pos c d
  rw [div_mul_cancel₀ _ h.width_pos.ne'] at hs
  rw [steer,cost,hs.1,hs.2]
  exact ⟨⟨mul_nonneg (sq_nonneg _) hf.1,
    fun h' => mul_pos (sq_pos_of_pos hp) (hf.2 h')⟩,rfl⟩

theorem attain (h : Medium c a l r) (hD : Convex ℝ D) (hx : x ∈ D) (hy : y ∈ D)
    (hf : Test strict (rad c (width a l r) (y-x))) :
    Flight strict c a l r D x y (time c a l r (y-x)) := by
  have hs := steer_cost h hf
  have hi := (h.speed.div_const (width a l r)).mul_const (extra c (width a l r) (y-x))
  have he : (fun t => cost c (a t) (steer a l r (y-x) t)) =ᵐ[seg l r]
      (fun t => base c (a t) + (a t / width a l r) * extra c (width a l r) (y-x)) :=
    hs.mono (fun _ ht => ht.2)
  refine ⟨steer a l r (y-x), (h.speed.div_const _).smul_const _,
    hs.mono (fun _ ht => ht.1),?_,?_,(h.clock.add hi).congr he.symm,?_⟩
  · intro s ht
    rw [steer_integral]
    let b := width a l s / width a l r
    have hb := h.fraction ht.2
    rw [show x + b • (y-x) = (1-b) • x + b • y by module]
    exact hD hx hy (sub_nonneg.mpr hb.2) hb.1 (by ring)
  · rw [steer_integral,div_self h.width_pos.ne',one_smul]
  · rw [integral_congr_ae he,integral_add h.clock hi,integral_mul_const,integral_div]
    change time c a l r (y-x) =
      axial c a l r + width a l r / width a l r * extra c (width a l r) (y-x)
    rw [div_self h.width_pos.ne',one_mul,time]

/-- Exact 3D integral point-target theorem for spatially varying speed.
With S the integral of a, A the integral of 1/(W+a), and d the prescribed
transverse displacement, the least time is A + ‖d‖²/(S+√(S²-c‖d‖²)).
Strict controls require a positive discriminant; closed controls only
require nonnegativity. Thus the critical c=0 case reaches every target. -/
theorem point_target (strict : Bool) (h : Medium c a l r) (hD : Convex ℝ D)
    (hx : x ∈ D) (hy : y ∈ D) :
    (Test strict (rad c (width a l r) (y-x)) ↔ ∃ T, Flight strict c a l r D x y T) ∧
    (Test strict (rad c (width a l r) (y-x)) →
      IsLeast {T | Flight strict c a l r D x y T} (time c a l r (y-x))) :=
  ⟨⟨fun hf => ⟨_,attain h hD hx hy hf⟩,fun ⟨_,p⟩ => (p.lower h).1⟩,
   fun hf => ⟨attain h hD hx hy hf,fun _ p => (Flight.lower h p).2⟩⟩

theorem critical (strict : Bool) (h : Medium 0 a l r) (hD : Convex ℝ D)
    (hx : x ∈ D) (hy : y ∈ D) :
    IsLeast {T | Flight strict 0 a l r D x y T}
      (axial 0 a l r + ‖y-x‖^2 / (2 * width a l r)) := by
  have hr : rad 0 (width a l r) (y-x) = width a l r ^ 2 := by simp [rad]
  have hp := sq_pos_of_pos h.width_pos
  have hf : Test strict (rad 0 (width a l r) (y-x)) := hr.symm ▸ ⟨hp.le,fun _ => hp⟩
  have ht := (point_target strict h hD hx hy).2 hf
  rw [time,extra,hr,Real.sqrt_sq h.width_pos.le,← two_mul] at ht
  exact ht

theorem grazing (h : Medium c a l r) (hD : Convex ℝ D) (hx : x ∈ D) (hy : y ∈ D)
    (hg : rad c (width a l r) (y-x) = 0) :
    (¬∃ T, Flight true c a l r D x y T) ∧
    IsLeast {T | Flight false c a l r D x y T} (time c a l r (y-x)) := by
  constructor
  · rintro ⟨_,p⟩
    exact (p.lower h).1.2 rfl |>.ne' <| hg
  · apply (point_target false h hD hx hy).2
    simp [Test,hg]

end ConicImprove.Boundary.Aligned
