import Conic.Clock
import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.Topology.ContinuousMap.Bounded.Basic
import Mathlib.Topology.MetricSpace.Contracting

/-!
# Integral trajectories with measurable controls

A short-slab Picard map acts on bounded continuous paths on [0,1).
The control need not be continuous. Integrability for every continuous
path, a uniform speed bound and a uniform spatial Lipschitz bound
suffice. This avoids assuming a trajectory map in the turning example.
-/
noncomputable section
namespace Conic.Progress.ODE
open MeasureTheory Set Clock
open scoped BoundedContinuousFunction Topology NNReal

theorem null_singleton (t : UnitTime) : volume ({t} : Set UnitTime) = 0 := by
  change (Measure.comap (Subtype.val : UnitTime → ℝ) volume) {t} = 0
  rw [(MeasurableEmbedding.subtype_coe measurableSet_Ico).comap_apply,
    image_singleton, measure_singleton]

variable {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y]

theorem continuous_prefix {v : UnitTime → Y} (hi : Integrable v) :
    Continuous (fun t : UnitTime => ∫ u in Iio t, v u) := by
  let F (t : UnitTime) := (Iio t).indicator v
  have he (t : UnitTime) : (∫ u in Iio t, v u) = ∫ u, F t u :=
    (integral_indicator measurableSet_Iio).symm
  simp_rw [he]
  apply continuous_iff_continuousAt.mpr
  intro t
  refine continuousAt_of_dominated (F := F) (Filter.Eventually.of_forall
    fun _ => hi.aestronglyMeasurable.indicator measurableSet_Iio) ?_ hi.norm ?_
  · refine Filter.Eventually.of_forall fun s => Filter.Eventually.of_forall fun u => ?_
    by_cases h : u ∈ Iio s
    · unfold F; rw [indicator_of_mem h]
    · unfold F; rw [indicator_of_not_mem h, norm_zero]
      exact norm_nonneg _
  · have h : ∀ᵐ u : UnitTime, u ≠ t := by
      rw [ae_iff]
      simpa only [not_not, setOf_eq_eq_singleton] using null_singleton t
    filter_upwards [h] with u hu
    rcases lt_or_gt_of_ne hu with hlt | hlt
    · apply (continuousAt_const (y := v u)).congr_of_eventuallyEq
      filter_upwards [Ioi_mem_nhds hlt] with s hs
      exact indicator_of_mem (show u ∈ Iio s from hs) _
    · apply (continuousAt_const (y := (0:Y))).congr_of_eventuallyEq
      filter_upwards [Iio_mem_nhds hlt] with s hs
      exact indicator_of_not_mem (show u ∉ Iio s from fun h => lt_asymm (show s < u from hs) h) _

structure Bounds (m : Mesh) (F : UnitTime → Y → Y) (V : ℝ) : Prop where
  small : 2 * m.L * m.τ ≤ 1
  pos : 0 ≤ V
  bounded : ∀ t x, ‖F t x‖ ≤ V
  lip : ∀ t x y, ‖F t x - F t y‖ ≤ m.L * ‖x-y‖
  integrable : ∀ f : UnitTime →ᵇ Y, Integrable (fun t => F t (f t))

variable {m : Mesh} {F : UnitTime → Y → Y} {V : ℝ}

namespace Bounds
variable (H : Bounds m F V) (x : Y)
include H

def picard (H : Bounds m F V) (x : Y) (f : UnitTime →ᵇ Y) : UnitTime →ᵇ Y :=
  let v (t : UnitTime) := F t (f t)
  let φ (t : UnitTime) := ∫ u in Iio t, v u
  have bound (t : UnitTime) : ‖φ t‖ ≤ V :=
    Slab.Integrated.prefix_bound H.pos (fun u => H.bounded u (f u)) (Iio t)
  BoundedContinuousFunction.mkOfBound ⟨fun t => x + m.τ • φ t,
    continuous_const.add (continuous_const.smul (continuous_prefix (H.integrable f)))⟩
    (m.τ * (V+V)) (by
      intro s t
      change dist (x + m.τ • φ s) (x + m.τ • φ t) ≤ _
      rw [dist_eq_norm, add_sub_add_left_eq_sub, ← smul_sub, norm_smul_of_nonneg m.time_pos.le]
      exact mul_le_mul_of_nonneg_left ((norm_sub_le _ _).trans
        (add_le_add (bound s) (bound t))) m.time_pos.le)

theorem contracts : ContractingWith (1/2 : ℝ≥0) (H.picard x) := by
  refine ⟨(div_lt_one (by norm_num)).mpr (by norm_num), LipschitzWith.of_dist_le_mul ?_⟩
  intro f g
  apply BoundedContinuousFunction.dist_le_iff_of_nonempty.mpr
  intro t
  change dist (x + m.τ • ∫ u in Iio t, F u (f u))
    (x + m.τ • ∫ u in Iio t, F u (g u)) ≤ _
  rw [dist_eq_norm,add_sub_add_left_eq_sub,← smul_sub,
    ← integral_sub (H.integrable f).integrableOn (H.integrable g).integrableOn,
    norm_smul_of_nonneg m.time_pos.le]
  have he : ∀ u, ‖F u (f u) - F u (g u)‖ ≤ m.L * dist f g := by
    intro u
    apply (H.lip u _ _).trans
    rw [← dist_eq_norm]
    exact mul_le_mul_of_nonneg_left (BoundedContinuousFunction.dist_coe_le_dist u) m.lip_nonneg
  apply (mul_le_mul_of_nonneg_left (Slab.Integrated.prefix_bound
    (mul_nonneg m.lip_nonneg dist_nonneg) he (Iio t)) m.time_pos.le).trans
  push_cast
  linarith only [mul_le_mul_of_nonneg_right H.small (dist_nonneg (x:=f) (y:=g))]

variable [CompleteSpace Y]

def curve (H : Bounds m F V) (x : Y) : UnitTime →ᵇ Y :=
  ContractingWith.fixedPoint _ (H.contracts x)

theorem solves (t : UnitTime) :
    H.curve x t - x = m.τ • ∫ u in Iio t, F u (H.curve x u) := by
  have he : H.picard x (H.curve x) = H.curve x := (H.contracts x).fixedPoint_isFixedPt
  have hh := congrArg (fun q : UnitTime →ᵇ Y => q t) he
  change x + m.τ • (∫ u in Iio t, F u (H.curve x u)) = H.curve x t at hh
  exact sub_eq_iff_eq_add'.mpr hh.symm

end Bounds
end Conic.Progress.ODE
