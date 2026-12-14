import RegularImprove.NormalizeTriangle
import RegularImprove.StencilBase

/-! # Affine normalization of an actual signed cube-face chart

A layer `t ≤ F ≤ 9t/8` of the square is thickened to the closed
convex set `K = {x : ‖x‖ ≤ 2, F(chart x) ≤ 7t/6}`. Its guard band
has width at least `16d` for `d = t/(1024 M)`. Therefore the layer
lies in the homothet of K of factor `1 - 257d/256` about *any* center
in K. A maximal area triangle supplies a center, an affine frame and
a uniformly well-conditioned planar gauge, without requiring any
regularity besides the original gauge bounds.
-/
noncomputable section
namespace Finsler.StencilCount
open Finsler.Geometry Finsler.Geometry.Cube

namespace Normalization
variable {F : E → ℝ} {m M t : ℝ} {i : Fin 3} {b : Bool}

/-- Linear part of a signed face chart. -/
def lift2 (i : Fin 3) (b : Bool) : Plane →ₗ[ℝ] E where
  toFun x := chart i b (x 0) (x 1) - chart i b 0 0
  map_add' x y := by
    apply swap_ext i
    intro j
    simp only [PiLp.sub_apply, PiLp.add_apply, chart_apply]
    fin_cases j <;> simp
  map_smul' a x := by
    apply swap_ext i
    intro j
    simp only [PiLp.sub_apply, PiLp.smul_apply, RingHom.id_apply, smul_eq_mul, chart_apply]
    fin_cases j <;> simp

def embed (i : Fin 3) (b : Bool) (x : Plane) := chart i b (x 0) (x 1)

lemma embed_add (i : Fin 3) (b : Bool) (x y : Plane) :
    embed i b (x+y) = embed i b x + lift2 i b y := by
  change chart i b ((x+y) 0) ((x+y) 1) =
    chart i b (x 0) (x 1) + (chart i b (y 0) (y 1) - chart i b 0 0)
  apply swap_ext i
  intro j
  simp only [PiLp.sub_apply, PiLp.add_apply, chart_apply]
  fin_cases j <;> simp

lemma embed_convex (i : Fin 3) (b : Bool) (x y : Plane) {a r : ℝ} (h : a+r=1) :
    embed i b (a • x + r • y) = a • embed i b x + r • embed i b y := by
  apply swap_ext i
  intro j
  simp only [embed, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, chart_apply]
  fin_cases j <;> simp
  rw [← add_mul, h, one_mul]

lemma embed_continuous (i : Fin 3) (b : Bool) : Continuous (embed i b) := by
  have he : embed i b = fun x => embed i b 0 + lift2 i b x := by
    funext x
    rw [← embed_add, zero_add]
  rw [he]
  exact continuous_const.add (lift2 i b).continuous_of_finiteDimensional

lemma gauge_continuous (hg : GaugeBounds F m M) : Continuous F := by
  have hl : LipschitzWith ⟨M,hg.upper_pos.le⟩ F := by
    apply lipschitzWith_iff_norm_sub_le.mpr
    intro x y
    rw [Real.norm_eq_abs, abs_le]
    have h := hg.shift y x
    rw [norm_sub_rev y x] at h
    change - (M * ‖x-y‖) ≤ F x - F y ∧ F x - F y ≤ M * ‖x-y‖
    constructor <;> linarith only [h,hg.shift x y]
  exact hl.continuous

def sublevel (F : E → ℝ) (i : Fin 3) (b : Bool) (t : ℝ) : Set Plane :=
  Metric.closedBall 0 2 ∩ {x | F (embed i b x) ≤ 7*t/6}

lemma compact_sublevel (hg : GaugeBounds F m M) (i : Fin 3) (b : Bool) (t : ℝ) :
    IsCompact (sublevel F i b t) :=
  (isCompact_closedBall _ _).inter_right
    (isClosed_le ((gauge_continuous hg).comp (embed_continuous i b)) continuous_const)

lemma convex_sublevel (hg : GaugeBounds F m M) (i : Fin 3) (b : Bool) (t : ℝ) :
    Convex ℝ (sublevel F i b t) := by
  apply (convex_closedBall (0:Plane) 2).inter
  intro x hx y hy a r ha hr h
  change F (embed i b x) ≤ 7*t/6 at hx
  change F (embed i b y) ≤ 7*t/6 at hy
  change F (embed i b (a • x + r • y)) ≤ 7*t/6
  rw [embed_convex i b x y h]
  refine (hg.sub _ _).trans ?_
  rw [hg.hom a ha, hg.hom r hr]
  exact (add_le_add (mul_le_mul_of_nonneg_left hx ha) (mul_le_mul_of_nonneg_left hy hr)).trans
    (by rw [← add_mul,h,one_mul])

lemma sublevel_radius {x : Plane} (hx : x ∈ sublevel F i b t) : ‖x‖ ≤ 2 := by
  simpa [Metric.mem_closedBall, dist_eq_norm] using hx.1

lemma layer_preimage {x : E} (hx : Layer F (ChartSet i b) t x) :
    ∃ u : Plane, ‖u‖ ≤ 3/2 ∧ embed i b u = x := by
  obtain ⟨a,c,ha,hc,h⟩ := hx.1
  refine ⟨!₂[a,c],?_,h⟩
  apply (sq_le_sq₀ (norm_nonneg _) (by norm_num : (0:ℝ) ≤ 3/2)).mp
  rw [norm_plane]
  have ha' := (sq_le_sq₀ (abs_nonneg _) zero_le_one).mpr ha
  have hc' := (sq_le_sq₀ (abs_nonneg _) zero_le_one).mpr hc
  rw [sq_abs] at ha' hc'
  simp
  linarith

lemma layer_cap (hg : GaugeBounds F m M) {x : E} (hx : Layer F (ChartSet i b) t x) :
    t ≤ 2*M := by
  obtain ⟨a,c,ha,hc,h⟩ := hx.1
  have hr : ‖x‖ ≤ 2 := by
    rw [← h]
    exact (chart_norm ha hc).trans (by
      apply Real.sqrt_le_iff.mpr
      norm_num)
  exact hx.2.1.trans ((hg.hi x).trans (by
    rw [mul_comm (2:ℝ)]; exact mul_le_mul_of_nonneg_left hr hg.upper_pos.le))

lemma guard (hg : GaugeBounds F m M) (ht : 0 < t) (htop : t ≤ 2*M)
    {x y : Plane} (hx : ‖x‖ ≤ 3/2) (hf : F (embed i b x) ≤ 9*t/8)
    (hy : ‖y-x‖ ≤ 16 * (t / (1024*M))) :
    y ∈ sublevel F i b t := by
  have hM := hg.upper_pos
  have hsmall : 16 * (t / (1024*M)) ≤ 1/2 := by
    rw [← mul_div_assoc, div_le_iff₀ (by positivity : 0 < 1024*M)]
    linarith
  refine ⟨?_,?_⟩
  · rw [Metric.mem_closedBall, dist_eq_norm, sub_zero]
    have h := norm_add_le (y-x) x
    rw [sub_add_cancel] at h
    linarith only [h,hx,hy,hsmall]
  · have ed : ‖embed i b y - embed i b x‖ ≤ 2 * ‖y-x‖ := by
      have hc : ∀ j, |y j - x j| ≤ ‖y-x‖ := fun j => by
        rw [← Real.norm_eq_abs]; exact PiLp.norm_apply_le (y-x) j
      exact (chart_dist (i:=i) (b:=b) (norm_nonneg _) (hc 0) (hc 1)).trans
        (mul_le_mul_of_nonneg_right (Real.sqrt_le_iff.mpr (by norm_num)) (norm_nonneg _))
    refine (hg.shift _ (embed i b x)).trans ?_
    have hbound := mul_le_mul_of_nonneg_left
      (ed.trans (mul_le_mul_of_nonneg_left hy (by norm_num : (0:ℝ) ≤ 2))) hM.le
    rw [show M * (2 * (16 * (t / (1024*M)))) = t/32 by field_simp; ring] at hbound
    linarith only [hf,hbound,ht]

lemma thick (hg : GaugeBounds F m M) (ht : 0 < t)
    (hn : ∃ x, Layer F (ChartSet i b) t x) :
    ∃ a ∈ sublevel F i b t, ∃ v ∈ sublevel F i b t, ∃ w ∈ sublevel F i b t, area a v w ≠ 0 := by
  obtain ⟨x,hx⟩ := hn
  obtain ⟨a,ha,rfl⟩ := layer_preimage hx
  let d := t / (1024*M)
  have hM := hg.upper_pos
  have hd : 0 < d := by unfold d; positivity
  have within : ∀ v : Plane, ‖v‖ ≤ d → (a + v) ∈ sublevel F i b t := by
    intro v hv
    apply guard hg ht (layer_cap hg hx) ha hx.2.2
    rw [add_sub_cancel_left]
    change ‖v‖ ≤ 16*d
    linarith
  have ha' : a ∈ sublevel F i b t := by simpa using within 0 (by simp [hd.le])
  refine ⟨a, ha', a+!₂[d,0], within _ ?_, a+!₂[0,d], within _ ?_, ?_⟩
  · apply (sq_le_sq₀ (norm_nonneg _) hd.le).mp
    rw [norm_plane]; simp
  · apply (sq_le_sq₀ (norm_nonneg _) hd.le).mp
    rw [norm_plane]; simp
  · simp [area,hd.ne']

/-- Enlargement about an arbitrary center of K stays in K when starting
on the layer. This is the source of the normalized dilation gap. -/
lemma inner_guard (hg : GaugeBounds F m M) (ht : 0 < t) (htop : t ≤ 2*M)
    (B : Frame (sublevel F i b t)) {x : Plane} (hx : ‖x‖ ≤ 3/2)
    (hf : F (embed i b x) ≤ 9*t/8) :
    ∃ y, gauge B.normalized y ≤ 1-257*(t/(1024*M))/256 ∧ B.p + B.A y = x := by
  let d := t / (1024*M)
  let q := 257*d/256
  let a := q/(1-q)
  have hM := hg.upper_pos
  have hd : 0 < d := by unfold d; positivity
  have hd₀ : d ≤ 1/512 := by
    unfold d
    rw [div_le_iff₀ (by positivity : 0 < 1024*M)]
    linarith
  have hq : 0 < q := by unfold q; positivity
  have hq₁ : q ≤ 1/2 := by unfold q; linarith
  have hq₂ : q ≤ 2*d := by unfold q; linarith
  have hρ : 0 < 1-q := by linarith
  have ha : 0 ≤ a := div_nonneg hq.le hρ.le
  have ha' : a ≤ 4*d := by
    apply (div_le_iff₀ hρ).mpr
    nlinarith only [hd,hq₁,hq₂]
  let w := x + a • (x-B.p)
  have hw : w ∈ sublevel F i b t := by
    apply guard hg ht htop hx hf
    have hl : ‖x-B.p‖ ≤ 4 := (norm_sub_le _ _).trans
      (by linarith only [hx,sublevel_radius B.center_mem])
    unfold w
    rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ha]
    change a * ‖x-B.p‖ ≤ 16*d
    exact (mul_le_mul ha' hl (norm_nonneg _) (by positivity)).trans (by linarith)
  obtain ⟨v,hv⟩ := B.onto w
  refine ⟨(1-q) • v,?_,?_⟩
  · have hmem : v ∈ B.normalized := by change B.p + B.A v ∈ sublevel F i b t; rwa [hv]
    rw [gauge_smul_of_nonneg hρ.le,smul_eq_mul]
    exact mul_le_of_le_one_right hρ.le (gauge_le_one_of_mem hmem)
  · have hAv : B.A v = w - B.p := by rw [← hv]; abel
    rw [map_smul,hAv]
    have haeq : (1-q)*a = q := mul_div_cancel₀ _ hρ.ne'
    unfold w
    rw [smul_sub, smul_add, smul_smul, haeq]
    module

end Normalization
open Normalization

/-- Discharge the chart normalization hypothesis from *only* gauge bounds
and nonempty layer data. The affine map lands in the signed face plane,
though the sublevel may spill outside the unit square before clipping. -/
theorem normalize_chart {F : E → ℝ} {m M : ℝ} (hg : GaugeBounds F m M)
    (i : Fin 3) (b : Bool) (t : ℝ) (ht : m ≤ t) (hn : ∃ x, Layer F (ChartSet i b) t x) :
    ∃ N : Section F (ChartSet i b) t M, ∀ y, ∃ u v : ℝ, chart i b u v = N.c + N.L y := by
  have ht' := hg.positive.trans_le ht
  have hc := compact_sublevel hg i b t
  have hv := convex_sublevel hg i b t
  obtain ⟨B⟩ := frame_exists hc hv (thick hg ht' hn)
  have htop := layer_cap hg hn.choose_spec
  have hM := hg.upper_pos
  let N : Section F (ChartSet i b) t M := {
    G := gauge B.normalized
    c := embed i b B.p
    L := (lift2 i b).comp B.A
    d := t/(1024*M)
    scale := le_rfl
    small := by rw [div_le_iff₀ (by positivity : 0 < 1024*M)]; linarith
    bounds := B.normalized_bounds hv
    outer := by
      intro y hy
      rw [LinearMap.comp_apply, ← embed_add]
      exact (B.normalized_outer hc.isClosed hv y hy).2
    inner := by
      intro x hx
      obtain ⟨u,hu,rfl⟩ := layer_preimage hx
      obtain ⟨y,hy,hv⟩ := inner_guard hg ht' htop B hu hx.2.2
      exact ⟨y,hy, by rw [LinearMap.comp_apply, ← embed_add, hv]⟩
  }
  refine ⟨N, fun y => ⟨(B.p+B.A y) 0,(B.p+B.A y) 1, ?_⟩⟩
  exact embed_add i b B.p (B.A y)

end Finsler.StencilCount
end
