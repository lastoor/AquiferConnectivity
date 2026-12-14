import ConicImprove.Progress
import Mathlib.Analysis.InnerProductSpace.Continuous
import Mathlib.Tactic.FunProp

/-!
# A fixed affine control ball for spatially varying Darcy directions

Write ∇s = g e, W = a e, with e a unit vector, and let 0 < r < a
be the radius of the physical velocity ball. The normalized pair (d,ℓ)
is the spatial derivative per unit drop in head and the corresponding
elapsed time. Put D = √(a²−r²), z = ⟨e,u⟩. The exact change of variables is

    d = (e + (r/D) (u−z e)) / g,       ℓ = (a + r z) / (D² g).

The entire moving section is parametrized by the *same* three-dimensional
closed control ball ‖u‖ ≤ 1 at every location. The strict physical ball
corresponds to ‖u‖ < 1. This statement uses all elapsed times rather than
discarding the slow branch beforehand. It does not presume that moving
through any such local velocity is optimal.
-/
noncomputable section
namespace Conic.Progress
open Finsler.RegularError Set
open scoped InnerProductSpace

structure Aligned where
  e : E
  g : ℝ
  a : ℝ
  r : ℝ
  unit : ‖e‖ = 1
  gpos : 0 < g
  rpos : 0 < r
  strong : r < a

namespace Aligned
variable (A : Aligned)

def p := A.g • A.e
def W := A.a • A.e
def D := Real.sqrt (A.a^2-A.r^2)

theorem apos : 0 < A.a := A.rpos.trans A.strong
theorem gap : 0 < A.a^2-A.r^2 := sub_pos.mpr
  ((sq_lt_sq₀ A.rpos.le A.apos.le).mpr A.strong)
theorem Dpos : 0 < A.D := Real.sqrt_pos.mpr A.gap
theorem Dsq : A.D^2 = A.a^2-A.r^2 := Real.sq_sqrt A.gap.le

/-- Every nonstagnant scalar-mobility site in the strong regime has
these data, without a continuous choice of transverse frame. -/
def ofDarcy (q : E) (k r : ℝ) (hk : 0 < k) (hr : 0 < r) (hw : r < ‖k • q‖) :
    Aligned :=
  have hq : 0 < ‖q‖ := norm_pos_iff.mpr (by
    intro he; simp [he,not_lt.mpr hr.le] at hw)
  { e := ‖q‖⁻¹ • q
    g := ‖q‖
    a := k * ‖q‖
    r := r
    unit := by rw [norm_smul_of_nonneg (inv_pos.mpr hq).le, inv_mul_cancel₀ hq.ne']
    gpos := hq
    rpos := hr
    strong := by rwa [norm_smul_of_nonneg hk.le] at hw }

theorem ofDarcy_eq (q : E) (k r : ℝ) (hk : 0 < k) (hr : 0 < r) (hw : r < ‖k • q‖) :
    let B := ofDarcy q k r hk hr hw
    B.p = q ∧ B.W = k • q ∧ B.r = r := by
  have hq : 0 < ‖q‖ := (ofDarcy q k r hk hr hw).gpos
  simp only [ofDarcy, p, W, mul_smul, smul_inv_smul₀ hq.ne', and_self]

def z (u : E) : ℝ := ⟪A.e,u⟫_ℝ
def perp (u : E) := u - A.z u • A.e
def offset (x : E × ℝ) := A.g • x.1 - A.e
def coeff (x : E × ℝ) := (A.D^2 * A.g * x.2 - A.a) / A.r

def decode (u : E) : E × ℝ :=
  (A.g⁻¹ • (A.e + (A.r/A.D) • A.perp u), (A.a + A.r*A.z u)/(A.D^2 * A.g))

def encode (x : E × ℝ) : E := (A.D/A.r) • A.offset x + A.coeff x • A.e

theorem orth (u : E) : ⟪A.e,A.perp u⟫_ℝ = 0 := by
  simp only [perp, z, inner_sub_right, real_inner_smul_right,
    real_inner_self_eq_norm_sq, A.unit, one_pow, mul_one, sub_self]

theorem z_abs (u : E) : |A.z u| ≤ ‖u‖ := by
  simpa [A.unit,z] using abs_real_inner_le_norm A.e u

theorem decode_plane (u : E) : ⟪A.p,(A.decode u).1⟫_ℝ = 1 := by
  simp only [p, decode, real_inner_smul_left, real_inner_smul_right,
    inner_add_right, real_inner_self_eq_norm_sq, A.unit, A.orth, mul_zero, add_zero,
    one_pow,mul_one,inv_mul_cancel₀ A.gpos.ne']

theorem decode_pos {u : E} (hu : ‖u‖ ≤ 1) : 0 < (A.decode u).2 := by
  have ht := (abs_le.mp ((A.z_abs u).trans hu)).1
  exact div_pos (by linarith only [mul_le_mul_of_nonneg_left ht A.rpos.le, A.strong])
    (mul_pos (sq_pos_of_pos A.Dpos) A.gpos)

theorem offset_orth {x : E × ℝ} (hx : ⟪A.p,x.1⟫_ℝ = 1) :
    ⟪A.e,A.offset x⟫_ℝ = 0 := by
  rw [p, real_inner_smul_left] at hx
  rw [offset, inner_sub_right, real_inner_smul_right, hx, real_inner_self_eq_norm_sq, A.unit]
  norm_num

theorem z_encode {x : E × ℝ} (hx : ⟪A.p,x.1⟫_ℝ = 1) :
    A.z (A.encode x) = A.coeff x := by
  rw [z, encode, inner_add_right, real_inner_smul_right, real_inner_smul_right,
    A.offset_orth hx, real_inner_self_eq_norm_sq, A.unit]
  ring

theorem perp_encode {x : E × ℝ} (hx : ⟪A.p,x.1⟫_ℝ = 1) :
    A.perp (A.encode x) = (A.D/A.r) • A.offset x := by
  rw [perp,A.z_encode hx,encode,add_sub_cancel_right]

theorem decode_encode {x : E × ℝ} (hx : ⟪A.p,x.1⟫_ℝ = 1) :
    A.decode (A.encode x) = x := by
  have hr := A.rpos.ne'
  have hD := A.Dpos.ne'
  have hg := A.gpos.ne'
  apply Prod.ext
  · change A.g⁻¹ • (A.e + (A.r/A.D) • A.perp (A.encode x)) = x.1
    rw [A.perp_encode hx, smul_smul, show A.r/A.D * (A.D/A.r) = 1 by field_simp,
      one_smul, offset, add_sub_cancel, inv_smul_smul₀ hg]
  · change (A.a + A.r*A.z (A.encode x))/(A.D^2 * A.g) = x.2
    rw [A.z_encode hx, coeff]
    field_simp

theorem encode_decode (u : E) : A.encode (A.decode u) = u := by
  have hr := A.rpos.ne'
  have hD := A.Dpos.ne'
  have hg := A.gpos.ne'
  have he : A.coeff (A.decode u) = A.z u := by
    simp only [coeff, decode]
    field_simp
  rw [encode, he, offset, decode, smul_inv_smul₀ hg, add_sub_cancel_left, smul_smul,
    show A.D/A.r * (A.r/A.D) = 1 by field_simp, one_smul, perp, sub_add_cancel]

theorem split_norm {b : E} (hb : ⟪A.e,b⟫_ℝ = 0) (m n : ℝ) :
    ‖m • b + n • A.e‖^2 = m^2 * ‖b‖^2 + n^2 := by
  rw [norm_add_sq_real, real_inner_smul_left, real_inner_smul_right,
    real_inner_comm A.e b, hb, norm_smul, norm_smul, Real.norm_eq_abs,
    Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, A.unit]
  ring

/-- The quadratic slack transforms by a positive factor. This proves
the closed and strict versions simultaneously. -/
theorem slack {x : E × ℝ} (hx : ⟪A.p,x.1⟫_ℝ = 1) :
    A.r^2 * (‖A.encode x‖^2 - 1) =
    A.D^2 * A.g^2 * (‖x.1 - x.2 • A.W‖^2 - (x.2*A.r)^2) := by
  have hr := A.rpos.ne'
  have hv : A.g • (x.1 - x.2 • A.W) =
      (1:ℝ) • A.offset x + (1-A.g*x.2*A.a) • A.e := by
    unfold offset W
    module
  have h₁ := A.split_norm (A.offset_orth hx) 1 (1-A.g*x.2*A.a)
  rw [← hv, norm_smul_of_nonneg A.gpos.le, mul_pow, one_pow, one_mul] at h₁
  have hv' : A.r • A.encode x =
      A.D • A.offset x + (A.D^2*A.g*x.2-A.a) • A.e := by
    rw [encode, coeff, smul_add, smul_smul, smul_smul, mul_div_cancel₀ _ hr,
      mul_div_cancel₀ _ hr]
  have h₂ := A.split_norm (A.offset_orth hx) A.D (A.D^2*A.g*x.2-A.a)
  rw [← hv',norm_smul_of_nonneg A.rpos.le,mul_pow] at h₂
  calc
    _ = A.D^2 * ‖A.offset x‖^2 + (A.D^2*A.g*x.2-A.a)^2 - A.r^2 := by
      rw [mul_sub, h₂, mul_one]
    _ = A.D^2 * (‖A.offset x‖^2 + (1-A.g*x.2*A.a)^2 - A.g^2 * (x.2*A.r)^2) := by
      rw [A.Dsq]
      ring
    _ = _ := by rw [← h₁]; ring


private theorem scale_nonpos {a b : ℝ} (ha : 0 < a) : a * b ≤ 0 ↔ b ≤ 0 := by
  simpa only [mul_zero] using (show a*b ≤ a*0 ↔ b ≤ 0 from mul_le_mul_iff_of_pos_left ha)

private theorem scale_neg {a b : ℝ} (ha : 0 < a) : a * b < 0 ↔ b < 0 := by
  simpa only [mul_zero] using (show a*b < a*0 ↔ b < 0 from mul_lt_mul_iff_of_pos_left ha)

theorem decode_mem (u : E) : A.decode u ∈ Section A.p A.W A.r ↔ ‖u‖ ≤ 1 := by
  have h := A.slack (A.decode_plane u)
  rw [A.encode_decode u] at h
  have iff (ht : 0 < (A.decode u).2) :
      ‖(A.decode u).1 - (A.decode u).2 • A.W‖ ≤ (A.decode u).2 * A.r ↔ ‖u‖ ≤ 1 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (mul_pos ht A.rpos).le, ← sub_nonpos,
      ← scale_nonpos (mul_pos (sq_pos_of_pos A.Dpos) (sq_pos_of_pos A.gpos)),
      ← h, scale_nonpos (sq_pos_of_pos A.rpos), sub_nonpos,
      ← sq_le_sq₀ (norm_nonneg u) zero_le_one, one_pow]
  exact ⟨fun hx => (iff hx.2.1).mp hx.2.2, fun hu =>
    ⟨A.decode_plane u, A.decode_pos hu, (iff (A.decode_pos hu)).mpr hu⟩⟩

theorem decode_strict (u : E) : A.decode u ∈ StrictSection A.p A.W A.r ↔ ‖u‖ < 1 := by
  have h := A.slack (A.decode_plane u)
  rw [A.encode_decode u] at h
  have iff (ht : 0 < (A.decode u).2) :
      ‖(A.decode u).1 - (A.decode u).2 • A.W‖ < (A.decode u).2 * A.r ↔ ‖u‖ < 1 := by
    rw [← sq_lt_sq₀ (norm_nonneg _) (mul_pos ht A.rpos).le, ← sub_neg,
      ← scale_neg (mul_pos (sq_pos_of_pos A.Dpos) (sq_pos_of_pos A.gpos)),
      ← h, scale_neg (sq_pos_of_pos A.rpos), sub_neg,
      ← sq_lt_sq₀ (norm_nonneg u) zero_le_one, one_pow]
  exact ⟨fun hx => (iff hx.2.1).mp hx.2.2, fun hu =>
    ⟨A.decode_plane u, A.decode_pos hu.le, (iff (A.decode_pos hu.le)).mpr hu⟩⟩

theorem closed_image :
    Section A.p A.W A.r = A.decode '' Metric.closedBall (0:E) 1 := by
  ext x
  constructor
  · intro hx
    refine ⟨A.encode x, ?_, A.decode_encode hx.1⟩
    rw [Metric.mem_closedBall, dist_zero_right, ← A.decode_mem, A.decode_encode hx.1]
    exact hx
  · rintro ⟨u,hu,rfl⟩
    exact (A.decode_mem _).mpr (by simpa using hu)

theorem strict_image :
    StrictSection A.p A.W A.r = A.decode '' Metric.ball (0:E) 1 := by
  ext x
  constructor
  · intro hx
    refine ⟨A.encode x, ?_, A.decode_encode hx.1⟩
    rw [Metric.mem_ball, dist_zero_right, ← A.decode_strict, A.decode_encode hx.1]
    exact hx
  · rintro ⟨u,hu,rfl⟩
    exact (A.decode_strict _).mpr (by simpa using hu)

theorem decode_continuous : Continuous A.decode := by
  unfold decode perp z
  fun_prop

theorem compact : IsCompact (Section A.p A.W A.r) := by
  rw [A.closed_image]
  exact (isCompact_closedBall _ _).image A.decode_continuous

theorem affine (u v : E) {a b : ℝ} (hab : a+b = 1) :
    A.decode (a • u + b • v) = a • A.decode u + b • A.decode v := by
  have hz : A.z (a • u + b • v) = a*A.z u + b*A.z v := by
    simp only [z,inner_add_right,real_inner_smul_right]
  apply Prod.ext
  · simp only [decode,perp,hz,Prod.fst_add,Prod.smul_fst]
    rw [show b = 1-a by linarith only [hab]]
    module
  · simp only [decode,hz,Prod.snd_add,Prod.smul_snd,smul_eq_mul]
    rw [show b = 1-a by linarith only [hab]]
    ring

theorem convex : Convex ℝ (Section A.p A.W A.r) := by
  rw [A.closed_image]
  rintro _ ⟨u,hu,rfl⟩ _ ⟨v,hv,rfl⟩ a b ha hb hab
  exact ⟨_, convex_closedBall (0:E) 1 hu hv ha hb hab, A.affine u v hab⟩

/-- This contraction uses the same control operation at every spatial
location, including when the local unit vector rotates. Equality holds
for cost as well as drift, before minimizing over elapsed times. -/
theorem inward {u : E} (hu : ‖u‖ ≤ 1) {ε : ℝ} (he : 0 < ε) (hle : ε ≤ 1) :
    A.decode ((1-ε) • u) ∈ StrictSection A.p A.W A.r ∧
      A.decode ((1-ε) • u) = (1-ε) • A.decode u + ε • A.decode 0 := by
  constructor
  · rw [A.decode_strict,norm_smul_of_nonneg (sub_nonneg.mpr hle)]
    linarith only [he,mul_le_mul_of_nonneg_left hu (sub_nonneg.mpr hle)]
  · simpa only [smul_zero,add_zero] using A.affine u 0 (sub_add_cancel 1 ε)

end Aligned
end Conic.Progress
