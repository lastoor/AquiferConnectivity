import Regular.Axes

/-! # Explicit linear event count at fixed anisotropy

For a fixed open body and K fixed independently of the mesh spacing, prove
the direct-index scan is absorbed by the number of outputs for all sufficiently
fine grids. This uses an actual injection of integer triples into interior nodes.
-/
noncomputable section
namespace Finsler.Regular.Cartesian
open Finsler.Geometry Finsler.RegularError Triangles
variable {D : Domain} (B : Cartesian D)

/-- A fixed nonempty open body always supplies a positive radius ρ. -/
theorem inner_ball (hd : D.inside.Nonempty) :
    ∃ (x : E) (ρ : ℝ), 0 < ρ ∧ Metric.ball x (2 * ρ) ⊆ D.inside := by
  obtain ⟨x,hx⟩ := hd
  obtain ⟨ε,hε,hball⟩ := Metric.isOpen_iff.mp D.isOpen x hx
  exact ⟨x,ε/2,half_pos hε,by rwa [mul_div_cancel₀ _ (by norm_num : (2:ℝ) ≠ 0)]⟩

/-- Lower bound independent of how the exterior halo is allocated. -/
theorem node_lower {x : E} {ρ : ℝ} (hr : 0 < ρ)
    (hb : Metric.ball x (2*ρ) ⊆ D.inside) (hh : B.h ≤ ρ)
    (W : Finset B.Site) (hw : ∀ i, B.active i → i ∈ W) :
    (⌊ρ / B.h⌋₊ + 1)^3 ≤ W.card := by
  let n := ⌊ρ / B.h⌋₊ + 1
  let encode (z : Fin 3 → Fin n) : Index3 :=
    fun j => ⌊x j / B.h⌋ + ((z j).val : ℤ)
  have inside (z : Fin 3 → Fin n) : B.point (encode z) ∈ D.inside := by
    apply hb
    rw [Metric.mem_ball,dist_eq_norm]
    have hcl : ∀ j, |(B.point (encode z) - x) j| ≤ ρ := by
      intro j
      have h1 : (⌊x j / B.h⌋ : ℝ) * B.h ≤ x j :=
        (le_div_iff₀ B.hpos).mp (Int.floor_le _)
      have h2 : x j < ((⌊x j / B.h⌋ : ℝ) + 1) * B.h :=
        (div_lt_iff₀ B.hpos).mp (Int.lt_floor_add_one _)
      have hk : (z j).val ≤ ⌊ρ / B.h⌋₊ := Nat.le_of_lt_succ (z j).isLt
      have h3 : ((z j).val : ℝ) * B.h ≤ ρ :=
        (le_div_iff₀ B.hpos).mp (le_trans (Nat.cast_le.mpr hk) (Nat.floor_le
          (div_nonneg hr.le B.hpos.le)))
      have h4 : 0 ≤ ((z j).val : ℝ) * B.h := mul_nonneg (Nat.cast_nonneg _) B.hpos.le
      rw [PiLp.sub_apply, point_apply, abs_le]
      unfold encode
      push_cast
      constructor <;> linarith only [h1,h2,h3,h4,hh]
    have hsq : Real.sqrt 3 < 2 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
    exact lt_of_le_of_lt (Cube.norm_bound hr.le hcl) (mul_lt_mul_of_pos_right hsq hr)
  let code : (Fin 3 → Fin n) → ↥W := fun z =>
    ⟨⟨encode z, Or.inl (inside z)⟩, hw _ (inside z)⟩
  have hinj : Function.Injective code := by
    intro a b h
    have h' : encode a = encode b := congrArg (fun i : ↥W => i.1.index) h
    funext j
    exact Fin.ext (Int.natCast_inj.mp (add_left_cancel (congrFun h' j)))
  simpa [Fintype.card_fun,n] using Fintype.card_le_of_injective code hinj

def nfaces (K : ℕ) := 48 * K ^ 2

def numberOfBins (Q : Gauge D) : ℕ :=
  bins (B.h*(Q.m/2)) (Q.M * D.r + Q.M * B.radius)

def scanFactor (Q : Gauge D) (ρ : ℝ) : ℝ :=
  1 + 2*(Q.M/Q.m)*(D.r/ρ + Real.sqrt 3 * B.K)

/-- The scan factor is fixed in h. In fact the inverse mesh term alone is
at most a constant times the cube root of N; the coarser linear bound
suffices for the total event count. -/
theorem scan_linear (Q : Gauge D) {x : E} {ρ : ℝ} (hr : 0 < ρ)
    (hb : Metric.ball x (2*ρ) ⊆ D.inside) (hh : B.h ≤ ρ)
    (W : Finset B.Site) (hw : ∀ i, B.active i → i ∈ W) :
    (B.numberOfBins Q : ℝ) ≤ B.scanFactor Q ρ * W.card := by
  have hN := le_trans (Nat.le_self_pow (by decide : (3:ℕ) ≠ 0) _) (B.node_lower hr hb hh W hw)
  have hN1 : 1 ≤ (W.card : ℝ) := by exact_mod_cast (show 1 ≤ W.card by omega)
  have hf : ρ/B.h ≤ W.card :=
    ((Nat.floor_lt (div_nonneg hr.le B.hpos.le)).mp hN).le
  have hM := Q.Mpos
  have hm := Q.mpos
  have hstep := B.hpos
  have hq : 0 ≤ 2*(Q.M/Q.m) := by positivity
  have h1 : D.r / B.h ≤ D.r / ρ * W.card := by
    have he : D.r / B.h = D.r / ρ * (ρ/B.h) := by field_simp
    rw [he]
    exact mul_le_mul_of_nonneg_left hf (div_nonneg D.radius_nonneg hr.le)
  have h2 : Real.sqrt 3 * B.K ≤ Real.sqrt 3 * B.K * W.card :=
    le_mul_of_one_le_right (by positivity) hN1
  have h3 := mul_le_mul_of_nonneg_left (add_le_add h1 h2) hq
  have hnn := add_nonneg (mul_nonneg hM.le D.radius_nonneg) (mul_nonneg hM.le B.radius_pos.le)
  have hfloor := Nat.floor_le (div_nonneg hnn (mul_pos B.hpos (half_pos hm)).le)
  have eq : (Q.M * D.r + Q.M * B.radius) / (B.h * (Q.m / 2)) =
      2*(Q.M/Q.m) * (D.r/B.h + Real.sqrt 3*B.K) := by
    unfold radius
    field_simp
    ring
  rw [eq] at hfloor
  unfold numberOfBins bins scanFactor
  rw [eq, Nat.cast_add, Nat.cast_one]
  linarith only [hN1,h3,hfloor]

def linearFactor (Q : Gauge D) (ρ : ℝ) (c : ℕ) : ℝ :=
  1 + 4*(nfaces B.K : ℝ)*(1+c) + B.scanFactor Q ρ

/-- Two-sided linear event count for any legal execution. The coefficient
is explicit and independent of the mesh spacing h when K, Q, ρ and the
unit oracle cost c are fixed. -/
theorem linear_work (Q : Gauge D) (hs : Subadditive Q) (hk : 4 * Q.M ≤ Q.m * B.K)
    {x : E} {ρ : ℝ} (hr : 0 < ρ) (hb : Metric.ball x (2*ρ) ⊆ D.inside) (hh : B.h ≤ ρ)
    (c : ℕ) {L : List B.Site} {U : B.Site → ℝ}
    (run : let P := march B.grid Q (bucket (B.h*(Q.m/2)))
           P.Run P.interior 0 L U) :
    let W := (march B.grid Q (bucket (B.h*(Q.m/2)))).interior
    let cost := (B.triangles Q hs hk).work W L c (B.numberOfBins Q)
    W.card ≤ cost ∧ (cost : ℝ) ≤ B.linearFactor Q ρ c * W.card := by
  let W := (march B.grid Q (bucket (B.h*(Q.m/2)))).interior
  have hf : ∀ i, B.active i → i ∈ W := fun _ hi => mem_interior.mpr hi
  have hb' := B.scan_linear Q hr hb hh W hf
  obtain ⟨hl,hu⟩ := (B.triangles Q hs hk).work_bounds run c (B.numberOfBins Q)
  refine ⟨hl,le_trans (Nat.cast_le.mpr hu) ?_⟩
  rw [B.count]
  push_cast
  unfold linearFactor nfaces
  push_cast
  dsimp only [W] at hb' ⊢
  linarith only [hb']

end Finsler.Regular.Cartesian
end
