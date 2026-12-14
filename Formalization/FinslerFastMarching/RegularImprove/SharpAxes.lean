import RegularImprove.SharpGrid

/-! # Axial boundary allowance and the bucket-scan cap -/
noncomputable section
namespace Finsler.Regular.SharpGrid
open Finsler.Geometry Finsler.RegularError Triangles
open Finsler.StencilCount.Snap
open scoped Classical InnerProductSpace
variable (B : SharpGrid)

theorem axial_action {i : B.Site} (hi : B.active i) (k : Fin 3) (b : Bool) :
    ∃ (a : FaceAction Record) (r : Fin 3), B.grid.admissible i a ∧
      B.grid.w i a = B.h • Cube.normal k b ∧
      B.grid.z i a r = B.h • Cube.normal k b ∧
      (∀ j, 0 < B.grid.p i a j → j = r) ∧
      (∀ v, B.grid.avg i a v = v (B.grid.next i a r)) := by
  obtain ⟨f,hf,r,he⟩ := (B.cert hi).axes k b
  let p : Weights := fun j => if j = r then 1 else 0
  have hp : Simplex p := ⟨fun j => by simp [p]; split <;> norm_num, by simp [p]⟩
  have hz : B.grid.z i (f,p) r = B.h • Cube.normal k b := by
    change B.pos (B.neighbor i f r) - B.pos i = _
    rw [B.displacement hi hf, he]
  refine ⟨(f,p),r,⟨hf,hp⟩,?_,hz,?_,?_⟩
  · change (∑ j, p j • B.grid.z i (f,p) j) = _
    simp [p, ite_smul, show B.grid.z i (f,fun j => if j = r then 1 else 0) r =
      B.h • Cube.normal k b from hz]
  · intro j hj
    change 0 < p j at hj
    by_contra h
    simp [p,h] at hj
  · intro v
    change (∑ j, p j * v (B.neighbor i f j)) = v (B.neighbor i f r)
    simp [p,ite_mul]

theorem axis_given_range {α width : ℝ}
    (range : ∀ x ∈ B.input.Ω, α ≤ x 0 ∧ x 0 ≤ α + width) :
    Axis B.grid B.h width := by
  refine ⟨fun i => B.pos i 0, α, ?_⟩
  intro i hi
  obtain ⟨a,r,ha,hw,hz,_,hav⟩ := B.axial_action hi 0 true
  obtain ⟨hl,hu⟩ := range _ hi
  refine ⟨hl,hu,B.grid.next i a r,?_,a,ha,?_,hav⟩
  · have hx := congrArg (fun z : E => z 0) hz
    change (B.pos (B.grid.next i a r) - B.pos i) 0 = (B.h • Cube.normal 0 true) 0 at hx
    simp [Cube.normal,Cube.sign] at hx
    linarith only [hx]
  · rw [hw,norm_smul,Real.norm_of_nonneg B.positive.le,Cube.normal_unit,mul_one]

theorem has_range (H : Data) :
    ∃ α width : ℝ, 0 ≤ width ∧ ∀ x ∈ H.Ω, α ≤ x 0 ∧ x 0 ≤ α + width := by
  obtain ⟨R,hR⟩ := H.bounded.subset_closedBall (0 : E)
  refine ⟨-|R|,2*|R|,by positivity,?_⟩
  intro x hx
  have hn : ‖x‖ ≤ R := by simpa only [Metric.mem_closedBall,dist_zero_right] using hR hx
  have hc := (PiLp.norm_apply_le x (0 : Fin 3)).trans (hn.trans (le_abs_self R))
  rw [Real.norm_eq_abs,abs_le] at hc
  exact ⟨hc.1,by linarith only [hc.2]⟩

theorem box_shield (box : Cartesian.IsBox B.input.body) :
    B.grid.Shield B.input.gauge (B.input.M * B.h) := by
  intro y _ hy
  obtain ⟨k,b,h⟩ := Cartesian.box_normal box y hy
  refine ⟨Cube.normal k b,Cube.normal_unit _ _,fun _ hi => h _ hi,?_⟩
  intro i hi
  obtain ⟨a,r,ha,hw,hz,hj,_⟩ := B.axial_action hi k b
  refine ⟨a,ha,⟨B.h,B.positive,hw⟩,?_⟩
  intro j hp
  rw [hj j hp,hz,real_inner_smul_right,real_inner_self_eq_norm_sq,Cube.normal_unit]
  simp [Data.gauge]

def costBins (w : ℝ) : ℕ := ⌊32*(B.input.M/B.input.m)*(1+w/B.h)⌋₊ + 1

theorem scan_bound {u : B.Site → ℝ} (s : B.grid.Solves B.input.gauge u)
    {α w : ℝ} (hw : 0 ≤ w) (hr : ∀ x ∈ B.input.Ω, α ≤ x 0 ∧ x 0 ≤ α + w) (i : B.Site) :
    0 ≤ bucket (B.h*(B.input.m/32)) (u i) ∧
    bucket (B.h*(B.input.m/32)) (u i) < (B.costBins w : ℤ) := by
  have hgap : 0 < B.h*(B.input.m/32) := mul_pos B.positive (div_pos B.input.mpos (by norm_num))
  have hx := bins_exact hgap (s.nonneg i) (axial_cap s (B.axis_given_range hr) B.positive hw i)
  have he : B.input.gauge.M * (w+B.h) / (B.h * (B.input.m/32)) =
      32*(B.input.M/B.input.m)*(1+w/B.h) := by
    change B.input.M * (w+B.h) / (B.h * (B.input.m/32)) = _
    have hm := B.input.mpos
    have hh := B.positive
    field_simp
    ring
  rwa [bins,he] at hx

def factor (ρ w : ℝ) (c : ℕ) : ℝ :=
  2 + 4*(1865493510 * Real.sqrt (B.input.M/B.input.m))*(1+c) + 32*(B.input.M/B.input.m)*(1+w/ρ)

theorem node_lower {x : E} {ρ : ℝ} (hr : 0 < ρ)
    (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) (hh : B.h ≤ ρ)
    (W : Finset B.Site) (hw : ∀ i, B.active i → i ∈ W) :
    (⌊ρ / B.h⌋₊ + 1)^3 ≤ W.card := by
  let S : Finset B.baseGrid.Site := Finset.univ.filter B.baseGrid.active
  have hl := B.baseGrid.node_lower hr hb hh S (fun i hi => Finset.mem_filter.mpr ⟨Finset.mem_univ i,hi⟩)
  have hmem (i : S) : i.val.index ∈ B.baseGrid.interior := (Finset.mem_filter.mp i.property).2
  let code : S → W := fun i => ⟨⟨i.val.index,Or.inl (hmem i)⟩,hw _ (hmem i)⟩
  have hc : Function.Injective code := by
    intro i j he
    have hij : i.val.index = j.val.index := congrArg (fun k : W => k.val.index) he
    apply Subtype.ext
    generalize i.val = a at hij ⊢
    generalize j.val = b at hij ⊢
    cases a
    cases b
    simp only at hij
    subst_vars
    rfl
  have hle := Fintype.card_le_of_injective code hc
  rw [Fintype.card_coe,Fintype.card_coe] at hle
  exact le_trans hl hle

theorem scan_linear {x : E} {ρ w : ℝ} (hr : 0 < ρ) (hw : 0 ≤ w)
    (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) (hh : B.h ≤ ρ)
    (W : Finset B.Site) (hmem : ∀ i, B.active i → i ∈ W) :
    (B.costBins w : ℝ) ≤ (1 + 32*(B.input.M/B.input.m)*(1+w/ρ)) * W.card := by
  have hN := le_trans (Nat.le_self_pow (by decide : (3:ℕ) ≠ 0) _) (B.node_lower hr hb hh W hmem)
  have hN1 : 1 ≤ (W.card : ℝ) := by exact_mod_cast (show 1 ≤ W.card by omega)
  have hstep := B.positive
  have hf : ρ/B.h ≤ W.card := ((Nat.floor_lt (div_nonneg hr.le hstep.le)).mp hN).le
  have hm := B.input.mpos
  have hM := lt_of_lt_of_le hm B.input.order
  have hq : 0 ≤ 32*(B.input.M/B.input.m) := by positivity
  have h1 : w / B.h ≤ w / ρ * W.card := by
    have he : w / B.h = w / ρ * (ρ/B.h) := by field_simp
    rw [he]
    exact mul_le_mul_of_nonneg_left hf (div_nonneg hw hr.le)
  have h3 := mul_le_mul_of_nonneg_left (add_le_add hN1 h1) hq
  have hfloor := Nat.floor_le (by positivity : 0 ≤ 32*(B.input.M/B.input.m)*(1+w/B.h))
  unfold costBins
  rw [Nat.cast_add,Nat.cast_one]
  linarith only [hN1,h3,hfloor]

end Finsler.Regular.SharpGrid
end
