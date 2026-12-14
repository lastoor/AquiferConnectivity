import StencilCount.Band

/-!
# A proved nonconforming inset cover with a square-root face bound

Instead of overlaying nested polygons, use narrow, slightly overlapping
radial bands. The trapezoids in each band are explicitly split into two
triangles. Overlap is immaterial for a minimum over face actions. The
constants below are conservative counts, not recommended implementation
parameters.
-/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section
open scoped Classical
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def depth (d : ℝ) (j : ℕ) := d * (129/128)^j

lemma band_scales {d : ℝ} (hd : 0 < d) (hd1 : d ≤ 1/2) :
    ∃ n : ℕ, 64/65 ≤ depth d n ∧ depth d n < 1 := by
  obtain ⟨k,h₁,h₂⟩ := exists_nat_pow_near
    (show 1 ≤ (64/65)/d by rw [le_div_iff₀ hd]; linarith) (by norm_num : (1:ℝ) < 129/128)
  rw [le_div_iff₀ hd] at h₁
  rw [div_lt_iff₀ hd] at h₂
  refine ⟨k+1, ?_, ?_⟩
  · unfold depth
    linarith only [h₂]
  · unfold depth
    rw [pow_succ]
    linarith only [h₁]

lemma band_index {d ρ : ℝ} (hd : 0 < d) (hr : 0 ≤ ρ)
    (hhi : ρ ≤ 1 - 257*d/256) {n : ℕ} (hn : 64/65 ≤ depth d n) :
    ∃ j ≤ n, 1 - 65*depth d j/64 ≤ ρ ∧ ρ ≤ 1 - 257*depth d j/256 := by
  by_contra! bad
  have hstep (j : ℕ) (hj : j ≤ n) : ρ ≤ 1 - 257*depth d j/256 := by
    induction j with
    | zero => simpa [depth] using hhi
    | succ j ih =>
      have hprev := ih (by omega)
      have hlt : ρ < 1 - 65*depth d j/64 := by
        by_contra! h
        exact not_lt_of_ge hprev (bad j (by omega) h)
      have he : depth d (j+1) = depth d j * (129/128) := by
        unfold depth
        rw [pow_succ, mul_assoc]
      have hpos : 0 < depth d j := by unfold depth; positivity
      rw [he]
      linarith only [hpos,hlt]
  exact not_lt_of_ge (hstep n le_rfl) (bad n le_rfl (by linarith))

lemma band_sum {d : ℝ} (hd : 0 < d) (n : ℕ) :
    (∑ j ∈ Finset.range n, Real.sqrt (1/depth d j)) ≤ 258 * Real.sqrt (1/d) := by
  have he : (128/129:ℝ) ≤ (257/258)^2 := by norm_num
  have hv (j : ℕ) (_ : j < n) : 1 / depth d j ≤ (1/d) * ((257/258)^2)^j := by
    rw [show 1 / depth d j = (1/d) * (128/129)^j by
      unfold depth
      rw [one_div, mul_inv, one_div, ← inv_pow, inv_div]]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) he j) (by positivity)
  apply (geometric_sqrt_sum (by positivity : 0 ≤ 1/d) (by norm_num : (0:ℝ) ≤ 257/258)
    (by norm_num) n _ hv).trans
  rw [div_le_iff₀ (by norm_num : (0:ℝ) < 1 - 257/258)]
  exact le_of_eq (by ring)

theorem side_cover {G : V → ℝ} (hg : GaugeBounds G (1/16) 1)
    (u e : V) (he : ‖e‖ ≤ 1) (hf : ∀ t : ℝ, 1 ≤ ‖u + t • e‖)
    {d : ℝ} (hd : 0 < d) (hd1 : d ≤ 1/2) :
    ∃ S : Finset (Fin 3 → V), (S.card : ℝ) ≤ 155360376 * Real.sqrt (1/d) ∧
      (∀ z ∈ S, GoodTriangle G z) ∧
      ∀ t ρ : ℝ, |t| ≤ 1 → 0 ≤ ρ → ρ ≤ 1-257*d/256 →
        ∃ z ∈ S, Hit z (ρ • boundary u e (fun a => G (u+a • e)) t) := by
  obtain ⟨n,hn,hn1⟩ := band_scales hd hd1
  let dj := fun j => depth d (min j n)
  have hp (j : ℕ) : 0 < dj j := by unfold dj depth; positivity
  have hlo (j : ℕ) : dj j < 1 := by
    apply lt_of_le_of_lt _ hn1
    exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 129/128)
      (min_le_right _ _)) hd.le
  choose S hsize hgood hcover using fun j => band_cover hg u e he hf (hp j) (hlo j)
  refine ⟨(Finset.range (n+1)).biUnion S, ?_, ?_, ?_⟩
  · have hu : (((Finset.range (n+1)).biUnion S).card:ℝ) ≤
        ∑ j ∈ Finset.range (n+1), ((S j).card:ℝ) := by
      rw [← Nat.cast_sum]
      exact_mod_cast Finset.card_biUnion_le
    apply hu.trans
    calc
      _ ≤ ∑ j ∈ Finset.range (n+1), 602172 * Real.sqrt (1 / depth d j) := by
        apply Finset.sum_le_sum
        intro j hj
        have h := hsize j
        have hj' := Finset.mem_range.mp hj
        simpa only [dj, min_eq_left (show j ≤ n by omega)] using h
      _ ≤ _ := by
        rw [← Finset.mul_sum]
        linarith only [band_sum hd (n+1)]
  · intro z hz
    obtain ⟨j,_,h⟩ := Finset.mem_biUnion.mp hz
    exact hgood j z h
  · intro t ρ ht hr hhi
    obtain ⟨j,hj,hlo',hhi'⟩ := band_index hd hr hhi hn
    have h := hcover j t ρ ht hr
    simp only [dj, min_eq_left hj] at h
    obtain ⟨z,hz,hit⟩ := h hlo' hhi'
    exact ⟨z,Finset.mem_biUnion.mpr ⟨j, Finset.mem_range.mpr (Nat.lt_succ_of_le hj),hz⟩,hit⟩

/-- A finite cube-side atlas; the concrete plane has four sides. -/
structure Atlas (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] where
  u : Fin 4 → V
  e : Fin 4 → V
  unit : ∀ i, ‖e i‖ ≤ 1
  away : ∀ i, ∀ t : ℝ, 1 ≤ ‖u i + t • e i‖
  cover : ∀ x : V, ∃ i t r, |t| ≤ (1:ℝ) ∧ 0 ≤ (r:ℝ) ∧ x = r • (u i + t • e i)

/-- A normalized gauge with the four-side atlas has an actual finite
triangle cover of its inner dilate; every reflected pair stays in the body. -/
theorem normalized_inset {G : V → ℝ} (hg : GaugeBounds G (1/16) 1) (A : Atlas V)
    {d : ℝ} (hd : 0 < d) (hd1 : d ≤ 1/2) :
    ∃ S : Finset (Fin 3 → V), (S.card : ℝ) ≤ 621441504 * Real.sqrt (1/d) ∧
      (∀ z ∈ S, ∀ x y, Hit z x → Hit z y → G ((2:ℝ) • x - y) ≤ 1) ∧
      ∀ x, G x ≤ 1-257*d/256 → ∃ z ∈ S, Hit z x := by
  choose S hsize hgood hcov using fun i => side_cover hg (A.u i) (A.e i)
    (A.unit i) (A.away i) hd hd1
  refine ⟨Finset.univ.biUnion S, ?_, ?_, ?_⟩
  · have h : ((Finset.univ.biUnion S).card:ℝ) ≤ ∑ i, ((S i).card:ℝ) := by
      rw [← Nat.cast_sum]
      exact_mod_cast Finset.card_biUnion_le
    apply h.trans
    apply (Finset.sum_le_sum (s:=Finset.univ) (fun i _ => hsize i)).trans
    rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
    norm_num
    exact le_of_eq (by ring)
  · intro z hz x y hx hy
    obtain ⟨i,_,hm⟩ := Finset.mem_biUnion.mp hz
    obtain ⟨p,hp,rfl⟩ := hx
    obtain ⟨q,hq,rfl⟩ := hy
    exact vertex_to_patch hg (hgood i z hm) hp hq
  · intro x hx
    obtain ⟨i,t,r,ht,hr,e⟩ := A.cover x
    have hpos : 0 < G (A.u i + t • A.e i) :=
      lt_of_lt_of_le (mul_pos hg.positive (lt_of_lt_of_le zero_lt_one (A.away i t))) (hg.lo _)
    have heq : G x • boundary (A.u i) (A.e i) (fun a => G (A.u i + a • A.e i)) t = x := by
      rw [e,hg.hom _ hr,boundary,smul_smul,mul_assoc,mul_inv_cancel₀ hpos.ne',mul_one]
    obtain ⟨z,hz,hh⟩ := hcov i t (G x) ht (gauge_nonneg hg x) hx
    rw [heq] at hh
    exact ⟨z,Finset.mem_biUnion.mpr ⟨i,Finset.mem_univ _,hz⟩,hh⟩

end
end Finsler.StencilCount
