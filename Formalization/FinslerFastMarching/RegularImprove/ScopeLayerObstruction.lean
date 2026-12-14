import RegularImprove.ScopeLayerMain

/-!
# Why arbitrary jumps cannot simply be admitted

Consider a zero-thickness, lower-cost sheet at x₁=1/2 in the cube.
Its cost on the sheet is F₀ and off the sheet 2F₀. Along-sheet motion is
admissible and cheaper. A point-sampling Cartesian algorithm sees *exactly*
the homogeneous 2F₀ data on every even-n mesh. We prove both an explicit
nonvanishing error for the rational solver and an indistinguishability
bound for any single predicted number shared by the two inputs.

This is an interface with its own propagation law. It is not an example
of failure for an ordinary pair of open, homogeneous layers with the
cheaper one-sided trace: see ScopeLayerMain for a positive result there.
-/

namespace Finsler.Regular.Layer.Sheet
open Finsler.Execute Finsler.Execute.Cube Finsler.RegularError
open MeasureTheory Set

def ambient : Medium := ⟨2,2,by decide,by decide⟩

noncomputable section

def slow (x : E) : ℝ := if x 1 = 1/2 then 1 else 2
def F (x v : E) : ℝ := slow x * fare v
def density (P : Arc Cube.domain) (t : ℝ) := F (P.γ t) (P.vel t)
def length (P : Arc Cube.domain) := ∫ t in (0:ℝ)..1, density P t

theorem integrable (P : Arc Cube.domain) : IntervalIntegrable (density P) volume 0 1 := by
  let g := fun t => fare (P.vel t)
  have hg : IntegrableOn g (Icc (0:ℝ) 1) volume := by
    have hf : Continuous fare := Gauge.velocity_cont Cube.subadd
      (P.mem 0 (left_mem_Icc.mpr zero_le_one))
    exact (hf.comp_continuousOn P.vel_cont).integrableOn_Icc
  let Z := {t | t ∈ Icc (0:ℝ) 1 ∧ P.γ t 1 = 1/2}
  have hz : IsClosed Z :=
    isClosed_Icc.isClosed_eq
      ((EuclideanSpace.proj (1 : Fin 3) : E →L[ℝ] ℝ).continuous.comp_continuousOn P.cont)
        continuousOn_const
  apply (intervalIntegrable_iff_integrableOn_Icc_of_le zero_le_one).mpr
  have h := (hg.const_mul (2:ℝ)).sub (hg.indicator hz.measurableSet)
  apply h.congr
  filter_upwards [ae_restrict_mem (μ := volume) measurableSet_Icc] with t ht
  by_cases ht' : P.γ t 1 = 1/2
  · have he : t ∈ Z := ⟨ht,ht'⟩
    simp only [Pi.sub_apply,density,F,slow,if_pos ht',Set.indicator,if_pos he,g]
    ring
  · have he : t ∉ Z := fun h => ht' h.2
    simp only [Pi.sub_apply,density,F,slow,if_neg ht',Set.indicator,if_neg he,g,sub_zero]

inductive Journey : E → ℝ → Prop
  | stop (x : E) (hx : x ∉ Cube.domain.inside) : Journey x (ambient.fee x)
  | join (P : Arc Cube.domain) (hi : P.γ 0 ∈ Cube.domain.inside) {c : ℝ}
      (tail : Journey (P.γ 1) c) : Journey (P.γ 0) (length P + c)

def pathValue (x : E) := sInf {c | Journey x c}

theorem nonneg {x : E} {c : ℝ} (h : Journey x c) (hx : x ∈ Cube.domain.body) : 0 ≤ c := by
  induction h with
  | stop x _ =>
    unfold Medium.fee
    exact mul_nonneg (mul_nonneg (by norm_num)
      (ambient.pos_real.trans_le ambient.order_real).le)
        (sub_nonneg.mpr (Medium.body_le hx))
  | join P _ _ ih =>
    apply add_nonneg _ (ih (P.mem 1 (right_mem_Icc.mpr zero_le_one)))
    apply intervalIntegral.integral_nonneg zero_le_one
    intro t _
    have hs : 0 ≤ slow (P.γ t) := by unfold slow; split <;> norm_num
    exact mul_nonneg hs ((norm_nonneg _).trans (fare_lower (P.vel t)))

def north : E := EuclideanSpace.single 1 1

theorem north_fare : fare north = 4 := by
  have h : height north = 1 := by
    apply le_antisymm
    · apply (height_upper _).trans
      simp [north]
    · have he := Finset.le_sup' (fun j => |north j|) (Finset.mem_univ (1:Fin 3))
      exact le_trans (by simp [north]) he
  rw [fare,h,Fin.sum_univ_three]
  norm_num [axisCost,north,show (2:Fin 3) ≠ 1 by decide]

theorem segment {x y e : E} (hx : x ∈ body) (hy : y ∈ Cube.domain.body)
    {l d : ℝ} (hl : 0 ≤ l) (h : y-x = l • e) (he : fare e = 4)
    (hs : ∀ t ∈ Icc (0:ℝ) 1, slow (x + t • (y-x)) ≤ d)
    {c : ℝ} (tail : Journey y c) : ∃ r, Journey x r ∧ r ≤ 4 * d * l + c := by
  let P : Arc Cube.domain := lineArc (Cube.domain.incl hx) hy
  have h0 : P.γ 0 = x := line_start _ _
  have h1 : P.γ 1 = y := line_end _ _
  have hj : Journey x (length P + c) := by
    have ht : Journey (P.γ 1) c := by rw [h1]; exact tail
    have m := Journey.join P (by rw [h0]; exact hx) ht
    rwa [h0] at m
  refine ⟨_,hj,add_le_add ?_ le_rfl⟩
  have bound (t : ℝ) (ht : t ∈ Icc (0:ℝ) 1) : density P t ≤ 4 * d * l := by
    change slow (x + t • (y-x)) * fare (y-x) ≤ _
    have hv : fare (y-x) = l * 4 := by rw [h,fare_hom _ hl,he]
    rw [hv]
    linarith only [mul_le_mul_of_nonneg_right (hs t ht) hl]
  have cmp := intervalIntegral.integral_mono_on zero_le_one (integrable P)
    intervalIntegrable_const bound
  rw [intervalIntegral.integral_const,sub_zero,one_smul] at cmp
  exact cmp

theorem along {x : E} (hx : x ∈ body) (h : x 1 = 1/2) :
    ∃ r, Journey x r ∧ r ≤ 4 * (1 - x 0) := by
  let y := Medium.planePoint x 1
  have hy : y ∈ Cube.domain.body := Medium.planePoint_mem hx (right_mem_Icc.mpr zero_le_one)
  have hy' : y 0 = 1 := Medium.planePoint_zero _ _
  have hny : y ∉ Cube.domain.inside := by
    intro h'
    exact (not_lt.mpr hy'.ge) (((show y ∈ body from h') 0).2)
  have e : y-x = (1-x 0) • Medium.east := by simp [y,Medium.planePoint]
  have hs : ∀ t ∈ Icc (0:ℝ) 1, slow (x + t • (y-x)) ≤ 1 := by
    intro t _
    have he : (x + t • (y-x)) 1 = 1/2 := by simp [e,Medium.east,h]
    rw [slow,if_pos he]
  obtain ⟨r,hr,hc⟩ := segment hx hy (sub_nonneg.mpr (hx 0).2.le) e
    Medium.east_fare hs (.stop _ hny)
  rw [Medium.fee,hy',sub_self,mul_zero,add_zero,mul_one] at hc
  exact ⟨r,hr,hc⟩

theorem shortcut {x : E} (hx : x ∈ body) (h : x 1 ≤ 1/2) :
    pathValue x ≤ 8 * (1/2 - x 1) + 4 * (1-x 0) := by
  let y := x + (1/2-x 1) • north
  have hy : y 1 = 1/2 := by simp [y,north]
  have hy0 : y 0 = x 0 := by simp [y,north]
  have hbody : y ∈ body := by
    intro j
    by_cases hj : j = 1
    · rw [hj,hy]
      norm_num
    · simpa [y,north,hj] using hx j
  obtain ⟨r,hr,hc⟩ := along hbody hy
  rw [hy0] at hc
  have e : y-x = (1/2-x 1) • north := by simp [y]
  have hs : ∀ t ∈ Icc (0:ℝ) 1, slow (x + t • (y-x)) ≤ 2 := by
    intro t _
    unfold slow
    split <;> norm_num
  obtain ⟨v,hv,hv'⟩ := segment hx (Cube.domain.incl hbody) (sub_nonneg.mpr h) e
    north_fare hs hr
  have hb : BddBelow {c | Journey x c} :=
    ⟨0, fun _ ht => nonneg ht (Cube.domain.incl hx)⟩
  exact (csInf_le hb hv).trans (by linarith only [hv',hc])

theorem invisible (k : ℕ) (i : Site (2*k)) (v : E) :
    F (point i) v = ambient.F (point i) v := by
  have h : point i 1 ≠ 1/2 := by
    intro eq
    have e : (2:ℝ) * (i 1).val = ((2*k:ℕ):ℝ)+1 := by
      apply mul_right_cancel₀ (Medium.step_real (2*k)).ne'
      rw [Medium.span,mul_assoc]
      change 2 * point i 1 = _
      rw [eq]
      norm_num
    have h' : 2 * (i 1).val = 2*k+1 := by exact_mod_cast e
    omega
  rw [F,slow,if_neg h,Medium.F,Medium.slowness]
  simp [ambient]

theorem exact_ambient {n : ℕ} {i : Site n} (hi : i ∈ active n) :
    ((ambient.solve n).2 i:ℝ) = ambient.pathValue (point i) ∧
    ((ambient.solve n).2 i:ℝ) = 8 * (1 - point i 0) := by
  rw [ambient.solve_formula hi,ambient.pathValue_eq ((inside_iff i).mp hi)]
  norm_num [Medium.profile,ambient]

/-- All grid samples, including the exterior, coincide. The concrete
output is wrong by at least 4/3 at one active site on every even mesh.
Any prediction based solely on the common samples misses at least one
of the physical values by 2/3 there. -/
theorem obstruction (k : ℕ) (hk : 0 < k) :
    (∀ i : Site (2*k), ∀ v : E, F (point i) v = ambient.F (point i) v) ∧
    ∃ i ∈ active (2*k),
      4/3 ≤ ((ambient.solve (2*k)).2 i:ℝ) - pathValue (point i) ∧
      ∀ t : ℝ, 2/3 ≤ |t - pathValue (point i)| ∨ 2/3 ≤ |t - ambient.pathValue (point i)| := by
  refine ⟨invisible k,?_⟩
  let i : Site (2*k) := fun _ => ⟨k,by omega⟩
  have hi : i ∈ active (2*k) := (active_iff i).mpr fun _ => ⟨hk,by simp [i];omega⟩
  have hp := (inside_iff i).mp hi
  have e : point i 1 = point i 0 := rfl
  have he : 2 * point i 0 + (step (2*k):ℝ) = 1 := by
    have h := Medium.span (2*k)
    change 2 * ((k:ℝ) * (step (2*k):ℝ)) + _ = _
    push_cast at h
    linarith only [h]
  have h1 : 1/3 ≤ point i 0 := by
    have h : (1:ℝ) ≤ k := by exact_mod_cast hk
    have hx : (step (2*k):ℝ) ≤ point i 0 := by
      simpa only [one_mul] using mul_le_mul_of_nonneg_right h (Medium.step_real (2*k)).le
    linarith only [hx,he]
  have h2 : point i 1 ≤ 1/2 := by linarith only [e,he,Medium.step_real (2*k)]
  have hs := shortcut hp h2
  obtain ⟨hu,hf⟩ := exact_ambient hi
  have hgap : 4/3 ≤ ((ambient.solve (2*k)).2 i:ℝ) - pathValue (point i) := by
    linarith only [hs,e,hf,h1]
  refine ⟨i,hi,hgap,fun t => ?_⟩
  rw [hu] at hgap
  by_cases h : 2/3 ≤ t - pathValue (point i)
  · exact Or.inl (h.trans (le_abs_self _))
  · exact Or.inr (le_trans (by linarith only [h,hgap]) (neg_le_abs (t - ambient.pathValue (point i))))

end
end Finsler.Regular.Layer.Sheet
