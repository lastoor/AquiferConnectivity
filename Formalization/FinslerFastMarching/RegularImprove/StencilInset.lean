import RegularImprove.StencilBands

/-! # Combining angular and radial estimates on the normalized plane

At most 336/√d accepted angular intervals per chart side and band,
two triangles per interval, four sides. The sum of band weights is
at most 9/√d, including the fixed central region. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry
open scoped Classical
noncomputable section

variable {G : Plane → ℝ} {v e : Plane}

def chordPoint (G : Plane → ℝ) (v e : Plane) (t ρ : ℝ) :=
  ρ • boundary v e (fun a => G (v+a • e)) t

theorem band_vertex (v e : Plane) (g : ℝ → ℝ) {B : Band} (r : B.valid)
    (c : ℝ) {h : ℝ} (hh : 0 < h) (b : Bool) (i : Fin 3) :
    ∃ s A, |s-c| ≤ h ∧ (B.lo ≤ A ∧ A ≤ B.hi) ∧
      patch (boundary v e g (c-h)) (boundary v e g (c+h)) B.lo B.hi b i =
        A • boundary v e g s := by
  have hl : |(c-h)-c| ≤ h := abs_le.mpr ⟨by linarith, by linarith⟩
  have hr : |(c+h)-c| ≤ h := abs_le.mpr ⟨by linarith, by linarith⟩
  have hu := r.step.le
  cases b <;> fin_cases i
  · exact ⟨c-h,B.lo,hl,⟨le_rfl,hu⟩,rfl⟩
  · exact ⟨c+h,B.lo,hr,⟨le_rfl,hu⟩,rfl⟩
  · exact ⟨c+h,B.hi,hr,⟨hu,le_rfl⟩,rfl⟩
  · exact ⟨c-h,B.lo,hl,⟨le_rfl,hu⟩,rfl⟩
  · exact ⟨c-h,B.hi,hl,⟨hu,le_rfl⟩,rfl⟩
  · exact ⟨c+h,B.hi,hr,⟨hu,le_rfl⟩,rfl⟩

theorem one_band (hg : GaugeBounds G (1/16) 1) (he : ‖e‖ ≤ 1)
    (hv : ∀ t : ℝ, 1 ≤ ‖v+t • e‖) {B : Band} (r : B.valid) :
    ∃ S : Finset (Fin 3 → Plane), (S.card:ℝ) ≤ 672 * B.weight ∧
      (∀ z ∈ S, GoodTriangle G z) ∧ ∀ t ρ, |t| ≤ (1:ℝ) → B.covers ρ →
        ∃ z ∈ S, Hit z (chordPoint G v e t ρ) := by
  let g := fun t : ℝ => G (v+t • e)
  have hlo (t : ℝ) : 1/16 ≤ g t :=
    le_trans (le_mul_of_one_le_right (by norm_num : (0:ℝ) ≤ 1/16) (hv t)) (hg.lo _)
  obtain ⟨p,hp⟩ := gauge_slopes hg v e he
  obtain ⟨T,hc,hpass,hcov⟩ := tree hp r.pos r.small
  let face := fun (c h : ℝ) (b : Bool) =>
    patch (boundary v e g (c-h)) (boundary v e g (c+h)) B.lo B.hi b
  let tri := fun (a : (ℕ × ℕ) × Bool) =>
    face (center (width a.1.1) a.1.2) (width a.1.1) a.2
  have hw (j : ℕ) : 0 < width j := by unfold width; positivity
  refine ⟨(T ×ˢ Finset.univ).image tri,?_,?_,?_⟩
  · have hsize : (((T ×ˢ Finset.univ).image tri).card:ℝ) ≤ (T.card:ℝ) * 2 := by
      exact_mod_cast (show ((T ×ˢ Finset.univ).image tri).card ≤ T.card * 2 by
        apply Finset.card_image_le.trans
        simp [Finset.card_product])
    unfold Band.weight
    linarith only [hsize,hc]
  · intro z hz i j
    obtain ⟨⟨a,b⟩,h,rfl⟩ := Finset.mem_image.mp hz
    obtain ⟨ht,hf⟩ := hpass a (Finset.mem_product.mp h).1
    obtain ⟨s,A,hs,ha,eq1⟩ := band_vertex v e g r (center (width a.1) a.2) (hw a.1) b i
    obtain ⟨t,C,ht',hb,eq2⟩ := band_vertex v e g r (center (width a.1) a.2) (hw a.1) b j
    simp only [tri,face,eq1,eq2]
    exact radial_reflection hg v e hp hlo r hs ht' ht hf ha hb
  · intro t ρ ht hρ
    obtain ⟨a,ha,hit⟩ := hcov t ht
    obtain ⟨b,hb⟩ := radial_hit v e hp hlo r (hw a.1) hit (hpass _ ha).2 hρ.1 hρ.2
    exact ⟨tri (a,b), Finset.mem_image.mpr ⟨(a,b),
      Finset.mem_product.mpr ⟨ha,Finset.mem_univ _⟩,rfl⟩, hb⟩

theorem many_bands (hg : GaugeBounds G (1/16) 1) (he : ‖e‖ ≤ 1)
    (hv : ∀ t : ℝ, 1 ≤ ‖v+t • e‖) (J : Finset ℕ) (R : ℕ → Band)
    (hr : ∀ j ∈ J, (R j).valid) :
    ∃ S : Finset (Fin 3 → Plane), (S.card:ℝ) ≤ 672 * ∑ j ∈ J, (R j).weight ∧
      (∀ z ∈ S, GoodTriangle G z) ∧ ∀ t ρ, |t| ≤ (1:ℝ) →
        (∃ j ∈ J, (R j).covers ρ) → ∃ z ∈ S, Hit z (chordPoint G v e t ρ) := by
  have h (j : ℕ) :
      ∃ S : Finset (Fin 3 → Plane), (S.card:ℝ) ≤ 672 * (R j).weight ∧
        (∀ z ∈ S, GoodTriangle G z) ∧ ∀ t ρ, |t| ≤ (1:ℝ) → j ∈ J → (R j).covers ρ →
          ∃ z ∈ S, Hit z (chordPoint G v e t ρ) := by
    by_cases hj : j ∈ J
    · obtain ⟨S,hs,ha,hx⟩ := one_band hg he hv (hr j hj)
      exact ⟨S,hs,ha,fun t ρ ht _ => hx t ρ ht⟩
    · exact ⟨∅,by simp [hj,Band.weight]⟩
  choose S hc hs hcov using h
  refine ⟨J.biUnion S,?_,?_,?_⟩
  · have hu : ((J.biUnion S).card:ℝ) ≤ ∑ j ∈ J, ((S j).card:ℝ) := by
      rw [← Nat.cast_sum]; exact_mod_cast Finset.card_biUnion_le
    rw [Finset.mul_sum]
    exact hu.trans (Finset.sum_le_sum fun j _ => hc j)
  · intro z hz
    obtain ⟨j,_,hm⟩ := Finset.mem_biUnion.mp hz
    exact hs j _ hm
  · rintro t ρ ht ⟨j,hj,hr⟩
    obtain ⟨z,hz,hit⟩ := hcov j t ρ ht hj hr
    exact ⟨z,Finset.mem_biUnion.mpr ⟨j,hj,hz⟩,hit⟩

theorem one_side (hg : GaugeBounds G (1/16) 1) (he : ‖e‖ ≤ 1)
    (hv : ∀ t : ℝ, 1 ≤ ‖v+t • e‖) {d : ℝ} (hd : 0 < d) (hs : d ≤ 1/576) :
    ∃ S : Finset (Fin 3 → Plane), (S.card:ℝ) ≤ 6048 * Real.sqrt (1/d) ∧
      (∀ z ∈ S, GoodTriangle G z) ∧ ∀ t ρ, |t| ≤ (1:ℝ) → 0 ≤ ρ → ρ ≤ 1-9*d/8 →
        ∃ z ∈ S, Hit z (chordPoint G v e t ρ) := by
  obtain ⟨n,hlo,hhi⟩ := Band.outer_depth hd hs
  have ht : ∀ j ∈ Finset.range (n+1), (Band.outer d j).valid := by
    intro j hj
    apply Band.outer_ok hd
    have hj' : j ≤ n := Nat.le_of_lt_succ (Finset.mem_range.mp hj)
    exact le_trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 4/3) hj') hd.le) hhi
  obtain ⟨S,hc,hg',hx⟩ := many_bands hg he hv _ _ ht
  obtain ⟨T,hc',ht',hy⟩ := many_bands hg he hv (Finset.range 13) Band.inner
    (fun _ h => Band.inner_ok (Finset.mem_range.mp h))
  refine ⟨S ∪ T,?_,?_,?_⟩
  · have hu : ((S ∪ T).card:ℝ) ≤ (S.card:ℝ) + (T.card:ℝ) := by
      exact_mod_cast Finset.card_union_le S T
    linarith only [hu,hc,hc',Band.outer_sum hd (n+1),Band.inner_sum hd hs]
  · intro z hz
    exact (Finset.mem_union.mp hz).elim (hg' _) (ht' _)
  · intro t ρ ht hr hr'
    rcases le_total (7/10) ρ with h|h
    · obtain ⟨z,hz,hit⟩ := hx t ρ ht (Band.outer_covers hd hlo h hr')
      exact ⟨z,Finset.mem_union_left _ hz,hit⟩
    · obtain ⟨z,hz,hit⟩ := hy t ρ ht (Band.inner_covers hr h)
      exact ⟨z,Finset.mem_union_right _ hz,hit⟩

theorem compact_inset (hg : GaugeBounds G (1/16) 1) {d : ℝ}
    (hd : 0 < d) (hs : d ≤ 1/576) :
    ∃ S : Finset (Fin 3 → Plane), (S.card:ℝ) ≤ 24192 * Real.sqrt (1/d) ∧
      (∀ z ∈ S, ∀ x y, Hit z x → Hit z y → G ((2:ℝ) • x - y) ≤ 1) ∧
      ∀ x, G x ≤ 1-9*d/8 → ∃ z ∈ S, Hit z x := by
  let A := planeAtlas
  choose S hsize hgood hcov using fun i => one_side hg (A.unit i) (A.away i) hd hs
  refine ⟨Finset.univ.biUnion S,?_,?_,?_⟩
  · have h : ((Finset.univ.biUnion S).card:ℝ) ≤ ∑ i, ((S i).card:ℝ) := by
      rw [← Nat.cast_sum]; exact_mod_cast Finset.card_biUnion_le
    apply h.trans
    apply (Finset.sum_le_sum (s:=Finset.univ) (fun i _ => hsize i)).trans
    rw [Finset.sum_const,nsmul_eq_mul,Finset.card_univ,Fintype.card_fin]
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
    have heq : chordPoint G (A.u i) (A.e i) t (G x) = x := by
      rw [e,hg.hom _ hr,chordPoint,boundary,smul_smul,mul_assoc,mul_inv_cancel₀ hpos.ne',mul_one]
    obtain ⟨z,hz,hh⟩ := hcov i t (G x) ht (gauge_nonneg hg x) hx
    rw [heq] at hh
    exact ⟨z,Finset.mem_biUnion.mpr ⟨i,Finset.mem_univ _,hz⟩,hh⟩

end
end Finsler.StencilCount.Snap
