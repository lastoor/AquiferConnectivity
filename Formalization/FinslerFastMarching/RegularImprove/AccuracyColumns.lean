import RegularImprove.AccuracyHalo

/-!
# Two separating planes per parallel lattice line

A separating plane through one terminal automatically covers every
terminal farther *out* on the same line. Keep the innermost plane for
each of two signs. Thus the soft-min entropy uses a two-dimensional
count even when there is no regularity of the convex boundary.
-/

namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Regular Finsler.SoftMin
open scoped InnerProductSpace Classical
noncomputable section
variable {D : Domain} {Q : Gauge D} {T : E ≃ₗ[ℝ] E} {b : E}
variable {I A J : Type*}

def lineAxis : E := EuclideanSpace.single (0 : Fin 3) (1:ℝ)

theorem group_planes [Fintype I] [Nonempty I]
    (T : E ≃ₗ[ℝ] E) (b : E) (u z : I → E) (key : I → J)
    (parallel : ∀ i j, key i = key j →
      z i - z j = (z i 0 - z j 0) • lineAxis) :
    ∃ rep : Bool × J → I, ∀ j, ∃ d, linePrice T b (u (rep d)) (z (rep d)) (z j) ≤ 0 := by
  let sign (i : I) := ⟪u i,T lineAxis⟫_ℝ - ⟪b,lineAxis⟫_ℝ
  let cell (i : I) := (decide (0 ≤ sign i),key i)
  let score (i : I) := if 0 ≤ sign i then z i 0 else -(z i 0)
  have exists_rep (d : Bool × J) : ∃ i, ∀ j, cell j = d → cell i = d ∧ score i ≤ score j := by
    let pool := Finset.univ.filter (fun i => cell i = d)
    by_cases he : pool.Nonempty
    · obtain ⟨i,hi,hm⟩ := Finset.exists_min_image pool score he
      exact ⟨i,fun j hj => ⟨(Finset.mem_filter.mp hi).2,
        hm j (Finset.mem_filter.mpr ⟨Finset.mem_univ _,hj⟩)⟩⟩
    · exact ⟨Classical.ofNonempty,fun j hj =>
        (he ⟨j,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hj⟩⟩).elim⟩
  choose rep hr using exists_rep
  refine ⟨rep,?_⟩
  intro j
  let i := rep (cell j)
  obtain ⟨h₁,h₂⟩ := hr (cell j) j rfl
  have e : key i = key j := congrArg Prod.snd h₁
  have same : (0 ≤ sign i) ↔ (0 ≤ sign j) := by
    have a : decide (0 ≤ sign i) = decide (0 ≤ sign j) := congrArg Prod.fst h₁
    simpa using a
  refine ⟨cell j,?_⟩
  change linePrice T b (u i) (z i) (z j) ≤ 0
  rw [linePrice,parallel i j e,map_smul,real_inner_smul_right,
    real_inner_smul_right,← mul_sub]
  change (z i 0 - z j 0) * sign i ≤ 0
  change score i ≤ score j at h₂
  unfold score at h₂
  by_cases hi : 0 ≤ sign i
  · rw [if_pos hi,if_pos (same.mp hi)] at h₂
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h₂) hi
  · rw [if_neg hi,if_neg (mt same.mpr hi),neg_le_neg_iff] at h₂
    exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr h₂) (le_of_not_ge hi)

theorem columns_underestimate (H : Data) (hL : H.L = 0)
    (metric : ∀ x ∈ H.body.body, ∀ w, H.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    [Fintype I] [Fintype J] [Nonempty J] {G : Grid H.body I A} {U : I → ℝ}
    (s : G.Solves H.gauge U) {σ : ℝ} (hσ : 0 < σ)
    (angle : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j,
      Aperture σ (axis (T (G.w i a))) (T (G.z i a j)))
    (key : Halo G → J)
    (parallel : ∀ i j, key i = key j → G.pos i.val - G.pos j.val =
      (G.pos i.val 0 - G.pos j.val 0) • lineAxis)
    (k : I) (hk : G.active k) :
    H.gauge.pathValue (G.pos k) - U k ≤ σ * Real.log (2*(Fintype.card J:ℝ)) := by
  letI := halo_nonempty s k
  have hsep (j : Halo G) : G.pos j.val ∉ H.Ω := fun hj => j.property ((G.inside_iff _).mpr hj)
  choose u hu hbound using (fun j : Halo G => halo_normal H hL metric (hsep j))
  obtain ⟨rep,hr⟩ := group_planes T b u (fun j => G.pos j.val) key parallel
  have h := plane_bound (Q := H.gauge) metric s hσ angle (u ∘ rep) (fun d => G.pos (rep d).val)
    (fun d => hu _) (fun d => hbound _) (fun i hi => hr ⟨i,hi⟩) k hk
  simpa only [Fintype.card_prod,Fintype.card_bool,Nat.cast_mul,Nat.cast_ofNat] using h

end
end Finsler.Accuracy
