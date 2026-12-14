import ConicImprove.BoundaryCertificate
import ConicImprove.BoundaryReciprocal

/-!
# Sensitivity of a free-endpoint value to summary statistics

Point targets can be lost altogether by a perturbation of S. A Lipschitz
terminal payoff is different: moving the endpoint back toward the source
recovers a feasible flight with a quantitative uniform bound. The factor
β = K²/(1+√(1+cK²)) stays finite at c=0 and no distance from grazing
enters. These statements concern values, not convergence of optimal paths.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned.Ball

def beta (c K : ℝ) := K^2 / (1 + Real.sqrt (1+c*K^2))

theorem beta_nonneg (c K : ℝ) : 0 ≤ beta c K := by unfold beta; positivity

variable {c K S U : ℝ} {x z : Y} {G : Y → ℝ} {D : Set Y}

/-- The sharp supporting-line estimate. -/
theorem dual_bound (hc : 0 ≤ c) (hS : 0 < S) {d : Y} (hr : 0 ≤ rad c S d) (K : ℝ) :
    K * ‖d‖ ≤ extra c S d + beta c K * S := by
  have hden : 0 < 1 + Real.sqrt (1+c*K^2) := by positivity
  have hs := support hS hr (K / (1 + Real.sqrt (1+c*K^2)))
  have he := Real.sq_sqrt (by positivity : 0 ≤ 1+c*K^2)
  unfold beta
  field_simp at hs ⊢
  rw [le_div_iff₀ hden]
  rw [le_div_iff₀ (pow_pos hden 2),sq (1 + Real.sqrt (1+c*K^2)),← mul_assoc,div_mul_cancel₀ _ hden.ne'] at hs
  linarith only [hs,congrArg (fun u => u * extra c S d) he]

theorem increase_width (hS : 0 < S) (hs : S ≤ U) {d : Y}
    (hr : 0 < rad c S d) :
    0 < rad c U d ∧ extra c U d ≤ extra c S d := by
  have hq : rad c S d ≤ rad c U d :=
    sub_le_sub_right (pow_le_pow_left₀ hS.le hs 2) _
  refine ⟨hr.trans_le hq,?_⟩
  exact div_le_div_of_nonneg_left (sq_nonneg _)
    (add_pos_of_pos_of_nonneg hS (Real.sqrt_nonneg _)) (add_le_add hs (Real.sqrt_le_sqrt hq))

/-- Moving an endpoint only when necessary preserves strict admissibility.
This construction never displaces the starting point. -/
theorem transfer_site (hc : 0 ≤ c) (hS : 0 < S) (hU : 0 < U)
    (hD : Convex ℝ D) (hx : x ∈ D)
    (hG : ∀ p ∈ D, ∀ q ∈ D, |G p - G q| ≤ K * ‖p-q‖)
    (hz : z ∈ D) (hr : 0 < rad c S (z-x)) :
    ∃ w ∈ D, 0 < rad c U (w-x) ∧
      G w + extra c U (w-x) ≤ G z + extra c S (z-x) + beta c K * max (S-U) 0 := by
  rcases le_total S U with h|h
  · obtain ⟨h0,h1⟩ := increase_width hS h hr
    refine ⟨z,hz,h0,?_⟩
    rw [max_eq_right (sub_nonpos.mpr h),mul_zero,add_zero]
    exact add_le_add le_rfl h1
  let b := U/S
  let w := x + b • (z-x)
  have hb : 0 < b := div_pos hU hS
  have h1 : b ≤ 1 := (div_le_one hS).mpr h
  have h0 : 0 ≤ 1-b := sub_nonneg.mpr h1
  have hq : b*S = U := div_mul_cancel₀ _ hS.ne'
  have hw : w ∈ D := by
    rw [show w = (1-b) • x + b • z by unfold w; module]
    exact hD hx hz h0 hb.le (by ring)
  have hw' : w-x = b • (z-x) := add_sub_cancel_left _ _
  have hdist : ‖w-z‖ = (1-b)*‖z-x‖ := by
    rw [show w-z = -((1-b) • (z-x)) by unfold w; module, norm_neg,norm_smul_of_nonneg h0]
  have hg := (le_abs_self _).trans (hG w hw z hz)
  rw [hdist] at hg
  have hs := scale hb hS c (z-x)
  rw [hq] at hs
  refine ⟨w,hw,?_,?_⟩
  · rw [hw',hs.1]
    exact mul_pos (sq_pos_of_pos hb) hr
  · rw [hw',hs.2,max_eq_left (sub_nonneg.mpr h)]
    linarith only [hg, mul_le_mul_of_nonneg_left (dual_bound hc hS hr.le K) h0,
      congrArg (fun v => beta c K * v) hq]

variable {l r l' r' T : ℝ} {a a' : ℝ → ℝ}

theorem costs_nonempty (H : Medium c a l r) (hD : Convex ℝ D) (hx : x ∈ D) (G : Y → ℝ) :
    (costs c a l r D x G).Nonempty := by
  have hr : 0 < rad c (width a l r) (x-x) := by
    simpa [rad] using sq_pos_of_pos H.width_pos
  exact ⟨_,x,_,attain H hD hx hx ⟨hr.le,fun _ => hr⟩,rfl⟩

theorem costs_bounded (H : Medium c a l r) (hx : x ∈ D)
    (hG : ∀ p ∈ D, ∀ q ∈ D, |G p - G q| ≤ K * ‖p-q‖) :
    BddBelow (costs c a l r D x G) := by
  refine ⟨axial c a l r + G x - beta c K * width a l r,?_⟩
  rintro _ ⟨z,T,hz,rfl⟩
  obtain ⟨hr,ht⟩ := hz.lower H
  have hd := dual_bound H.gap H.width_pos hr.1 K
  have he : z ∈ D := by
    obtain ⟨v,_,_,hh,hf,_⟩ := hz
    have hs := hh r ⟨H.forward.le,le_rfl⟩
    rwa [hf,add_sub_cancel] at hs
  have hg := (abs_le.mp (hG z he x hx)).1
  unfold time at ht
  linarith only [hg,ht,hd]

/-- The optimization correction after removing the axial clock. -/
def correction (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) (D : Set Y) (x : Y) (G : Y → ℝ) :=
  sInf (costs c a l r D x G) - axial c a l r

theorem transfer_value (H : Medium c a l r) (H' : Medium c a' l' r')
    (hD : Convex ℝ D) (hx : x ∈ D)
    (hG : ∀ p ∈ D, ∀ q ∈ D, |G p - G q| ≤ K * ‖p-q‖) :
    correction c a' l' r' D x G - correction c a l r D x G ≤
      beta c K * max (width a l r - width a' l' r') 0 := by
  let m := sInf (costs c a' l' r' D x G)
  let err := beta c K * max (width a l r - width a' l' r') 0
  have hlow : m - axial c a' l' r' + axial c a l r - err ≤ sInf (costs c a l r D x G) := by
    apply le_csInf (costs_nonempty H hD hx G)
    rintro _ ⟨z,T,hz,rfl⟩
    obtain ⟨hr,ht⟩ := hz.lower H
    have he : z ∈ D := by
      obtain ⟨v,_,_,hh,hf,_⟩ := hz
      have hs := hh r ⟨H.forward.le,le_rfl⟩
      rwa [hf,add_sub_cancel] at hs
    obtain ⟨w,hw,hf,hu⟩ :=
      transfer_site H.gap H.width_pos H'.width_pos hD hx hG he (hr.2 rfl)
    have hp : Flight true c a' l' r' D x w (time c a' l' r' (w-x)) :=
      attain H' hD hx hw ⟨hf.le,fun _ => hf⟩
    have hv : m ≤ time c a' l' r' (w-x) + G w :=
      csInf_le (costs_bounded H' hx hG) ⟨w,_,hp,rfl⟩
    unfold time at ht hv
    unfold err
    linarith only [hu,ht,hv]
  unfold correction
  unfold m err at hlow
  linarith only [hlow]

/-- Uniform stability of values, in contrast to singular point targets. -/
theorem stability (H : Medium c a l r) (H' : Medium c a' l' r')
    (hD : Convex ℝ D) (hx : x ∈ D)
    (hG : ∀ p ∈ D, ∀ q ∈ D, |G p - G q| ≤ K * ‖p-q‖) :
    |correction c a' l' r' D x G - correction c a l r D x G| ≤
      beta c K * |width a' l' r' - width a l r| := by
  rw [abs_sub_le_iff]
  constructor
  · apply (transfer_value H H' hD hx hG).trans
    apply mul_le_mul_of_nonneg_left _ (beta_nonneg _ _)
    rw [abs_sub_comm]
    exact max_le (le_abs_self _) (abs_nonneg _)
  · apply (transfer_value H' H hD hx hG).trans
    apply mul_le_mul_of_nonneg_left _ (beta_nonneg _ _)
    exact max_le (le_abs_self _) (abs_nonneg _)

end ConicImprove.Boundary.Aligned.Ball
