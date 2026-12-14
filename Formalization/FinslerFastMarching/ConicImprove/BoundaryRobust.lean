import ConicImprove.BoundarySensitivity

/-!
# First-hit estimates when the summary statistics are approximate

Given ANY positive estimated width U and estimated axial time B, run
the positive-part comparison with U. The resulting number is within
the explicit bound below. No claim that a witness for an overestimate
U>S is itself reachable in the original medium is needed or made.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned.Ball

variable {c K h l r t δ U : ℝ} {x w lo hi : Y} {a : ℝ → ℝ} {G : Y → ℝ}

private theorem surrogate (hc : 0 < c) (hu : 0 < U) :
    Medium c (fun _ => U) 0 1 ∧ width (fun _ => U) 0 1 = U := by
  refine ⟨Medium.of_continuous hc.le zero_lt_one continuousOn_const (fun _ _ => hu),?_⟩
  rw [width,seg,MeasureTheory.setIntegral_const,Real.volume_real_Ioc,sub_zero,max_eq_left zero_le_one,one_smul]

/-- The label returned by the strict first-hit method with approximate
statistics. In exact arithmetic, it is stable without any cone margin. -/
theorem robust (H : Medium c a l r) (hc : 0 < c) (hu : 0 < U) (B : ℝ)
    (hh : 0 < h) (hK : 0 ≤ K) (hx : x ∈ rect lo hi)
    (hG : ∀ p ∈ rect lo hi, ∀ q ∈ rect lo hi, |G p - G q| ≤ K * ‖p-q‖)
    (hbefore : ¬Hit c U (grid lo hi x h) x G (t-δ))
    (hw : w ∈ grid lo hi x h) (hit : score c (w-x) (G w) t < U^2) :
    |B + extra c U (w-x) + G w - sInf (costs c a l r (rect lo hi) x G)| ≤
      δ + Real.sqrt 2 * K * h + |B - axial c a l r| +
      beta c K * |U - width a l r| := by
  obtain ⟨H',hU⟩ := surrogate hc hu
  rw [← hU] at hbefore hit
  obtain ⟨_,hl,hr⟩ := certificate H' hc hh hK hx hG hbefore hw hit
  have hs := stability H H' (rect_convex _ _) hx hG
  unfold correction at hs
  unfold time at hl hr
  rw [hU] at hs hl hr
  obtain ⟨hsl,hsr⟩ := abs_le.mp hs
  have he := abs_le.mp (le_refl |B - axial c a l r|)
  rw [abs_le]
  constructor <;> linarith only [hl,hr,hsl,hsr,he.1,he.2]

/-- Conservative width estimates retain strict reachability of the raw
witness, independently of distance to grazing. -/
theorem conservative (H : Medium c a l r) (hc : 0 < c) (hu : 0 < U)
    (hle : U ≤ width a l r) (hx : x ∈ rect lo hi)
    (hw : w ∈ grid lo hi x h) (hit : score c (w-x) (G w) t < U^2) :
    Flight true c a l r (rect lo hi) x w (time c a l r (w-x)) ∧
    time c a l r (w-x) ≤ axial c a l r + extra c U (w-x) := by
  have hr := ((score_iff hc hu).mp hit).1
  obtain ⟨hp,hq⟩ := increase_width hu hle hr
  exact ⟨attain H (rect_convex _ _) hx hw.1 ⟨hp.le,fun _ => hp⟩,add_le_add le_rfl hq⟩

end ConicImprove.Boundary.Aligned.Ball
