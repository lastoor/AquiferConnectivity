import RegularImprove.AccuracyDescent

/-!
# The upper error estimate using transverse interpolation noise

At the doubled maximum, move in the direction selected by the continuous
problem and compare every successor with its own distance along this
direction. Price only the centered transverse mismatch quadratically.
The comparison consumes one jump radius near the boundary.
-/

namespace Finsler.Accuracy
open Finsler.RegularError
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}
variable {q R ε a b : ℝ}

def charge (Q : Gauge D) (q R ε : ℝ) :=
  3*shift Q R + (Q.L*Q.M*ε + kpen ε*q)/Q.m

theorem charge_min (Q : Gauge D) (hq : 0 ≤ q) (he : 0 < ε) :
    3*shift Q R ≤ charge Q q R ε := by
  have := Q.mpos
  have := Q.Mpos
  have := Q.Lnn
  have := kpen_pos he
  exact le_add_of_nonneg_right (by positivity : 0 ≤ (Q.L*Q.M*ε + kpen ε*q)/Q.m)

theorem charge_nn (Q : Gauge D) (hq : 0 ≤ q) (hR : 0 ≤ R) (he : 0 < ε) :
    0 ≤ charge Q q R ε :=
  le_trans (mul_nonneg (by norm_num) (shift_nn Q hR)) (charge_min Q hq he)

variable {i : I} {d : A} {y : E}

theorem weighted_descent (hi : G.active i) (hd : G.admissible i d)
    (S : Split G i d q R) (hy : y ∈ D.inside)
    (desc : ∀ j, (1-3*shift Q R)*Q.F y (S.v j) ≤
      Q.polyValue y - Q.polyValue (y + S.v j)) :
    (1-3*shift Q R)*Q.F y (G.w i d) ≤
      ∑ j, G.p i d j * (Q.polyValue y - Q.polyValue (y + S.v j)) := by
  rw [← S.weighted_ray hi hd (Q.hom _ (D.incl hy)), Finset.mul_sum]
  apply Finset.sum_le_sum
  intro j _
  rw [mul_left_comm (1-3*_) (G.p i d j)]
  exact mul_le_mul_of_nonneg_left (desc j) (G.pnn i hi d hd j)

theorem doubled_drop (s : G.Solves Q U) (hi : G.active i) (hd : G.admissible i d)
    (S : Split G i d q R) (he : 0 < ε) (ha : a < 1)
    (ball : ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside)
    (mx : ∀ j z, z ∈ D.body → (1-a)*U j - Q.polyValue z - pen ε (G.pos j) z ≤
      (1-a)*U i - Q.polyValue y - pen ε (G.pos i) y) :
    (∑ j, G.p i d j * (Q.polyValue y - Q.polyValue (y + S.v j))) ≤
      (1-a)*Q.F (G.pos i) (G.w i d) + kpen ε * (q*‖G.w i d‖) := by
  have h := G.weighted_le hi hd
    (f := fun j => (Q.polyValue y - Q.polyValue (y + S.v j)) +
      (1-a)*U (G.next i d j))
    (g := fun j => ((1-a)*U i - pen ε (G.pos i) y) +
      pen ε (G.pos (G.next i d j)) (y + S.v j))
    (fun j => by
      have hm := mx (G.next i d j) (y + S.v j)
        (D.incl (ball _ (by rw [add_sub_cancel_left]; exact S.radius j)))
      dsimp only
      linarith only [hm])
  simp only [mul_add, Finset.sum_add_distrib] at h
  have ha' : (∑ j, G.p i d j * ((1-a)*U (G.next i d j))) = (1-a)*G.avg i d U :=
    G.avg_mul i d (1-a) U
  rw [G.weighted_const hi hd ((1-a)*U i - pen ε (G.pos i) y),ha'] at h
  have hsub := mul_le_mul_of_nonneg_left (s.sub i hi d hd) (sub_nonneg.mpr ha.le)
  unfold Grid.trial at hsub
  linarith only [h,hsub,S.weighted_pen hi hd he y]

theorem upper_gap (hi : G.active i) (hd : G.admissible i d)
    (he : 0 < ε) (hq : 0 ≤ q) (hR : 0 ≤ R)
    (gap : charge Q q R ε < a) (ha : a < 1) (hy : y ∈ D.inside)
    (sep : ‖G.pos i-y‖ ≤ Q.M * ε)
    (h : (1-3*shift Q R)*Q.F y (G.w i d) ≤
      (1-a)*Q.F (G.pos i) (G.w i d) + kpen ε * (q*‖G.w i d‖)) : False := by
  have hm := Q.mpos
  have hL := Q.Lnn
  have hM := Q.Mpos
  have small := (charge_min Q hq he).trans_lt gap
  have hgap := mul_lt_mul_of_pos_right ((div_lt_iff₀ hm).mp
    (lt_sub_iff_add_lt'.mpr gap)) (G.wpos hi hd)
  have hcost := mul_le_mul_of_nonneg_left (Q.lower _ (G.mem hi) (G.w i d))
    (sub_nonneg.mpr small.le)
  have hp : 0 ≤ 1-3*shift Q R := sub_nonneg.mpr (small.trans ha).le
  have hvar := mul_le_mul_of_nonneg_left
    (abs_le.mp (variation hi (D.incl hy) (G.w i d) sep)).2 hp
  have hzero := shift_nn Q hR
  have hx : 0 ≤ (3*shift Q R)*(Q.L*Q.M*ε*‖G.w i d‖) := by positivity
  linarith only [hgap,hcost,hvar,hx,h]

theorem upper_exclusion (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 < R) (hq : 0 ≤ q) (he : 0 < ε)
    (gap : charge Q q R ε < a) (ha : a < 1) (hi : G.active i)
    (hy : y ∈ D.inside) (ball : ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside)
    (mx : ∀ j z, z ∈ D.body → (1-a)*U j - Q.polyValue z - pen ε (G.pos j) z ≤
      (1-a)*U i - Q.polyValue y - pen ε (G.pos i) y) : False := by
  have sep := separation (x := G.pos i) he hy Q.Mpos
    (fun z hz => by linarith only [mx i z hz, Q.poly_diff z y])
  obtain ⟨v,hv,desc⟩ := descent hs hy hR ball ((charge_min Q hq he).trans (gap.trans ha).le)
  obtain ⟨d,hd,t,ht,hwt⟩ := G.along hi (show 0 < ‖v‖ by rwa [hv])
  obtain ⟨S⟩ := quality i hi d hd
  apply upper_gap hi hd he hq hR.le gap ha hy sep
  refine le_trans (weighted_descent hi hd S hy ?_) (doubled_drop s hi hd S he ha ball mx)
  intro j
  obtain ⟨u,hu,he'⟩ := S.along j
  exact desc _ (S.radius j) ⟨u*t,mul_nonneg hu ht.le,by rw [he', hwt, mul_smul]⟩

end
end Finsler.Accuracy
