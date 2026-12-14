import RegularImprove.ScopeMain

/-!
# Signed fees, oscillation rather than absolute size, and a nonconstant trace

Run the normalized problem, then add the common offset once to every label.
The inputs supply an enclosing interval [lo,hi]; the width, not its location,
controls both the numerical estimate and the range of the bucket allocation.
We prove both the integral and the discrete equation commute with this shift.
-/
noncomputable section
namespace Finsler.Regular.Dirichlet
open Finsler.RegularError Set Triangles
variable {D : Domain} {Q : Gauge D} {I A : Type*}

structure Signed (Q : Gauge D) where
  fee : E → ℝ
  p : ℝ
  lo : ℝ
  hi : ℝ
  pnn : 0 ≤ p
  compatible : p ≤ Q.m
  order : Q.m ≤ Q.M
  bounds : ∀ x, lo ≤ fee x ∧ fee x ≤ hi
  lip : ∀ x y, |fee x - fee y| ≤ p * ‖x-y‖

namespace Signed
variable (g : Signed Q)

/-- The only cap needed for the normalized run is hi−lo. -/
def normFee : Payoff Q where
  fee x := g.fee x - g.lo
  p := g.p
  cap := g.hi - g.lo
  pnn := g.pnn
  compatible := g.compatible
  order := g.order
  nonneg x := sub_nonneg.mpr (g.bounds x).1
  bounded x := sub_le_sub_right (g.bounds x).2 _
  lip x y := by rw [sub_sub_sub_cancel_right]; exact g.lip x y

inductive Journey : E → ℝ → Prop
  | stop (x : E) (he : x ∉ D.inside) : Journey x (g.fee x)
  | join (P : Arc D) (hi : P.γ 0 ∈ D.inside) {c : ℝ}
      (tail : Journey (P.γ 1) c) : Journey (P.γ 0) (Q.length P + c)

def pathValue (x : E) := sInf {c | g.Journey x c}

theorem shift_down {x : E} {c : ℝ} (h : g.Journey x c) :
    g.normFee.Journey x (c - g.lo) := by
  induction h with
  | stop _ he => exact .stop _ he
  | join P hi _ ih => rw [add_sub_assoc]; exact .join P hi ih

theorem shift_up {x : E} {c : ℝ} (h : g.normFee.Journey x c) :
    g.Journey x (c + g.lo) := by
  induction h with
  | stop x he =>
    change g.Journey x (g.fee x - g.lo + g.lo)
    rw [sub_add_cancel]
    exact .stop _ he
  | join P hi _ ih => rw [add_assoc]; exact .join P hi ih

theorem path_shift (hs : Q.Subadditive) (x : E) :
    g.pathValue x = g.normFee.pathValue x + g.lo := by
  obtain ⟨c,hc⟩ := g.normFee.tickets_ne x
  obtain ⟨t,ht,_⟩ := g.normFee.path_of_route hs hc
  have lo {v : ℝ} (hv : g.Journey x v) : g.normFee.pathValue x + g.lo ≤ v := by
    rw [g.normFee.pathValue_eq_polyValue hs]
    exact le_sub_iff_add_le.mp (g.normFee.poly_le_path hs (g.shift_down hv))
  have hb : BddBelow {c | g.Journey x c} := ⟨_,fun _ h => lo h⟩
  refine le_antisymm (sub_le_iff_le_add.mp ?_) (le_csInf ⟨_,g.shift_up ht⟩ fun _ h => lo h)
  apply le_csInf (show {c | g.normFee.Journey x c}.Nonempty from ⟨_,ht⟩)
  intro v hv
  exact sub_le_iff_le_add.mpr (csInf_le hb (g.shift_up hv))

structure Equation (G : Grid D I A) (V : I → ℝ) : Prop where
  terminal : ∀ i, ¬ G.active i → V i = g.fee (G.pos i)
  sub : ∀ i, G.active i → ∀ a, G.admissible i a → V i ≤ G.trial Q i a V
  attains : ∀ i, G.active i → ∃ a, G.admissible i a ∧ V i = G.trial Q i a V

theorem equation_iff (G : Grid D I A) (V : I → ℝ) :
    g.Equation G V ↔ Solves G g.normFee (fun i => V i - g.lo) := by
  have h (i) (hi : G.active i) (a) (ha : G.admissible i a) :
      G.trial Q i a (fun j => V j - g.lo) = G.trial Q i a V - g.lo := by
    rw [Grid.trial,Grid.trial,G.avg_sub i a V (fun _ => g.lo),G.avg_const hi ha,add_sub_assoc]
  constructor
  · intro S
    refine ⟨fun i hi => congrArg (fun t => t-g.lo) (S.terminal i hi),?_,?_⟩
    · intro i hi a ha
      rw [h _ hi _ ha]
      exact sub_le_sub_right (S.sub i hi a ha) _
    · intro i hi
      obtain ⟨a,ha,he⟩ := S.attains i hi
      exact ⟨a,ha,by rw [h _ hi _ ha,← he]⟩
  · intro S
    constructor
    · intro i hi
      have e : V i - g.lo = g.fee (G.pos i) - g.lo := S.terminal i hi
      linarith only [e]
    · intro i hi a ha
      have l := S.sub i hi a ha
      rw [h _ hi _ ha] at l
      linarith only [l]
    · intro i hi
      obtain ⟨a,ha,he⟩ := S.attains i hi
      rw [h _ hi _ ha] at he
      exact ⟨a,ha,by linarith only [he]⟩

variable {J : Type*} [Fintype I] [DecidableEq I]
    {G : Grid D I (FaceAction J)}

/-- A normalized run suffices even for arbitrarily large positive or
negative offsets. The output V has the original (signed) Dirichlet data. -/
theorem solve_signed (T : Triangles G Q) (hs : Q.Subadditive) (c : ℕ) :
    ∃ L U, Result T g.normFee c L U ∧
      let V := fun i => U i + g.lo
      (∀ W, g.Equation G W ↔ W = V) ∧
      ∀ i, G.active i →
        |V i - g.pathValue (G.pos i)| ≤ g.normFee.C * G.δ + 2 * Real.sqrt
          ((g.normFee.K ^ 2 / 2 + g.p * Q.m +
              Q.L * Q.M * (g.hi - g.lo + g.normFee.K * D.r) / Q.m) *
           (Real.sqrt 3 * (g.hi - g.lo + g.normFee.K * D.r) / (2 * Q.m) * G.δ)) := by
  obtain ⟨L,U,r⟩ := solve T g.normFee hs c
  refine ⟨L,U,r,?_,?_⟩
  · intro W
    rw [g.equation_iff,r.unique]
    constructor
    · intro h
      funext i
      exact sub_eq_iff_eq_add.mp (congrFun h i)
    · rintro rfl
      funext i; exact add_sub_cancel_right _ _
  · intro i hi
    rw [g.path_shift hs,add_sub_add_right_eq_sub]
    exact r.opt i hi

end Signed

/-- Every admissible domain has two boundary points separated in the
first coordinate, not just two points in the ambient space. -/
theorem two_boundary_points (H : Data) :
    ∃ x ∈ frontier H.Ω, ∃ y ∈ frontier H.Ω, x 0 < y 0 := by
  have vary (x : E) (hx : x ∈ H.Ω) :
      (∃ a ∈ H.Ω, a 0 < x 0) ∧ ∃ b ∈ H.Ω, x 0 < b 0 := by
    obtain ⟨ε,he,hh⟩ := Metric.isOpen_iff.mp H.isOpen x hx
    let e : E := EuclideanSpace.single 0 (ε/2)
    have hn : ‖e‖ = ε/2 := by simp [e, abs_of_pos he]
    have hc : e 0 = ε/2 := by simp [e]
    refine ⟨⟨x-e,hh ?_,?_⟩,⟨x+e,hh ?_,?_⟩⟩
    · rw [Metric.mem_ball,dist_eq_norm,sub_right_comm,sub_self,zero_sub,norm_neg,hn]
      exact half_lt_self he
    · rw [PiLp.sub_apply,hc]; exact sub_lt_self _ (half_pos he)
    · rw [Metric.mem_ball,dist_eq_norm,add_sub_cancel_left,hn]
      exact half_lt_self he
    · rw [PiLp.add_apply,hc]; exact lt_add_of_pos_right _ (half_pos he)
  have hc : ContinuousOn (fun x : E => x 0) (closure H.Ω) :=
    (EuclideanSpace.proj (0:Fin 3) : E →L[ℝ] ℝ).continuous.continuousOn
  obtain ⟨x,hx,low⟩ := H.bounded.isCompact_closure.exists_isMinOn H.nonempty.closure hc
  obtain ⟨y,hy,high⟩ := H.bounded.isCompact_closure.exists_isMaxOn H.nonempty.closure hc
  rw [H.isOpen.frontier_eq]
  refine ⟨x,⟨hx,?_⟩,y,⟨hy,?_⟩,?_⟩
  · intro h
    obtain ⟨u,hu,l⟩ := (vary x h).1
    exact not_le_of_gt l (low (subset_closure hu))
  · intro h
    obtain ⟨v,hv,l⟩ := (vary y h).2
    exact not_le_of_gt l (high (subset_closure hv))
  · obtain ⟨p,hp⟩ := H.nonempty
    obtain ⟨u,hu,l⟩ := (vary p hp).1
    exact lt_of_le_of_lt (low (subset_closure hu)) (l.trans_le (high (subset_closure hp)))

/-- Targeting one endpoint, *every* positive cap yields nonconstant
boundary values while attaining the permitted Lipschitz threshold p=m. -/
theorem nonconstant_trace (H : Data) {cap : ℝ} (hc : 0 < cap) :
    ∃ x ∈ frontier H.Ω, ∃ y ∈ frontier H.Ω,
      (distanceFee H x hc.le).fee x = 0 ∧ 0 < (distanceFee H x hc.le).fee y := by
  obtain ⟨x,hx,y,hy,hxy⟩ := two_boundary_points H
  have hn : y ≠ x := fun e => (ne_of_gt hxy) (congrArg (fun v : E => v 0) e)
  refine ⟨x,hx,y,hy,?_,?_⟩
  · simp [distanceFee,min_eq_right hc.le]
  · exact lt_min hc (mul_pos H.mpos (norm_sub_pos_iff.mpr hn))

end Finsler.Regular.Dirichlet
end
