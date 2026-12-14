import RegularImprove.SharpRefresh

/-!
# Equivalence and event accounting for the two-level queue

Every legal bucket trace is realizable with the blocked queue, and *vice
versa*, including ties. A step reads k minima, scans for a winner within one
block, rebuilds that block after extraction, and merges each incident
candidate twice (site and block). Direct-address storage and supplied
reverse incidence are explicit model assumptions; this is not a bit-cost
or wall-clock estimate.
-/
noncomputable section
namespace Finsler.Regular.Blocks
open Finsler.RegularError Triangles
open scoped Classical
variable {I J R : Type*} [DecidableEq I] [Fintype I] [LinearOrder R] {W : Finset I} {k : ℕ}
  {Ω : Domain} {G : Grid Ω I (FaceAction J)} {Q : Gauge Ω}
  {rank : ℝ → R} (T : Triangles G Q)
  (D : Layout (march G Q rank).interior k) {q : Table I k}
  {g u : I → ℝ} {cap : ℝ}

/-- Neither final labels nor any optimality premise are used by a step. -/
inductive Trace (T : Triangles G Q) (D : Layout (march G Q rank).interior k)
    (cap : ℝ) : Finset I → (I → ℝ) → Table I k → List I → (I → ℝ) → Prop where
  | done (g : I → ℝ) (q : Table I k) : Trace T D cap ∅ g q [] g
  | step {W : Finset I} {g : I → ℝ} {q : Table I k} {x : I} {t : ℝ}
      {L : List I} {u : I → ℝ}
      (hx : x ∈ W) (ht : q.label x = some t)
      (win : ∀ r s, q.best r = some s → rank t ≤ rank s)
      (tail : Trace T D cap (W.erase x) (Function.update g x t)
        (advance T D W g cap q x t) L u) :
      Trace T D cap W g q (x :: L) u

theorem trace_iff (hv : (march G Q rank).Valid) (hW : W ⊆ (march G Q rank).interior)
    (sol : (march G Q rank).Solves W g u) (hc : ∀ i ∈ W, u i ≤ cap)
    (h : Valid D W (costs G Q W g cap) q) (L : List I) (V : I → ℝ) :
    Trace T D cap W g q L V ↔ (march G Q rank).Run W g L V := by
  induction L generalizing W g q with
  | nil =>
    constructor
    · intro r; cases r; exact .done _
    · intro r; cases r; exact .done _ _
  | cons x L ih =>
    have tail {t : ℝ} (p : (march G Q rank).Pick W g x t) :=
      ih (Finset.Subset.trans (Finset.erase_subset x W) hW)
        ((p.step_iff hv hW).mp sol)
        (fun i hi => hc i (Finset.mem_of_mem_erase hi)) (advance_valid T hW p.1 t h)
    constructor
    · intro a
      cases a with
      | step hx ht win rest =>
        have p := (pick_iff hv hW sol hc h).mpr ⟨hx,ht,win⟩
        exact .step p ((tail p).mp rest)
    · intro a
      cases a with
      | step p rest =>
        obtain ⟨hx,ht,win⟩ := (pick_iff hv hW sol hc h).mp p
        exact .step hx ht win ((tail p).mpr rest)

theorem replay (hv : (march G Q rank).Valid) {L : List I}
    (r : (march G Q rank).Run (march G Q rank).interior g L u) (hc : ∀ i, u i ≤ cap)
    (L' : List I) (V : I → ℝ) :
    Trace T D cap (march G Q rank).interior g (start T D g cap) L' V ↔
      (march G Q rank).Run (march G Q rank).interior g L' V :=
  trace_iff T D hv (Finset.Subset.refl _)
    ((r.solution_iff hv (Finset.Subset.refl _) u).mpr rfl) (fun i _ => hc i)
    (start_valid T D g cap) L' V

section Count
variable {A : Finset I} (B : Layout A k)

/-- Charge the two within-block scans at the actual size of that block.
The face charge covers a visit, an oracle minimum at cost c, and two key
merges. Inactive owners may be skipped but are still counted. -/
def stepCost (x : I) (c : ℕ) : ℕ :=
  1 + k + 2 * (B.block (B.owner x)).card +
    (batch A (fun i => T.touched i x)).toList.length * (3+c)

/-- Allow N(k+1) initialization slots, enough for the N labels and k
minima if N>0; the empty instance needs no queue. -/
def work (L : List I) (c : ℕ) : ℕ :=
  A.card * (1 + k) + (batch A T.faces).toList.length * (3+c) +
    (L.map (fun x => stepCost T B x c)).sum

omit [Fintype I] in
theorem steps_le (L : List I) (c : ℕ) :
    (L.map (fun x => stepCost T B x c)).sum ≤
      L.length * (1 + 3*k) + (L.map (T.visits A)).sum * (3+c) := by
  induction L with
  | nil => simp
  | cons x L ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,stepCost]
    have h := Nat.mul_le_mul_right (3+c) (reverse_size T A x)
    unfold stepCost at ih
    linarith only [ih,h,B.small (B.owner x)]

theorem work_bounds {L : List I} (r : (march G Q rank).Run A g L u) (c : ℕ) :
    A.card ≤ work T B L c ∧
    work T B L c ≤ A.card * (2 + 4*k) + 4 * T.faceCount A * (3+c) := by
  unfold work
  constructor
  · have h : A.card ≤ A.card * (1+k) := Nat.le_mul_of_pos_right _ (by omega)
    omega
  · have hs := steps_le T B L c
    rw [r.once.2.2] at hs
    have hc := Nat.mul_le_mul_right (3+c) (T.face_calls r)
    have hfirst := Nat.mul_le_mul_right (3+c) (first_size T A)
    linarith only [hs,hc,hfirst]

end Count
end Finsler.Regular.Blocks
end
