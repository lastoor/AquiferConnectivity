import RegularImprove.ExecuteBox
import RegularImprove.ScopeLayerMain

/-! # From a priority-queue executable to continuous path values

The two inputs below are assembled directly, without constructing the
deduplicated list used in the reference implementation.
-/
namespace Finsler.Execute.Fast
open Finsler.Execute.Cube

def uniform (n : ℕ) : Box.Field n where
  b _ := 3 * step n
  c _ _ b := (if b then 1 else 2) * step n

def march (n : ℕ) := (uniform n).plan.solve 0

def labels (n : ℕ) := (uniform n).plan.result 0

/-- Camera-ready replay tuple: accepted, refreshed, local batches,
label of the first interior site (the query is a boundary site at n=0). -/
def sample (n : ℕ) : ℕ × ℕ × ℕ × ℚ :=
  let r := march n
  (r.order.length,r.visits,r.batches,
    (uniform n).plan.label 0 r.values (fun _ => ⟨1,by omega⟩))

theorem same_labels (n : ℕ) : labels n = (run n).2 :=
  (uniform n).same_labels (layout n).proper 0

theorem priority_3d (n : ℕ) :
    let r := march n
    r.order.Nodup ∧ r.order.toFinset = (active n).toFinset ∧ r.order.length = n^3 ∧
    r.visits = 8*n^3 ∧ r.batches ≤ 7*n^3 ∧ masks.length*r.batches ≤ 49*n^3 ∧
    (∀ u, (layout n).grid.Solves gauge u ↔ u = Table.lift (labels n)) ∧
    ∀ i ∈ active n, |(labels n i:ℝ) - gauge.pathValue (point i)| ≤
      gauge.M * (step n : ℝ) + 2 * Real.sqrt
        ((gauge.M ^ 2 / 2 + gauge.L * gauge.M ^ 2 * domain.r / gauge.m) *
          (Real.sqrt 3 * gauge.M * domain.r / (2 * gauge.m) * (step n : ℝ))) := by
  obtain ⟨hd,he,hl,hv,hb,hm,_⟩ := (uniform n).checks (layout n).proper 0
  refine ⟨hd,he,hl,hv,hb,hm,?_⟩
  rw [same_labels]
  exact (cube_3d n).2.2.2

end Finsler.Execute.Fast

namespace Finsler.Regular.Layer.Medium
open Finsler.Execute Finsler.Execute.Cube Finsler.Execute.Fast

variable (S : Medium)

def field (n : ℕ) : Box.Field n where
  b i := 3 * (S.slow i * step n)
  c i _ d := (if d then 1 else 2) * (S.slow i * step n)

def priority (n : ℕ) := (S.field n).plan.solve (S.boundary n)
def fastLabels (n : ℕ) := (S.field n).plan.result (S.boundary n)

theorem agree_priority (n : ℕ) : S.fastLabels n = (S.solve n).2 :=
  (S.field n).same_labels (S.layout n).proper (S.boundary n)

theorem priority_transmission (n : ℕ) :
    let r := S.priority n
    r.order.Nodup ∧ r.order.toFinset = (active n).toFinset ∧ r.order.length = n^3 ∧
    r.visits = 8*n^3 ∧ r.batches ≤ 7*n^3 ∧ masks.length*r.batches ≤ 49*n^3 ∧
    (∀ u, (S.data n).table.SolvesReal (Table.lift (S.boundary n)) u ↔
      u = Table.lift (S.fastLabels n)) ∧
    ∀ i ∈ active n, 0 ≤ (S.fastLabels n i:ℝ) - S.pathValue (point i) ∧
      (S.fastLabels n i:ℝ) - S.pathValue (point i) ≤ 2 * ((S.a:ℝ) - S.b) * step n := by
  obtain ⟨hd,he,hl,hv,hb,hm,hu⟩ := (S.field n).checks (S.layout n).proper (S.boundary n)
  refine ⟨hd,he,hl,hv,hb,hm,hu,?_⟩
  rw [S.agree_priority]
  exact fun i hi => S.error hi

theorem priority_aligned (k : ℕ) (i : Site (2*k+1)) (hi : i ∈ active (2*k+1)) :
    (S.fastLabels _ i:ℝ) = S.pathValue (point i) := by
  rw [S.agree_priority]
  exact S.exact_aligned hi

theorem priority_sharp (k : ℕ) (hk : 0 < k) :
    IsGreatest {e : ℝ | ∃ i ∈ active (2*k),
      |(S.fastLabels (2*k) i:ℝ) - S.pathValue (point i)| = e}
      (2 * ((S.a:ℝ)-S.b) * step (2*k)) := by
  rw [S.agree_priority]
  exact S.sharp k hk

end Finsler.Regular.Layer.Medium
