import RegularImprove.SharpQueries

/-!
# Pruned regular solver with a dyadic gauge-query certificate

In the moderate regime the setup result counts gauge-value reads needed
to determine the faces, including all visited internal cells. Neither
exact-real operation costs nor primitive-ray conversion, graph assembly
or reverse-list construction is charged by this separate estimate.
Outside the moderate regime there is no setup bound here.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount Triangles
open scoped Classical

namespace Hybrid.Pruned
variable {F : E → ℝ} {m M : ℝ}

/-- A single depth determined by the comparison constants alone. -/
def cutoff (m M : ℝ) :=
  if h : ∃ J : ℕ, 3*M/2 ≤ m*2^J ∧ (2:ℝ)^J ≤ 3*(M/m) then Nat.find h else 0

theorem cutoff_ok (G : GaugeBounds F m M) :
    3*M/2 ≤ m*2^(cutoff m M) ∧ (2:ℝ)^(cutoff m M) ≤ 3*(M/m) := by
  rw [cutoff,dif_pos (depth G)]
  exact Nat.find_spec (depth G)

def costCap (κ : ℝ) := min (104040*κ) (1440*κ^2)

/-- A call is a single gauge-value query, distinct from an exact
face-oracle minimum. Both multiple reads at one point and coincident
probe values on different charts are charged at most five per cell. -/
structure Transcript (F : E → ℝ) (m M : ℝ) (T : Finset Snap.Record) : Prop where
  exact_faces : T = output F m M (cutoff m M)
  cardinal : (reads F m M (cutoff m M)).card ≤ calls F m M (cutoff m M)
  reads_bound : (calls F m M (cutoff m M) : ℝ) ≤ costCap (M/m)
  determined : ∀ F' : E → ℝ, (∀ z ∈ reads F m M (cutoff m M), F z = F' z) →
    output F' m M (cutoff m M) = T

theorem available (G : GaugeBounds F m M) :
    ∃ T, Improved F m M T ∧ (moderate (M/m) → Transcript F m M T) := by
  by_cases ok : moderate (M/m)
  · obtain ⟨hl,hu⟩ := cutoff_ok G
    exact ⟨output F m M (cutoff m M),improved G hl hu ok,fun _ =>
      ⟨rfl,reads_le _ _ _ _,calls_le G hl hu,fun _ h => (Pruned.determined h).symm⟩⟩
  · obtain ⟨T,hT⟩ := improved_stencil G
    exact ⟨T,hT,fun h => (ok h).elim⟩

def total (B : SharpGrid) : ℕ :=
  ∑ i ∈ B.interior, calls (B.input.F (B.pos i)) B.input.m B.input.M
    (cutoff B.input.m B.input.M)

/-- At each active site we can give the query transcript for exactly the
record set used by that owner, not merely a smaller abstract subcover. -/
structure Setup (B : SharpGrid) : Prop where
  local_reads : ∀ i ∈ B.interior, Transcript (B.input.F (B.pos i)) B.input.m B.input.M
    (B.fan.faces i)
  total_reads : (total B : ℝ) ≤ (B.interior.card : ℝ) * costCap B.κ

theorem setup {B : SharpGrid} (h : ∀ i ∈ B.interior,
    Transcript (B.input.F (B.pos i)) B.input.m B.input.M (B.fan.faces i)) :
    Setup B := by
  refine ⟨h,?_⟩
  unfold total
  rw [Nat.cast_sum]
  simpa only [Finset.sum_const,nsmul_eq_mul] using
    Finset.sum_le_sum (s := B.interior) (fun i hi => (h i hi).reads_bound)

end Hybrid.Pruned

def prunedMesh (H : Data) {h : ℝ} (hh : 0 < h) : SharpGrid where
  input := H
  h := h
  positive := hh
  make := fun hg => ⟨_,(Classical.choose_spec (Hybrid.Pruned.available hg)).1.cert⟩

theorem pruned_selection (H : Data) {h : ℝ} (hh : 0 < h) :
    let B := prunedMesh H hh
    Hybrid.Selected B ∧ (Hybrid.moderate B.κ → Hybrid.Pruned.Setup B) := by
  let B := prunedMesh H hh
  constructor
  · intro x hx
    rw [SharpGrid.faces,dif_pos hx]
    exact (Classical.choose_spec (Hybrid.Pruned.available (B.local_gauge hx))).1
  · intro ok
    apply Hybrid.Pruned.setup
    intro i hi
    have ha : i.index ∈ B.baseGrid.interior := mem_interior.mp hi
    change Hybrid.Pruned.Transcript _ _ _ (B.faces i.index)
    rw [SharpGrid.faces,dif_pos ha]
    exact (Classical.choose_spec (Hybrid.Pruned.available (B.local_gauge ha))).2 ok

/-- Geometry, solver correctness, the joint N–κ marching estimate, and
a separate gauge-query bound for the moderate branch. The active-site
count N is shared by both bounds. -/
theorem pruned_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := prunedMesh H hh
    ∃ L U, B.Switched c L U ∧
      (Hybrid.moderate B.κ → Hybrid.Pruned.Setup B ∧ Hybrid.Estimate B U) := by
  let B := prunedMesh H hh
  obtain ⟨sel,ready⟩ := pruned_selection H hh
  obtain ⟨L,U,r⟩ := B.solve c
  exact ⟨L,U,r.pack sel,fun ok => ⟨ready ok,sel.estimate ok r.result.solves⟩⟩

end Finsler.Regular
end
