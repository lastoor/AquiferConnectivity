import RegularImprove.ScopeTieBarrier

/-!
# Sharpness for an explicit exact-rational 3D fast marcher

The domain and gauge are fixed, as is the eight-face stencil. At the
origin the continuum cost is 1. For h=1/(n+1), n≥8, the deficit of the
computed value is at least (3/22)√h−4h. For n≥4095 we give a pure
square-root lower bound alongside the general O(√h) upper bound.
The proof quantifies over every resolution, not a numerical fit.

This is a worst-case witness for this class and this fixed scheme.
It says nothing against faster rates for smooth gauges without corners,
different stencils, or interface-aware solvers.
-/
namespace Finsler.Regular.OctantTie
open Finsler.Execute Finsler.Execute.Cube Finsler.Execute.Fast Finsler.RegularError

theorem cube_nodup (n : ℕ) : (boxList n).Nodup := by
  have full : (boxList n).toFinset = Finset.univ := by
    ext i
    simp [box_complete]
  have count : (boxList n).length = (n+2)^3 := by
    simp only [boxList,List.length_flatMap,List.length_map,List.length_finRange,
      List.map_const',List.sum_replicate,smul_eq_mul]
    ring
  apply List.dedup_eq_self.mp
  apply (List.dedup_sublist _).eq_of_length
  have eq : (boxList n).dedup.toFinset = (boxList n).toFinset := by ext; simp
  rw [← List.toFinset_card_of_nodup (List.nodup_dedup _),eq,full,Finset.card_univ,
    count, Fintype.card_fun]
  simp [Axis]

theorem members_nodup (n : ℕ) : (members n).Nodup := (cube_nodup _).filter _

def plan (n : ℕ) : Plan (octants n) (Box.size (2*n+1)) where
  addr := Box.addr _
  seed := members n
  complete _ := Iff.rfl
  active i := inside (n := n) i
  inside i := by
    change inside (n := n) i = true ↔ i ∈ members n
    simp [members,box_complete]
  back := Box.back
  reverse _ _ k hk := Box.touches (internal hk)

def march (n : ℕ) := (plan n).solve 0
def labels (n : ℕ) := (plan n).result 0
def origin (n : ℕ) := labels n (center n)

theorem same (n : ℕ) : labels n = (result n).2 :=
  (plan n).equivalent (layout n).proper Box.back_size (members_nodup n) 0

theorem grid_eq (n : ℕ) (U : Node n → ℝ) :
    (layout n).grid.Solves Q U ↔ U = Table.lift (labels n) := by
  rw [same]
  exact (layout n).solve_grid Q (agrees n) _

theorem accounting (n : ℕ) :
    let N := (members n).length
    (march n).order.Nodup ∧ (march n).order.toFinset = (members n).toFinset ∧
    (march n).order.length = N ∧ (march n).visits = 8*N ∧
    (march n).batches ≤ 7*N ∧ masks.length * (march n).batches ≤ 49*N := by
  obtain ⟨hr,hv,hb⟩ := (plan n).run_count (layout n).proper Box.back_size
    (members_nodup n) 0
  obtain ⟨nd,eq,len⟩ := hr.once
  have len' : (march n).order.length = (members n).length :=
    len.trans (List.toFinset_card_of_nodup (members_nodup n))
  refine ⟨nd,eq,len',hv,hb,?_⟩
  rw [mask_count]
  exact (Nat.mul_le_mul_left 7 hb).trans_eq (by rw [← Nat.mul_assoc]; rfl)

noncomputable section
variable {n : ℕ}

theorem center_coordinates (n : ℕ) :
    s (center n) = 1 + 4 * (mesh n:ℝ) ∧ d (center n) = 0 := by
  rw [s,d,if_pos (inside_halo (center_active _)),if_pos (inside_halo (center_active _)),
    center_zero]
  simp [axisForm]

/-- Explicit lower estimate, including the cost of the exterior halo. -/
theorem deficit (hn : 8 ≤ n) :
    3/22 * Real.sqrt (mesh n) - 4 * (mesh n:ℝ) ≤ Q.pathValue 0 - (origin n:ℝ) := by
  have he := center_coordinates n
  have hs : 1 ≤ s (center n) := by
    rw [he.1]
    exact le_add_of_nonneg_right (mul_nonneg (by norm_num) (mesh_pos_real n).le)
  have h := (witness hn).loss ((grid_eq n _).mpr rfl) (center n) he.2 hs
  change 3/(6*3+4) * Real.sqrt (mesh n) ≤ s (center n) - (origin n:ℝ) at h
  rw [he.1] at h
  rw [exact_origin]
  linarith only [h]

/-- The general upper bound and a strict square-root lower bound on the
same physical input, for the same exact priority-queue implementation. -/
theorem sharp_3d (hn : 4095 ≤ n) :
    (13:ℝ)/176 * Real.sqrt (mesh n) ≤ Q.pathValue 0 - (origin n:ℝ) ∧
    |(origin n:ℝ) - Q.pathValue 0| ≤
      Q.M * (mesh n:ℝ) + 2 * Real.sqrt
        ((Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) *
          (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * (mesh n:ℝ))) := by
  constructor
  · have h : Real.sqrt (mesh n) ≤ 1/64 := by
      apply Real.sqrt_le_iff.mpr
      refine ⟨by norm_num,?_⟩
      rw [mesh_eq,div_le_iff₀ (by positivity)]
      linarith only [show (4095:ℝ) ≤ n by exact_mod_cast hn]
    have e := mul_le_mul_of_nonneg_left h (Real.sqrt_nonneg (mesh n))
    rw [← sq,Real.sq_sqrt (mesh_pos_real n).le] at e
    linarith only [e,deficit (n := n) (by omega)]
  · have h := path_optimized ((grid_eq n _).mpr rfl) subadd (center n) (center_active n)
    change |(origin n:ℝ) - Q.pathValue (loc (center n))| ≤ _ at h
    rw [center_zero] at h
    exact h

end
end Finsler.Regular.OctantTie
