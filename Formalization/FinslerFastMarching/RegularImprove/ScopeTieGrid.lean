import RegularImprove.ScopeTieDomain
import RegularImprove.ExecutePriority

/-!
# A concrete grid for the lower bound

Every lattice site at spacing 1/(n+1) in [-1,1]³ is represented.
The active list is computed with rational arithmetic and is proved to
pick precisely the sites inside the open F₀ unit ball. No unknown
ties, rankings, or minimizing actions are inputs to the program.
-/

namespace Finsler.Regular.OctantTie
open Finsler.Execute Finsler.Execute.Octants Finsler.Execute.Cube Finsler.RegularError

abbrev Node (n : ℕ) := Site (2*n+1)

def mesh (n : ℕ) : ℚ := 2 * step (2*n+1)
def center (n : ℕ) : Node n := fun _ => ⟨n+1,by omega⟩
def coord {n : ℕ} (i : Node n) (j : Axis) : ℚ := ((i j).val:ℚ) * mesh n - 1
def ballTest {n : ℕ} (i : Node n) : ℚ :=
  3 * max |coord i 0| (max |coord i 1| |coord i 2|) +
    ∑ j, max (coord i j) (-2 * coord i j)

def inside {n : ℕ} (i : Node n) : Bool := decide (ballTest i < 1)
def members (n : ℕ) := (boxList (2*n+1)).filter (fun i => inside (n := n) i)

def octants (n : ℕ) : Octants (Node n) where
  interior := members n
  neighbor := Cube.neighbor
  b _ := 3 * mesh n
  c _ _ b := (if b then 1 else 2) * mesh n

def result (n : ℕ) := (octants n).solve 0

noncomputable section
variable {n : ℕ}

def loc (i : Node n) : E := (WithLp.equiv 2 (Fin 3 → ℝ)).symm (fun j => (coord i j:ℝ))

theorem mesh_eq (n : ℕ) : (mesh n:ℝ) = 1/((n:ℝ)+1) := by
  simp only [mesh,step,Rat.cast_mul,Rat.cast_ofNat,Rat.cast_div,Rat.cast_one,
    Rat.cast_add,Rat.cast_natCast,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat,Nat.cast_one]
  field_simp
  ring

theorem mesh_pos (n : ℕ) : 0 < mesh n := mul_pos (by norm_num) (step_pos _)

theorem mesh_pos_real (n : ℕ) : 0 < (mesh n:ℝ) := by exact_mod_cast mesh_pos n

theorem mesh_small (hn : 8 ≤ n) : (mesh n:ℝ) ≤ 1/9 := by
  rw [mesh_eq,div_le_iff₀ (by positivity)]
  linarith only [show (8:ℝ) ≤ n by exact_mod_cast hn]

theorem center_zero (n : ℕ) : loc (center n) = 0 := by
  ext j
  change (↑(coord (center n) j):ℝ) = 0
  simp [coord,center,mesh_eq,mul_div_cancel₀,show (n:ℝ)+1 ≠ 0 by positivity]

theorem height_max (x : E) :
    height x = max |x 0| (max |x 1| |x 2|) := by
  apply le_antisymm
  · unfold height top
    apply Finset.sup'_le
    intro j _
    fin_cases j
    · exact le_max_left _ _
    · exact le_max_of_le_right (le_max_left _ _)
    · exact le_max_of_le_right (le_max_right _ _)
  · exact max_le (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ _))
      (max_le (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ _))
        (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ _)))

theorem ballTest_eq (i : Node n) : (ballTest i:ℝ) = fare (loc i) := by
  rw [ballTest,fare,height_max]
  simp only [Rat.cast_add,Rat.cast_mul,Rat.cast_ofNat,Rat.cast_max,Rat.cast_abs,
    Rat.cast_sum,Rat.cast_neg,axis_cost]
  rfl

theorem members_iff (i : Node n) : i ∈ members n ↔ loc i ∈ region := by
  change i ∈ members n ↔ fare (loc i) < 1
  rw [← ballTest_eq]
  simp only [members,List.mem_filter, box_complete, true_and,inside,decide_eq_true_eq]
  norm_cast

theorem center_active (n : ℕ) : center n ∈ members n :=
  (members_iff _).mpr (by rw [center_zero]; exact origin_inside)

theorem loc_eq (i : Node n) (j : Axis) : loc i j = 2 * point i j - 1 := by
  change (↑(coord i j):ℝ) = 2 * (↑(i j).val * (step (2*n+1):ℝ)) - 1
  rw [coord,mesh]
  push_cast
  ring

theorem internal {i : Node n} (hi : i ∈ members n) : i ∈ active (2*n+1) := by
  apply (inside_iff i).mpr
  intro j
  have hl : ‖loc i‖ < 1 := (fare_lower _).trans_lt ((members_iff i).mp hi)
  have hc := (PiLp.norm_apply_le (loc i) j).trans_lt hl
  rw [Real.norm_eq_abs,abs_lt,loc_eq] at hc
  exact ⟨by linarith,by linarith⟩

theorem displacement {i : Node n} (hi : i ∈ members n) (j : Axis) (b : Bool) :
    loc (n := n) (Cube.neighbor i j b) - loc i = edge (mesh n) j b := by
  apply PiLp.ext
  intro k
  have e := congrArg (fun v : E => v k) (position i (internal hi) j b)
  dsimp only at e
  rw [PiLp.sub_apply,edge,EuclideanSpace.single_apply] at e
  rw [PiLp.sub_apply,loc_eq,loc_eq,edge,EuclideanSpace.single_apply,mesh]
  push_cast
  split <;> split at e <;> first | contradiction | linarith

def layout (n : ℕ) : Layout D (octants n) where
  pos := loc
  h := mesh n
  pos_h := mesh_pos_real n
  inside := members_iff
  step _ hi := displacement hi
  bnn _ _ := mul_nonneg (by norm_num) (mesh_pos n).le
  cpos _ _ _ b := mul_pos (by cases b <;> norm_num) (mesh_pos n)

theorem agrees (n : ℕ) : (layout n).Matches Q := by
  intro i _ v
  change fare ((mesh n : ℝ) • v) = (octants n).gaugeCost i v
  rw [fare_hom _ (mesh_pos_real n).le, fare, mul_add, Finset.mul_sum]
  simp only [gaugeCost,octants,height,Rat.cast_mul,Rat.cast_ofNat,
    Bool.false_eq_true,if_false,if_true,Rat.cast_one,axisCost]
  congr 1
  · ring
  · apply Finset.sum_congr rfl
    intro j _
    ring

theorem solves (n : ℕ) : (layout n).grid.Solves Q (Table.lift (result n).2) :=
  ((layout n).solve_grid Q (agrees n) _).mpr rfl

end
end Finsler.Regular.OctantTie
