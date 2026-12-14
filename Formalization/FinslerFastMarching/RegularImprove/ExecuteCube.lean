import RegularImprove.ExecuteCost

/-!
# An end-to-end executable family on (0,1)³, n³ active nodes

No user-supplied grid, geometric certificate, or face oracle is needed.
The input n is the number of *interior* nodes on each axis.
The cost of a positive coordinate displacement differs from the negative
one. A l∞ term forces a true three-way update at the center when n=1.
-/
namespace Finsler.Execute.Cube
open Finsler.RegularError Finsler.Execute.Octants

abbrev Site (n : ℕ) := Axis → Fin (n+2)

/-- All finite index triples, including boundary. -/
def boxList (n : ℕ) : List (Site n) :=
  (List.finRange (n+2)).flatMap fun a => (List.finRange (n+2)).flatMap fun b =>
    (List.finRange (n+2)).map fun c => ![a,b,c]

theorem box_complete {n : ℕ} (i : Site n) : i ∈ boxList n := by
  refine List.mem_flatMap.mpr ⟨i 0,List.mem_finRange _,List.mem_flatMap.mpr
    ⟨i 1,List.mem_finRange _,List.mem_map.mpr ⟨i 2,List.mem_finRange _,?_⟩⟩⟩
  funext j
  fin_cases j <;> rfl

def active (n : ℕ) : List (Site n) :=
  ((boxList n).filter (fun i => decide (∀ j, 0 < (i j).val ∧ (i j).val < n+1))).dedup

def bump {n : ℕ} (x : Fin (n+2)) (b : Bool) : Fin (n+2) :=
  if b then ⟨min (x.val+1) (n+1), by omega⟩ else ⟨x.val-1,by omega⟩

def neighbor {n : ℕ} (i : Site n) (j : Axis) (b : Bool) :=
  Function.update i j (bump (i j) b)

def step (n : ℕ) : ℚ := 1 / (n+1 : ℚ)

def input (n : ℕ) : Octants (Site n) where
  interior := active n
  neighbor := neighbor
  b _ := 3 * step n
  c _ _ b := (if b then 1 else 2) * step n

def run (n : ℕ) := (input n).solve 0

def summary (n : ℕ) : ℕ × ℚ :=
  let r := run n
  (r.1.length, r.2 (fun _ => ⟨1,by omega⟩))

theorem active_iff {n : ℕ} (i : Site n) :
    i ∈ active n ↔ ∀ j, 0 < (i j).val ∧ (i j).val < n+1 := by
  simp [active,box_complete i]

theorem step_pos (n : ℕ) : 0 < step n := by unfold step; positivity

noncomputable section
def point {n : ℕ} (i : Site n) : E :=
  (WithLp.equiv 2 (Fin 3 → ℝ)).symm fun j => (i j).val * (step n : ℝ)

theorem inside_iff {n : ℕ} (i : Site n) : i ∈ active n ↔ point i ∈ body := by
  rw [active_iff]
  have hstep : 0 < (step n : ℝ) := by exact_mod_cast step_pos n
  apply forall_congr'
  intro j
  change _ ↔ 0 < ((i j).val:ℝ) * (step n : ℝ) ∧ ((i j).val:ℝ) * (step n : ℝ) < 1
  rw [mul_pos_iff_of_pos_right hstep,Nat.cast_pos]
  have hh : (step n : ℝ) = 1 / (n+1:ℝ) := by simp [step]
  rw [hh,← mul_div_assoc,mul_one, div_lt_iff₀ (by positivity),one_mul]
  norm_cast

theorem position {n : ℕ} (i : Site n) (hi : i ∈ active n) (j : Axis) (b : Bool) :
    point (neighbor i j b) - point i = edge (step n) j b := by
  obtain ⟨hl,hu⟩ := (active_iff i).mp hi j
  apply PiLp.ext
  intro k
  simp only [point,PiLp.sub_apply,WithLp.equiv_symm_pi_apply,edge,EuclideanSpace.single_apply]
  by_cases e : k = j
  · subst k
    cases b
    · simp only [neighbor,Function.update_self,bump,Bool.false_eq_true,if_false,
        if_true,Nat.cast_sub (by omega : 1 ≤ (i j).val),sign,Nat.cast_one]
      ring
    · simp only [neighbor,Function.update_self,bump,if_true,
        min_eq_left (show (i j).val+1 ≤ n+1 from hu),Nat.cast_add,Nat.cast_one,sign]
      ring
  · simp [neighbor,e,Function.update_of_ne e]

def layout (n : ℕ) : Layout domain (input n) where
  pos := point
  h := step n
  pos_h := by exact_mod_cast step_pos n
  inside := inside_iff
  step := position
  bnn _ _ := mul_nonneg (by norm_num) (step_pos n).le
  cpos _ _ _ b := mul_pos (by cases b <;> norm_num) (step_pos n)

theorem agrees (n : ℕ) : (layout n).Matches gauge := by
  intro i _ v
  have hh : 0 < (step n:ℝ) := by exact_mod_cast step_pos n
  change fare ((step n : ℝ) • v) = (input n).gaugeCost i v
  rw [fare_hom _ hh.le, fare, mul_add, Finset.mul_sum]
  simp only [gaugeCost, input, height, Rat.cast_mul, Rat.cast_ofNat,
    Bool.false_eq_true, if_false, if_true,Rat.cast_one,axisCost]
  congr 1
  · ring
  · apply Finset.sum_congr rfl
    intro j _
    ring

/-- An explicit infinite family of genuine regular 3D examples. All inputs
to the executable function `run` are computed from n. -/
theorem cube_3d (n : ℕ) :
    (run n).1.Nodup ∧ (run n).1.toFinset = (active n).toFinset ∧
    (run n).1.length = (active n).toFinset.card ∧
    (∀ u, (layout n).grid.Solves gauge u ↔ u = Table.lift (run n).2) ∧
    ∀ i ∈ active n, |((run n).2 i : ℝ) - gauge.pathValue (point i)| ≤
      gauge.M * (step n : ℝ) + 2 * Real.sqrt
        ((gauge.M ^ 2 / 2 + gauge.L * gauge.M ^ 2 * domain.r / gauge.m) *
          (Real.sqrt 3 * gauge.M * domain.r / (2 * gauge.m) * (step n : ℝ))) :=
  (layout n).executable_3d gauge (agrees n) subadd

end
end Finsler.Execute.Cube
