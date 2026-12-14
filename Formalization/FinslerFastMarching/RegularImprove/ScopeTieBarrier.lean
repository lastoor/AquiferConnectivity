import RegularImprove.ScopeTieGrid

/-!
# Instantiating the one-step tie certificate

The barycenter of the three positive axial vertices costs exactly 2h.
The tied covectors are (4,1,1), (1,4,1). Their difference on a random
vertex is +3h, −3h, or 0, equiprobably. The mean cost drop is 2h and
the conditional second moment of the difference increment is 6h².
All of these identities are proved for the actual grid and local update.
-/

noncomputable section
namespace Finsler.Regular.OctantTie
open Finsler.Execute Finsler.Execute.Octants Finsler.Execute.Cube Finsler.RegularError
open Finsler.Geometry

variable {n : ℕ}

def weight : Axis → ℝ := fun _ => 1/3
def forward : Signs := fun _ => true
def move : Signs × (Axis → ℝ) := (forward,weight)

theorem split_simplex : Simplex weight := by
  constructor
  · intro j; norm_num [weight]
  · norm_num [weight,Fin.sum_univ_three]

theorem move_cost {i : Node n} (hi : i ∈ members n) :
    Q.F (loc i) ((layout n).grid.w i move) = 2 * (mesh n:ℝ) := by
  have he : (layout n).grid.w i move = (mesh n:ℝ) • signed forward weight := by
    change (∑ j, weight j • (loc (n := n) (Cube.neighbor i j (forward j)) - loc i)) = _
    simp only [displacement hi,bary_edge]
  rw [he]
  change fare ((mesh n:ℝ) • signed forward weight) = _
  rw [fare_hom _ (mesh_pos_real n).le, sum_diag (1/3) (by norm_num) _
    (fun j => by simp [signed,forward,weight,sign])]
  ring

/-- Values outside the forward one-cell halo never occur in the
certificate, and are set to harmless constants on the ambient box. -/
def s (i : Node n) : ℝ := if fare (loc i) ≤ 1 + 4*(mesh n:ℝ) then
    1 + 4*(mesh n:ℝ) - (axisForm (loc i) 0 + axisForm (loc i) 1)/2
  else 1

def d (i : Node n) : ℝ := if fare (loc i) ≤ 1 + 4*(mesh n:ℝ) then
    axisForm (loc i) 0 - axisForm (loc i) 1
  else 0

theorem lo (i : Node n) : |d i| ≤ 2 * s i := by
  unfold s d
  split
  next h =>
    have hx := (abs_le.mp (form_bound (loc i) 0)).2.trans h
    have hy := (abs_le.mp (form_bound (loc i) 1)).2.trans h
    rw [abs_le]
    constructor <;> linarith only [hx,hy]
  next => norm_num

theorem high (hn : 8 ≤ n) (i : Node n) : s i ≤ 3 := by
  unfold s
  split
  next h =>
    have hx := (abs_le.mp (form_bound (loc i) 0)).1
    have hy := (abs_le.mp (form_bound (loc i) 1)).1
    linarith only [hx,hy,h,mesh_small hn]
  next => norm_num

theorem inside_halo {i : Node n} (hi : i ∈ members n) :
    fare (loc i) ≤ 1 + 4 * (mesh n:ℝ) :=
  (show fare (loc i) < 1 from (members_iff _).mp hi).le.trans
    (le_add_of_nonneg_right (mul_nonneg (by norm_num) (mesh_pos_real n).le))

abbrev nxt (i : Node n) (j : Axis) : Node n := Cube.neighbor i j true

theorem step_eq {i : Node n} (hi : i ∈ members n) (j : Axis) :
    loc (nxt i j) = loc i + edge (mesh n) j true := by
  rw [add_comm]
  exact sub_eq_iff_eq_add.mp (displacement hi j true)

theorem axis_cost_positive (j : Axis) : fare (edge 1 j true) = 4 := by
  have h : height (edge 1 j true) = 1 := by
    apply le_antisymm
    · exact (height_upper _).trans_eq (edge_norm zero_lt_one _ _)
    · have he := Finset.le_sup' (fun k => |edge 1 j true k|) (Finset.mem_univ j)
      exact le_trans (by simp [edge,sign]) he
  rw [fare,h,Fin.sum_univ_three]
  fin_cases j <;> norm_num [show (⟨2, by decide⟩:Fin 3) = 2 from rfl,axisCost,edge,sign,
    show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide,
    show (0:Fin 3) ≠ 2 by decide,show (1:Fin 3) ≠ 2 by decide]

theorem forward_halo {i : Node n} (hi : i ∈ members n) (j : Axis) :
    fare (loc (nxt i j)) ≤ 1 + 4 * (mesh n:ℝ) := by
  rw [step_eq hi]
  apply (fare_subadd _ _).trans
  apply add_le_add (show fare (loc i) < 1 from (members_iff _).mp hi).le
  have e : edge (mesh n) j true = (mesh n:ℝ) • edge 1 j true := by
    ext k
    by_cases h : k = j <;> simp [edge,sign,h]
  rw [e,fare_hom _ (mesh_pos_real n).le,axis_cost_positive,mul_comm]

theorem form_step {i : Node n} (hi : i ∈ members n) (j k : Axis) :
    axisForm (loc (nxt i j)) k =
      axisForm (loc i) k + (if k = j then 4 else 1) * (mesh n:ℝ) := by
  rw [step_eq hi]
  simp only [axisForm,PiLp.add_apply,Finset.sum_add_distrib,edge,sign,if_true,
    mul_one,EuclideanSpace.single_apply,Finset.sum_ite_eq',Finset.mem_univ]
  split <;> ring

theorem s_step {i : Node n} (hi : i ∈ members n) (j : Axis) :
    s (nxt i j) = s i - (if j = 2 then 1 else 5/2) * (mesh n:ℝ) := by
  rw [s,if_pos (forward_halo hi j),s,if_pos (inside_halo hi),form_step hi,form_step hi]
  fin_cases j <;> norm_num [show (⟨2, by decide⟩:Fin 3) = 2 from rfl,show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide,
    show (0:Fin 3) ≠ 2 by decide,show (1:Fin 3) ≠ 2 by decide] <;> ring

theorem d_step {i : Node n} (hi : i ∈ members n) (j : Axis) :
    d (nxt i j) = d i + (if j = 0 then 3 else if j = 1 then -3 else 0) * (mesh n:ℝ) := by
  rw [d,if_pos (forward_halo hi j),d,if_pos (inside_halo hi),form_step hi,form_step hi]
  fin_cases j <;> norm_num [show (⟨2, by decide⟩:Fin 3) = 2 from rfl,show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide,
    show (0:Fin 3) ≠ 2 by decide,show (1:Fin 3) ≠ 2 by decide] <;> ring

theorem avg (i : Node n) (f : Node n → ℝ) :
    (layout n).grid.avg i move f = (f (nxt i 0) + f (nxt i 1) + f (nxt i 2))/3 := by
  change (∑ j, (1/3:ℝ) * f (nxt i j)) = _
  rw [Fin.sum_univ_three]
  ring

theorem increment (hn : 8 ≤ n) : 3 * (mesh n:ℝ) ≤ Real.sqrt (mesh n) := by
  apply Real.le_sqrt_of_sq_le
  have h := mesh_small hn
  linarith only [mul_le_mul_of_nonneg_right h (mesh_pos_real n).le]

/-- All fields of the lower-bound certificate are derived from the
input n and the single explicit equal-weight face. -/
def witness (hn : 8 ≤ n) : Tie (layout n).grid Q where
  s := s
  d := d
  T := Real.sqrt (mesh n)
  c := 3
  ht := Real.sqrt_pos.mpr (mesh_pos_real n)
  ht1 := Real.sqrt_le_one.mpr ((mesh_small hn).trans (by norm_num))
  hc := by norm_num
  lo := lo
  high := high hn
  move := by
    intro i hi
    change i ∈ members n at hi
    refine ⟨move,split_simplex,?_,?_,?_,?_⟩
    · change _ = _ - Q.F (loc i) _
      rw [move_cost hi,avg,s_step hi,s_step hi,s_step hi]
      norm_num [show (0:Fin 3) ≠ 2 by decide,show (1:Fin 3) ≠ 2 by decide]
      ring
    · rw [avg,d_step hi,d_step hi,d_step hi]
      norm_num [show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide]
      ring
    · change d i ^ 2 + _ * _ * Q.F (loc i) _ ≤ _
      rw [move_cost hi,avg,d_step hi,d_step hi,d_step hi,Real.sq_sqrt (mesh_pos_real n).le]
      norm_num [show (2:Fin 3) ≠ 0 by decide,show (2:Fin 3) ≠ 1 by decide]
      exact le_of_eq (by ring)
    · intro j
      change |d (nxt i j) - d i| ≤ _
      rw [d_step hi,add_sub_cancel_left,abs_mul,abs_of_pos (mesh_pos_real n)]
      apply le_trans _ (increment hn)
      apply mul_le_mul_of_nonneg_right _ (mesh_pos_real n).le
      split
      · norm_num
      · split <;> norm_num

end Finsler.Regular.OctantTie
end
