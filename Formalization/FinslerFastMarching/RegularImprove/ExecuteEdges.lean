import RegularImprove.ExecuteIncidence
import RegularImprove.ExecutePriority

/-!
# Exact readiness-test count for any admissible signed-axis field on the cube

These counts concern the **polyhedral signed-axis program**, not a
continuous Randers minimizer or a benchmark of heterogeneous Randers media.
The input coefficients may vary at every lattice site. Each of the
3 n² (n−1) undirected interior edges causes one additional active refresh.
Together with the n³ initial batches there are 7[n³ + 3 n²(n−1)] mask
predicates. Index packing, tree comparisons, vector ownership/copies and
bit lengths of exact rational arithmetic are not elementary cost units here.
-/

namespace Finsler.Execute.Fast.Box
open Finsler.Execute.Cube Finset
variable {n : ℕ}

abbrev Side := Axis × Bool

def allSides : List Side :=
  [(0,false),(0,true),(1,false),(1,true),(2,false),(2,true)]

def adjacent (i : Site n) (e : Side) := neighbor i e.1 e.2

theorem back_list (i : Site n) : back i = allSides.map (adjacent i) := by
  simp only [back,snap_eq]
  rfl

theorem back_set (i : Site n) : (back i).toFinset = univ.image (adjacent i) := by
  have hall : ∀ e : Side, e ∈ allSides := by decide
  ext k
  simp only [back_list,List.mem_toFinset,List.mem_map,mem_image,mem_univ,hall,true_and]

theorem moved {i : Site n} (hi : i ∈ active n) (j : Axis) (b : Bool) :
    (neighbor i j b) j ≠ i j := by
  obtain ⟨hl,hu⟩ := (active_iff _).mp hi j
  intro h
  have e := congrArg Fin.val h
  cases b <;> simp [neighbor,bump] at e <;> omega

theorem step_inj {i : Site n} (hi : i ∈ active n) : Function.Injective (adjacent i) := by
  rintro ⟨j,b⟩ ⟨k,d⟩ e
  change neighbor i j b = neighbor i k d at e
  have same : j = k := by
    by_contra ne
    apply moved hi j b
    rw [e,neighbor,Function.update_of_ne ne]
  subst k
  obtain ⟨hl,hu⟩ := (active_iff _).mp hi j
  have f := congrArg (fun m : Site n => (m j).val) e
  cases b <;> cases d <;> first | rfl | simp [neighbor,bump] at f; omega

theorem simple (F : Field n) : F.plan.Simple := by
  constructor
  · intro i hi
    change (back i).Nodup
    rw [back_list]
    exact List.Nodup.map (step_inj ((interior_iff _).mp hi)) (by decide : allSides.Nodup)
  · intro i hi hn
    have hm : i ∈ (back i).toFinset := List.mem_toFinset.mpr hn
    rw [back_set] at hm
    obtain ⟨⟨j,b⟩,_,h⟩ := mem_image.mp hm
    exact moved ((interior_iff _).mp hi) j b (congrFun h j)
  · intro i hi k hk
    have inv (a b : Site n) (ha : a ∈ interior n) (he : b ∈ back a) : a ∈ back b := by
      have hm : b ∈ (back a).toFinset := List.mem_toFinset.mpr he
      rw [back_set] at hm
      obtain ⟨⟨j,d⟩,_,e⟩ := mem_image.mp hm
      exact touches ((interior_iff _).mp ha) j d e
    exact ⟨inv _ _ hi,inv _ _ hk⟩

def interval (n : ℕ) : Finset (Fin (n+2)) := Ioo 0 ⟨n+1,by omega⟩

def trimmed (n : ℕ) (b : Bool) : Finset (Fin (n+2)) :=
  if b then Ioo 0 ⟨n,by omega⟩ else Ioo 1 ⟨n+1,by omega⟩

theorem interval_size (n : ℕ) : (interval n).card = n := by
  rw [interval,Fin.card_Ioo]
  simp

theorem trimmed_size (n : ℕ) (b : Bool) : (trimmed n b).card = n-1 := by
  cases b <;> simp [trimmed,Fin.card_Ioo]

theorem valid_pair (e : Side) :
    ((active n).toFinset.filter (fun i => adjacent i e ∈ (active n).toFinset)) =
      Fintype.piFinset (δ := fun _ : Axis => Fin (n+2))
        (fun k => if k = e.1 then trimmed n e.2 else interval n) := by
  obtain ⟨j,b⟩ := e
  ext i
  simp only [mem_filter,List.mem_toFinset,active_iff,Fintype.mem_piFinset,adjacent]
  rw [← forall_and]
  apply forall_congr'
  intro k
  have z0 : (0 : Fin (n+2)).val = 0 := by simp
  have z1 : (1 : Fin (n+2)).val = 1 := by simp
  by_cases e : k = j
  · subst k
    cases b <;> simp only [if_pos rfl,trimmed,mem_Ioo,neighbor,Function.update_self,bump,
      Bool.false_eq_true,if_false,if_true,Fin.lt_def,z0,z1] <;> omega
  · simp only [if_neg e,interval,mem_Ioo,neighbor,Function.update_of_ne e,Fin.lt_def,z0]
    omega

theorem pair_count (e : Side) :
    ((active n).toFinset.filter (fun i => adjacent i e ∈ (active n).toFinset)).card =
      n^2*(n-1) := by
  rw [valid_pair,Fintype.card_piFinset,Fin.prod_univ_three]
  obtain ⟨j,b⟩ := e
  fin_cases j <;> simp [interval_size,trimmed_size,show (2:Axis) ≠ 0 by decide,
    show (2:Axis) ≠ 1 by decide,show (0:Axis) ≠ 2 by decide,show (1:Axis) ≠ 2 by decide] <;> ring_nf
  all_goals simp

theorem box_incidences (F : Field n) :
    F.plan.incidences (active n).toFinset = 6*(n^2*(n-1)) := by
  let W := (active n).toFinset
  have eq (i : Site n) (hi : i ∈ W) :
      F.plan.degree W i = ∑ e : Side, if adjacent i e ∈ W then 1 else 0 := by
    rw [F.plan.degree_swap]
    change (∑ k ∈ (back i).toFinset, if k ∈ W then 1 else 0) = _
    rw [back_set,Finset.sum_image (step_inj (List.mem_toFinset.mp hi)).injOn]
  change (∑ i ∈ W, F.plan.degree W i) = _
  rw [sum_congr rfl eq,sum_comm]
  simp only [← card_filter,W,pair_count,sum_const,card_univ,Fintype.card_prod,
    Fintype.card_fin,Fintype.card_bool,smul_eq_mul,Side,Axis]

theorem exact_count (F : Field n) (H : F.slow.table.Proper) (g : Site n → ℚ) :
    (F.plan.solve g).batches = n^3 + 3*n^2*(n-1) ∧
    masks.length * (F.plan.solve g).batches = 7 * (n^3 + 3*n^2*(n-1)) := by
  have e := Plan.batch_identity (F.proper H) (simple F) g
  have he : F.fast.table.problem.interior = (active n).toFinset := interior_set n
  have hl : F.plan.seed.length = n^3 := interior_size n
  rw [hl,he,box_incidences] at e
  have h : (F.plan.solve g).batches = n^3 + 3*n^2*(n-1) := by
    apply Nat.mul_left_cancel (show 0 < 2 by decide)
    rw [e]
    ring
  exact ⟨h, by rw [mask_count,h]⟩

theorem cube_checks (n : ℕ) :
    masks.length * (march n).batches = 7 * (n^3 + 3*n^2*(n-1)) :=
  (exact_count (uniform n) (layout n).proper 0).2

theorem layer_checks (S : Finsler.Regular.Layer.Medium) (n : ℕ) :
    masks.length * (S.priority n).batches = 7 * (n^3 + 3*n^2*(n-1)) :=
  (exact_count (S.field n) (S.layout n).proper (S.boundary n)).2

end Finsler.Execute.Fast.Box
