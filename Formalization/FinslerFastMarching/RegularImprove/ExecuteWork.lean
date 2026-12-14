import RegularImprove.ExecuteCube

/-!
# Instrumented execution and exact candidate-test accounting

The runner below enumerates all triples (site, signed face, support),
filters them for readiness, and evaluates one offer per surviving triple.
Its projection to labels and acceptance order equals the original program.
A probe counts one readiness test, *not* an elementary instruction.
Neither list membership, closure lookup, rational bit complexity, nor
initial grid generation is assigned constant-time cost by these results.
-/
namespace Finsler.Execute
open Finset
variable {I : Type*}

/-- The complete batch before readiness filtering. -/
def tests (w : List I) : List (I × Signs × Mask) :=
  w.flatMap fun i => signs.flatMap fun f => masks.map (fun s => (i,f,s))

private theorem count_flat {α β : Type*} {n : ℕ} (l : List α) (g : α → List β)
    (h : ∀ a, (g a).length = n) : (l.flatMap g).length = n * l.length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.flatMap_cons,List.length_append,h,ih,List.length_cons,Nat.mul_succ,add_comm]

theorem tests_size (w : List I) : (tests w).length = 56 * w.length := by
  apply count_flat
  intro i
  rw [count_flat (n := 7) _ _ (by intro; rw [List.length_map,mask_count]),signs_size]

structure Measured (I : Type*) where
  result : List I × (I → ℚ)
  probes : ℕ
  amounts : ℕ

namespace Octants
variable [DecidableEq I] (O : Octants I)

def batch (w : List I) (g : I → ℚ) : List (I × ℚ) :=
  ((tests w).filter fun z => O.table.ready w z.1 z.2.1 z.2.2).map
    (fun z => (z.1,O.table.amount g z.1 z.2.1 z.2.2))

theorem batch_eq (w : List I) (g : I → ℚ) :
    O.batch w g = O.table.offers w g := by
  simp only [batch,tests,List.filter_flatMap,List.filter_map,List.map_flatMap,
    List.map_map,Table.offers,table,Function.comp_def]

theorem batch_le (w : List I) (g : I → ℚ) :
    (O.batch w g).length ≤ (tests w).length := by
  rw [batch,List.length_map]
  exact List.length_filter_le _ _

def measured : ℕ → List I → (I → ℚ) → Measured I
  | 0, _, g => ⟨([],g),0,0⟩
  | n+1, w, g =>
    let l := O.batch w g
    match l.argmin Prod.snd with
    | none => ⟨([],g),(tests w).length,l.length⟩
    | some (i,t) =>
      let r := measured n (Table.tail w i) (Function.update g i t)
      ⟨(i :: r.result.1,r.result.2),(tests w).length + r.probes,l.length + r.amounts⟩

theorem measured_eq (n : ℕ) (w : List I) (g : I → ℚ) :
    (O.measured n w g).result = O.table.run n w g := by
  induction n generalizing w g with
  | zero => rfl
  | succ n ih =>
    rw [measured,Table.run, O.batch_eq]
    change (match O.table.pick w g with
      | none => (⟨([],g), _, _⟩ : Measured I)
      | some (i,t) => (⟨_, _, _⟩ : Measured I)).result = _
    cases hp : O.table.pick w g with
    | none => rfl
    | some p =>
      obtain ⟨i,t⟩ := p
      simp only [ih]

theorem counted (H : O.table.Proper) (n : ℕ) (w : List I) (g : I → ℚ)
    (hw : w.toFinset ⊆ O.table.problem.interior) (hd : w.Nodup)
    (hn : w.length ≤ n) :
    (O.measured n w g).probes = 28 * w.length * (w.length+1) ∧
    (O.measured n w g).amounts ≤ (O.measured n w g).probes := by
  induction n generalizing w g with
  | zero =>
    have e : w.length = 0 := by omega
    simp [measured,e]
  | succ n ih =>
    have hle := O.batch_le w g
    have hlen := List.toFinset_card_of_nodup hd
    rw [measured]
    cases hp : O.table.pick w g with
    | none =>
      have hw0 := O.table.pick_none H hw hp
      rw [hw0,card_empty] at hlen
      unfold Table.pick at hp
      rw [← O.batch_eq] at hp
      simp only [hp]
      refine ⟨?_,hle⟩
      rw [tests_size,← hlen]
    | some p =>
      obtain ⟨i,t⟩ := p
      have hi := (O.table.pick_real hp).1
      have hd' : (Table.tail w i).Nodup := hd.filter _
      have hw' : (Table.tail w i).toFinset ⊆ O.table.problem.interior := by
        rw [Table.tail_eq]
        exact Subset.trans (erase_subset _ _) hw
      have dec : (Table.tail w i).length + 1 = w.length := by
        rw [← List.toFinset_card_of_nodup hd',Table.tail_eq,card_erase_add_one hi,hlen]
      obtain ⟨h₁,h₂⟩ := ih _ (Function.update g i t) hw' hd' (by omega)
      unfold Table.pick at hp
      rw [← O.batch_eq] at hp
      simp only [hp]
      refine ⟨?_,Nat.add_le_add hle h₂⟩
      rw [tests_size,h₁,← dec]
      ring

def report (g : I → ℚ) := O.measured O.interior.length O.interior g

theorem report_spec (H : O.table.Proper) (hd : O.interior.Nodup) (g : I → ℚ) :
    (O.report g).result = O.solve g ∧
    (O.report g).probes = 28 * O.interior.length * (O.interior.length+1) ∧
    (O.report g).amounts ≤ (O.report g).probes :=
  ⟨O.measured_eq _ _ _, O.counted H _ _ _ (Subset.refl _) hd le_rfl⟩
end Octants

namespace Cube

def indexEquiv (n : ℕ) : ↥(active n).toFinset ≃ (Axis → Fin n) where
  toFun i j := ⟨(i.val j).val-1, by
    have h := (active_iff i.val).mp (List.mem_toFinset.mp i.property) j
    omega⟩
  invFun k := ⟨fun j => ⟨(k j).val+1, by omega⟩, by
    apply List.mem_toFinset.mpr
    apply (active_iff _).mpr
    intro j
    simp only
    omega⟩
  left_inv i := by
    apply Subtype.ext
    funext j
    apply Fin.ext
    have h := (active_iff i.val).mp (List.mem_toFinset.mp i.property) j
    simp only
    omega
  right_inv k := by
    funext j
    apply Fin.ext
    simp

theorem node_count (n : ℕ) : (active n).toFinset.card = n^3 := by
  rw [← Fintype.card_coe, Fintype.card_congr (indexEquiv n),Fintype.card_fun]
  simp [Axis]

theorem cube_work (n : ℕ) :
    ((input n).report 0).result = run n ∧ (run n).1.length = n^3 ∧
    ((input n).report 0).probes = 28 * n^3 * (n^3 + 1) ∧
    ((input n).report 0).amounts ≤ ((input n).report 0).probes := by
  have hd : (active n).Nodup := List.nodup_dedup _
  have hl : (input n).interior.length = n^3 :=
    (List.toFinset_card_of_nodup hd).symm.trans (node_count n)
  obtain ⟨he,hp,ha⟩ := (input n).report_spec (layout n).proper hd 0
  rw [hl] at hp
  exact ⟨he,(cube_3d n).2.2.1.trans (node_count n),hp,ha⟩

end Cube
end Finsler.Execute
