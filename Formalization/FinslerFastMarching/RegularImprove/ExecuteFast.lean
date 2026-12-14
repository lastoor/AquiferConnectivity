import RegularImprove.ExecuteFront

/-!
# Tail-recursive priority marcher and counted execution

A visit is a call to refresh one cache entry (at most one tree erase and
one insert). A batch is a refresh of an unsettled interior site; only such
visits invoke the three sign choices and seven mask predicates. The extra
counting pass over the reverse list performs no priority operations.
-/
namespace Finsler.Execute.Fast
open Finset Finsler.Regular
variable {I : Type*} {N : ℕ} {O : Octants I}

structure Output (I : Type*) (N : ℕ) where
  order : List I
  values : Prices N
  visits : ℕ
  batches : ℕ

namespace Plan
variable (P : Plan O N)

def go (g : I → ℚ) : ℕ → Prices N → Frontier P.addr → List I → ℕ → ℕ → Output I N
  | 0, v, _, acc, a, b => ⟨acc.reverse,v,a,b⟩
  | n+1, v, q, acc, a, b =>
    match q.tree.min? with
    | none => ⟨acc.reverse,v,a,b⟩
    | some (t,i) =>
      let u := P.addr.store v i (some t)
      let count := ((P.dirty i).filter (P.live u)).length
      go g n u (P.update g u q i) (i::acc) (a+(P.dirty i).length) (b+count)

/-- With the complete list of distinct interior sites, the fuel is tight. -/
def solve (g : I → ℚ) : Output I N :=
  let n := P.seed.length
  P.go g n (Vector.replicate N none) (P.load g) [] n n

def result (g : I → ℚ) := P.label g (P.solve g).values

variable [DecidableEq I]

theorem trace (H : O.table.Proper) {B : ℕ} (hB : ∀ i, (P.back i).length = B)
    (n : ℕ) (g : I → ℚ) {v : Prices N} {q : Frontier P.addr} {W : Finset I}
    (h : P.Current g W v q) (hn : W.card ≤ n) (acc : List I) (a b : ℕ) :
    let r := P.go g n v q acc a b
    ∃ L, r.order = acc.reverse ++ L ∧
      O.table.problem.Run W (Table.lift (P.label g v)) L (Table.lift (P.label g r.values)) ∧
      r.visits = a + (B+1)*W.card ∧ r.batches ≤ b + B*W.card := by
  induction n generalizing v q W acc a b with
  | zero =>
    have hw := card_eq_zero.mp (Nat.eq_zero_of_le_zero hn)
    subst W
    exact ⟨[],(List.append_nil _).symm,.done _,by simp [go],by simp [go]⟩
  | succ n ih =>
    rw [go]
    cases hp : q.tree.min? with
    | none =>
      have hw := h.empty H hp
      subst W
      exact ⟨[],(List.append_nil _).symm,.done _,by simp,by simp⟩
    | some p =>
      obtain ⟨t,i⟩ := p
      have pick := h.pick hp
      have dec := card_erase_add_one pick.1
      let u := P.addr.store v i (some t)
      have cnt : ((P.dirty i).filter (P.live u)).length ≤ B := by
        have he : P.live u i = false := by simp [live,u,Address.read_store]
        rw [dirty,List.filter_cons_of_neg (by simp [he])]
        exact (List.length_filter_le _ _).trans_eq (hB i)
      obtain ⟨L,hl,hr,ha,hb⟩ := ih (h.step pick.1 t) (by omega) (i::acc)
        (a+(P.dirty i).length) (b+((P.dirty i).filter (P.live u)).length)
      rw [P.label_step, Table.lift_set] at hr
      refine ⟨i::L,?_,.step pick hr,?_,?_⟩
      · simpa only [List.reverse_cons,List.append_assoc,List.singleton_append] using hl
      · rw [ha,dirty,List.length_cons,hB,← dec,Nat.mul_succ]
        omega
      · apply hb.trans
        rw [← dec,Nat.mul_succ]
        omega

theorem seed_set : P.seed.toFinset = O.table.problem.interior := by
  ext i
  exact List.mem_toFinset.trans ((P.complete i).trans List.mem_toFinset.symm)

theorem run_count (H : O.table.Proper) {B : ℕ} (hB : ∀ i, (P.back i).length = B)
    (hd : P.seed.Nodup) (g : I → ℚ) :
    let r := P.solve g
    O.table.problem.Run O.table.problem.interior (Table.lift g) r.order (Table.lift (P.result g)) ∧
    r.visits = (B+2)*P.seed.length ∧ r.batches ≤ (B+1)*P.seed.length := by
  have card : O.table.problem.interior.card = P.seed.length := by
    rw [← P.seed_set,List.toFinset_card_of_nodup hd]
  obtain ⟨L,hl,hr,ha,hb⟩ := P.trace H hB _ g (P.load_ok g) card.le []
    P.seed.length P.seed.length
  rw [P.label_nil] at hr
  change (P.solve g).order = L at hl
  rw [← hl] at hr
  rw [card] at ha hb
  refine ⟨hr,ha.trans ?_, hb.trans_eq ?_⟩ <;> ring

/-- The tree tie-breaker need not return the same order as the all-site scan.
Nonetheless every label, including all terminal data, agrees *exactly*. -/
theorem equivalent (H : O.table.Proper) {B : ℕ} (hB : ∀ i, (P.back i).length = B)
    (hd : P.seed.Nodup) (g : I → ℚ) : P.result g = (O.solve g).2 := by
  have hr := (P.run_count H hB hd g).1
  have hs := (hr.solution_iff (O.table.valid H) (Subset.refl _) _).mpr rfl
  have he := (O.table.solution H g _).mp hs
  funext i
  exact Rat.cast_injective (α := ℝ) (congrFun he i)

theorem exact_real (H : O.table.Proper) {B : ℕ} (hB : ∀ i, (P.back i).length = B)
    (hd : P.seed.Nodup) (g : I → ℚ) (u : I → ℝ) :
    O.table.SolvesReal (Table.lift g) u ↔ u = Table.lift (P.result g) := by
  rw [P.equivalent H hB hd g]
  exact O.table.solve_real H g u

end Plan
end Finsler.Execute.Fast
