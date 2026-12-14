import RegularImprove.ExecuteBox

/-!
# Exact amortization by counting unsettled incidences

An interior edge is scanned as a live-neighbor batch exactly once, when
the first endpoint settles. No factor for the orientation of a tie or
choice of a minimizing support is necessary.
-/
namespace Finsler.Execute.Fast.Plan
open Finset
variable {I : Type*} {N : ℕ} {O : Octants I} [DecidableEq I] (P : Plan O N)

structure Simple : Prop where
  distinct : ∀ i ∈ O.interior, (P.back i).Nodup
  loopless : ∀ i ∈ O.interior, i ∉ P.back i
  undirected : ∀ i ∈ O.interior, ∀ k ∈ O.interior, k ∈ P.back i ↔ i ∈ P.back k

def degree (W : Finset I) (i : I) := ∑ k ∈ W, if k ∈ P.back i then 1 else 0
def incidences (W : Finset I) := ∑ i ∈ W, P.degree W i

theorem degree_swap (W : Finset I) (i : I) :
    P.degree W i = ∑ k ∈ (P.back i).toFinset, if k ∈ W then 1 else 0 := by
  rw [degree,← card_filter,← card_filter]
  congr 1
  ext k
  simp [and_comm]

variable {P}

theorem Simple.drop (S : P.Simple) {W : Finset I} (hw : W ⊆ O.table.problem.interior)
    {i : I} (hi : i ∈ W) :
    P.incidences W = P.incidences (W.erase i) + 2 * P.degree (W.erase i) i := by
  have h := List.mem_toFinset.mp (hw hi)
  have e (k : I) : P.degree W k =
      P.degree (W.erase i) k + (if i ∈ P.back k then 1 else 0) :=
    (sum_erase_add W (fun j => if j ∈ P.back k then 1 else 0) hi).symm
  have eq : ∑ k ∈ W.erase i, (if i ∈ P.back k then 1 else 0) = P.degree (W.erase i) i := by
    apply sum_congr rfl
    intro k hk
    simp only [S.undirected i h k (List.mem_toFinset.mp (hw (mem_of_mem_erase hk)))]
  rw [incidences,← sum_erase_add _ _ hi]
  have he : ∑ k ∈ W.erase i, P.degree W k = P.incidences (W.erase i) + P.degree (W.erase i) i := by
    simp only [e,sum_add_distrib,eq,incidences]
  rw [he,e i,if_neg (S.loopless i h)]
  omega

theorem Simple.batch_size (S : P.Simple) {g : I → ℚ} {v : Prices N} {q : Frontier P.addr}
    {W : Finset I} (h : P.Current g W v q) {i : I} (hi : i ∈ W) (t : ℚ) :
    ((P.dirty i).filter (P.live (P.addr.store v i (some t)))).length = P.degree (W.erase i) i := by
  let u := P.addr.store v i (some t)
  have he : P.live u i = false := by simp [live,u,Address.read_store]
  rw [dirty,List.filter_cons_of_neg (Bool.eq_false_iff.mp he)]
  have hl : ∀ k, P.live u k = true ↔ k ∈ W.erase i := (h.step hi t).live_ok
  have hd := S.distinct i (List.mem_toFinset.mp (h.inside hi))
  rw [← List.toFinset_card_of_nodup (hd.filter _),degree,← card_filter]
  congr 1
  ext k
  simp only [List.mem_toFinset,List.mem_filter,mem_filter,hl,and_comm]

theorem amortized (H : O.table.Proper) (S : P.Simple)
    (n : ℕ) (g : I → ℚ) {v : Prices N} {q : Frontier P.addr} {W : Finset I}
    (h : P.Current g W v q) (hn : W.card ≤ n) (acc : List I) (a b : ℕ) :
    2 * (P.go g n v q acc a b).batches = 2*b + P.incidences W := by
  induction n generalizing v q W acc a b with
  | zero =>
    have hw := card_eq_zero.mp (Nat.eq_zero_of_le_zero hn)
    subst W
    simp [go,incidences]
  | succ n ih =>
    rw [go]
    cases hp : q.tree.min? with
    | none =>
      have hw := h.empty H hp
      subst W
      simp [incidences]
    | some p =>
      obtain ⟨t,i⟩ := p
      have hi := (h.pick hp).1
      have dec := card_erase_add_one hi
      rw [ih (h.step hi t) (by omega), S.drop h.inside hi, S.batch_size h hi t]
      ring

theorem batch_identity (H : O.table.Proper) (S : P.Simple) (g : I → ℚ) :
    2 * (P.solve g).batches = 2*P.seed.length + P.incidences O.table.problem.interior := by
  have hl : O.table.problem.interior.card ≤ P.seed.length := by
    rw [← P.seed_set]
    exact List.toFinset_card_le _
  exact amortized H S _ g (P.load_ok g) hl [] _ _

end Finsler.Execute.Fast.Plan
