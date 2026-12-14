import RegularImprove.ExecuteWork
import Std.Data.TreeSet

/-!
# Executable indexed frontier, with a proof of its priority semantics

A dense vector stores the current tentative key of each site (if present).
The ordered tree contains exactly these keys, without stale entries; equal
costs are broken by address. Both operations are executable Lean functions.
-/
namespace Finsler.Execute.Fast

structure Address (I : Type*) (N : ℕ) where
  key : I → Fin N
  injective : Function.Injective key

abbrev Prices (N : ℕ) := Vector (Option ℚ) N
variable {I : Type*} {N : ℕ}

namespace Address
variable (A : Address I N)

def read (v : Prices N) (i : I) : Option ℚ := v[(A.key i).val]
def store (v : Prices N) (i : I) (a : Option ℚ) : Prices N := v.set (A.key i).val a

theorem read_store (v : Prices N) (i k : I) (a : Option ℚ) [DecidableEq I] :
    A.read (A.store v i a) k = if i = k then a else A.read v k := by
  rw [read,store,Vector.getElem_set,read]
  simp only [Fin.val_inj,A.injective.eq_iff]

theorem read_nil (i : I) : A.read (Vector.replicate N none) i = none := by
  simp [read]

def prio (e : ℚ × I) : ℚ ×ₗ ℕ := toLex (e.1,(A.key e.2).val)

def cmp (e d : ℚ × I) : Ordering :=
  @compare _ (@LinearOrder.toOrd _ inferInstance) (A.prio e) (A.prio d)

theorem cmp_le (e d : ℚ × I) : (A.cmp e d).isLE ↔ A.prio e ≤ A.prio d := by
  rw [cmp,Ordering.isLE_iff_eq_lt_or_eq_eq,compare_lt_iff_lt,compare_eq_iff_eq,le_iff_lt_or_eq]

theorem cmp_eq (e d : ℚ × I) : A.cmp e d = .eq ↔ e = d := by
  rw [cmp,compare_eq_iff_eq]
  obtain ⟨t,i⟩ := e
  obtain ⟨u,j⟩ := d
  simp [prio]
  exact fun _ => Fin.val_injective.eq_iff.trans A.injective.eq_iff

instance : Std.TransCmp A.cmp where
  eq_swap := by
    intro a b
    unfold cmp
    rcases lt_trichotomy (A.prio a) (A.prio b) with h|h|h
    · rw [compare_lt_iff_lt.mpr h, compare_gt_iff_gt.mpr h]; rfl
    · rw [h,compare_eq_iff_eq.mpr rfl]; rfl
    · rw [compare_lt_iff_lt.mpr h, compare_gt_iff_gt.mpr h]; rfl
  isLE_trans := by
    intro a b c ha hb
    exact (A.cmp_le a c).mpr (le_trans ((A.cmp_le a b).mp ha) ((A.cmp_le b c).mp hb))

instance : Std.LawfulEqCmp A.cmp where
  compare_self := (A.cmp_eq _ _).mpr rfl
  eq_of_compare := (A.cmp_eq _ _).mp

theorem price_le {x y : ℚ × I} (h : (A.cmp x y).isLE) : x.1 ≤ y.1 := by
  rcases Prod.Lex.le_iff.mp ((A.cmp_le x y).mp h) with h|h
  · exact le_of_lt h
  · exact le_of_eq h.1
end Address

structure Frontier (A : Address I N) where
  tree : Std.TreeSet (ℚ × I) A.cmp
  keys : Prices N

namespace Frontier
variable {A : Address I N}

def init (A : Address I N) : Frontier A := ⟨∅, Vector.replicate N none⟩

def put (q : Frontier A) (i : I) (a : Option ℚ) : Frontier A :=
  let old := A.read q.keys i
  let tree := match old with
    | none => q.tree
    | some t => q.tree.erase (t,i)
  let fresh := match a with
    | none => tree
    | some t => tree.insert (t,i)
  ⟨fresh,A.store q.keys i a⟩

def Valid (q : Frontier A) : Prop := ∀ i t, (t,i) ∈ q.tree ↔ A.read q.keys i = some t

theorem init_valid : (init A).Valid := by
  intro i t
  simp [init,Address.read_nil,Std.TreeSet.not_mem_emptyc]

theorem put_valid {q : Frontier A} (h : q.Valid) (i : I) (a : Option ℚ) :
    (q.put i a).Valid := by
  classical
  intro k t
  by_cases e : i = k
  · subst k
    cases ho : A.read q.keys i <;> cases a <;>
      simp [put,ho,Address.read_store,Std.TreeSet.mem_insert,Std.TreeSet.mem_erase,
        Address.cmp_eq, h i t]
  · cases ho : A.read q.keys i <;> cases a <;>
      simp [put,ho,Address.read_store,Std.TreeSet.mem_insert,Std.TreeSet.mem_erase,
        Address.cmp_eq,h k t,e]

def refresh (q : Frontier A) (f : I → Option ℚ) (l : List I) : Frontier A :=
  l.foldl (fun q i => q.put i (f i)) q

theorem refresh_valid {q : Frontier A} (h : q.Valid) (f : I → Option ℚ) (l : List I) :
    (q.refresh f l).Valid := by
  induction l generalizing q with
  | nil => exact h
  | cons i l ih => exact ih (put_valid h i (f i))

theorem refresh_read [DecidableEq I] (q : Frontier A) (f : I → Option ℚ) (l : List I) (k : I) :
    A.read (q.refresh f l).keys k = if k ∈ l then f k else A.read q.keys k := by
  induction l generalizing q with
  | nil => simp [refresh]
  | cons i l ih =>
    change A.read ((q.put i (f i)).refresh f l).keys k = _
    rw [ih]
    change (if k ∈ l then f k else A.read (A.store q.keys i (f i)) k) = _
    rw [Address.read_store]
    by_cases e : i = k
    · subst i; simp
    · simp [Ne.symm e,e]

theorem min_bound {q : Frontier A} (hv : q.Valid) {i : I} {t : ℚ}
    (hm : q.tree.min? = some (t,i)) :
    A.read q.keys i = some t ∧ ∀ j s, A.read q.keys j = some s → t ≤ s := by
  obtain ⟨h,h'⟩ := Std.TreeSet.min?_eq_some_iff_mem_and_forall.mp hm
  exact ⟨(hv _ _).mp h,fun j s hs => A.price_le (h' (s,j) ((hv _ _).mpr hs))⟩

end Frontier
end Finsler.Execute.Fast
