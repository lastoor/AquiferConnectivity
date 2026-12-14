import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Finset.Sort
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-!
# One-dimensional quadratic min-transform: an exact-real stack

Given `f : ℤ → ℝ` and `c > 0`, compute the minimum of
`f j + c*(x-j)^2` over a finite list of columns, simultaneously at
sorted queries. The stack head is the rightmost surviving parabola.
Building consumes columns left-to-right; querying consumes coordinates
right-to-left. Co-optimal witnesses may differ from a left-to-right scan.

The second component is an instrumented count of stack inspections in
the recursively defined algorithm. It is **not** a claim that reducing
Lean expressions on noncomputable reals has this wall-clock complexity.
-/

noncomputable section
namespace Conic.Envelope

abbrev Weights := ℤ → ℝ

def atX (c : ℝ) (f : Weights) (x : ℝ) (i : ℤ) := f i + c*(x-i)^2

def cross (c : ℝ) (f : Weights) (i j : ℤ) :=
  ((i:ℝ)+j)/2 + (f j - f i)/(2*c*((j:ℝ)-i))

variable {c : ℝ} {f : Weights} {x : ℝ} {i j q : ℤ} {L M N : List ℤ}

theorem switch (hc : 0 < c) (h : i < j) (f : Weights) (x : ℝ) :
    (atX c f x j ≤ atX c f x i ↔ cross c f i j ≤ x) ∧
    (atX c f x i ≤ atX c f x j ↔ x ≤ cross c f i j) := by
  have ht : 0 < (j:ℝ)-i := sub_pos.mpr (Int.cast_lt.mpr h)
  have hd : 0 < 2*c*((j:ℝ)-i) := by positivity
  unfold atX cross
  constructor
  · conv_rhs => rw [← le_sub_iff_add_le',div_le_iff₀ hd]
    constructor <;> intro he <;> linarith only [he]
  · conv_rhs => rw [← sub_le_iff_le_add',le_div_iff₀ hd]
    constructor <;> intro he <;> linarith only [he]

/-- Discard the middle parabola if its useful interval has vanished. -/
theorem obsolete (hc : 0 < c) (hji : j < i) (hiq : i < q)
    (h : cross c f i q ≤ cross c f j i) (x : ℝ) :
    atX c f x q ≤ atX c f x i ∨ atX c f x j ≤ atX c f x i := by
  rcases le_total (cross c f i q) x with h'|h'
  · exact Or.inl ((switch hc hiq f x).1.mpr h')
  · exact Or.inr ((switch hc hji f x).2.mpr (h'.trans h))

/-- Crossing coordinates decrease from the stack head down. -/
def Valid (c : ℝ) (f : Weights) : List ℤ → Prop
  | [] => True
  | [_] => True
  | i::j::tail => j < i ∧ Valid c f (j::tail) ∧
      ∀ k rest, tail = k::rest → cross c f k j < cross c f j i

def Covers (c : ℝ) (f : Weights) (x : ℝ) (M L : List ℤ) : Prop :=
  ∀ j ∈ L, ∃ i ∈ M, atX c f x i ≤ atX c f x j

theorem Covers.refl (c : ℝ) (f : Weights) (x : ℝ) (L : List ℤ) : Covers c f x L L :=
  fun j hj => ⟨j,hj,le_rfl⟩

theorem Covers.trans (h₁ : Covers c f x N M) (h₂ : Covers c f x M L) :
    Covers c f x N L := by
  intro j hj
  obtain ⟨i,hi,hij⟩ := h₂ j hj
  obtain ⟨k,hk,hki⟩ := h₁ i hi
  exact ⟨k,hk,hki.trans hij⟩

theorem Covers.cons (h : Covers c f x M L) (q : ℤ) :
    Covers c f x (q::M) (q::L) := by
  intro j hj
  rcases List.mem_cons.mp hj with rfl|h'
  · exact ⟨j,List.mem_cons_self,le_rfl⟩
  · obtain ⟨i,hi,hij⟩ := h j h'
    exact ⟨i,List.mem_cons_of_mem _ hi,hij⟩

def push (c : ℝ) (f : Weights) (q : ℤ) : List ℤ → List ℤ × ℕ
  | [] => ([q],1)
  | [i] => ([q,i],1)
  | i::j::tail =>
    if cross c f i q ≤ cross c f j i then
      let r := push c f q (j::tail)
      (r.1,r.2+1)
    else (q::i::j::tail,1)

theorem push_work (c : ℝ) (f : Weights) (q : ℤ) (L : List ℤ) :
    (push c f q L).2 + (push c f q L).1.length = L.length + 2 := by
  induction L with
  | nil => simp [push]
  | cons i t ih =>
    cases t with
    | nil => simp [push]
    | cons j u =>
      rw [push]
      split <;> simp only [List.length_cons] at * <;> omega

theorem push_ok (hc : 0 < c) (hv : Valid c f L) (hq : ∀ i ∈ L, i < q) :
    Valid c f (push c f q L).1 ∧ (push c f q L).1 ⊆ q::L ∧
      ∀ x, Covers c f x (push c f q L).1 (q::L) := by
  induction L with
  | nil => exact ⟨by simp [push, Valid], by simp [push], fun x => by rw [push]; exact Covers.refl _ _ _ _⟩
  | cons i t ih =>
    have hi : i < q := hq _ List.mem_cons_self
    cases t with
    | nil =>
      rw [push]
      exact ⟨by simp [Valid,hi],List.Subset.refl _,fun x => Covers.refl _ _ _ _⟩
    | cons j u =>
      rw [Valid] at hv
      obtain ⟨hji,hvt,ht⟩ := hv
      rw [push]
      split
      next h =>
        obtain ⟨hv',hs,hc'⟩ := ih hvt (fun r hr => hq r (List.mem_cons_of_mem _ hr))
        refine ⟨hv',?_,?_⟩
        · intro z hz
          rcases List.mem_cons.mp (hs hz) with rfl|hz'
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hz')
        · intro x
          apply (hc' x).trans
          intro z hz
          rcases List.mem_cons.mp hz with rfl|hz'
          · exact ⟨_,List.mem_cons_self,le_rfl⟩
          rcases List.mem_cons.mp hz' with rfl|hz''
          · rcases obsolete hc hji hi h x with hh|hh
            · exact ⟨_,List.mem_cons_self,hh⟩
            · exact ⟨_,List.mem_cons_of_mem _ List.mem_cons_self,hh⟩
          · exact ⟨z,List.mem_cons_of_mem _ hz'',le_rfl⟩
      next h =>
        refine ⟨?_,List.Subset.refl _,fun x => Covers.refl _ _ _ _⟩
        change Valid c f (q::i::j::u)
        rw [Valid]
        exact ⟨hi,by rw [Valid]; exact ⟨hji,hvt,ht⟩,by
          intro k l e
          cases e
          exact lt_of_not_ge h⟩

/-- Process a descending list by recursion from its smallest member.
The order of the resulting stack is again descending. -/
def build (c : ℝ) (f : Weights) : List ℤ → List ℤ × ℕ
  | [] => ([],0)
  | q::tail =>
    let h := build c f tail
    let r := push c f q h.1
    (r.1,h.2+r.2)

theorem build_work (c : ℝ) (f : Weights) (L : List ℤ) :
    (build c f L).2 + (build c f L).1.length = 2*L.length := by
  induction L with
  | nil => rfl
  | cons q L ih =>
    have h := push_work c f q (build c f L).1
    simp only [build,List.length_cons]
    omega

theorem build_ok (hc : 0 < c) (f : Weights) (hs : L.Pairwise (· > ·)) :
    Valid c f (build c f L).1 ∧ (build c f L).1 ⊆ L ∧
      ∀ x, Covers c f x (build c f L).1 L := by
  induction L with
  | nil => exact ⟨by simp [build,Valid],List.Subset.refl _,fun x => Covers.refl _ _ _ _⟩
  | cons q L ih =>
    obtain ⟨hq,ht⟩ := List.pairwise_cons.mp hs
    obtain ⟨hv,hsub,hc'⟩ := ih ht
    obtain ⟨hv',hsub',hc''⟩ := push_ok hc hv (q := q) (fun i hi => hq i (hsub hi))
    refine ⟨hv',?_,fun x => (hc'' x).trans ((hc' x).cons q)⟩
    intro i hi
    rcases List.mem_cons.mp (hsub' hi) with rfl|hi'
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (hsub hi')

end Conic.Envelope
