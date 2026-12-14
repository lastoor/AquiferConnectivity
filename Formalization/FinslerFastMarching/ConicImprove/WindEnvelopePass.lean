import ConicImprove.WindEnvelopeScan
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Int.Interval

/-!
# Two separable envelope passes

The output of each row is a list of (coordinate,value) pairs, in exactly
the prescribed descending order. `read` specifies the contents of that
table, **not** a constant-time implementation of linked-list lookup.
The proven clock counts inspections in the shared row/column scans.
It excludes coordinate enumeration, table access and materialization.
Lattice coordinates are already ordered; a RAM implementation can fill
and query dense arrays rather than sort keys or search linked lists.
-/

noncomputable section
namespace Conic.Envelope

variable {c : ℝ} {X Y : Finset ℤ} {x y : ℤ} {f : Weights}

def keys (X : Finset ℤ) := X.sort (· ≥ ·)

@[simp] theorem mem_keys : x ∈ keys X ↔ x ∈ X := Finset.mem_sort _
@[simp] theorem keys_length (X : Finset ℤ) : (keys X).length = X.card := Finset.length_sort _

def pass (c : ℝ) (X : Finset ℤ) (f : Weights) : List (ℤ × ℝ) × ℕ :=
  let r := run c f (keys X) (keys X)
  (r.1.map (fun a => (a.1,atX c f a.1 a.2)),r.2)

def read (l : List (ℤ × ℝ)) (x : ℤ) : ℝ := (l.lookup x).getD 0

def result (c : ℝ) (X : Finset ℤ) (f : Weights) : Weights :=
  read (pass c X f).1

def lineMin (c : ℝ) (X : Finset ℤ) (hx : X.Nonempty) (f : Weights) (x : ℤ) :=
  X.inf' hx (atX c f x)

theorem pass_work (c : ℝ) (X : Finset ℤ) (f : Weights) :
    (pass c X f).2 ≤ 3*X.card := by
  have h := run_work c f (keys X) (keys X)
  rw [keys_length] at h
  dsimp only [pass]
  omega

/-- There is no missing coordinate and no spurious default label. -/
theorem pass_values (hc : 0 < c) (hx : X.Nonempty) (f : Weights) :
    (pass c X f).1 = (keys X).map (fun i => (i,lineMin c X hx f i)) := by
  have hs : (keys X).Pairwise (· > ·) := X.sort_sorted_gt
  have hn : keys X ≠ [] := by
    obtain ⟨i,hi⟩ := hx
    have hm := mem_keys.mpr hi
    exact fun h => by rw [h] at hm; exact List.not_mem_nil hm
  obtain ⟨rows,good,_⟩ := line hc f hs hs hn
  change List.map _ (run c f (keys X) (keys X)).1 = _
  refine Eq.trans ?_ (congrArg (List.map (fun i => (i,lineMin c X hx f i))) rows)
  rw [List.map_map]
  apply List.map_congr_left
  intro a ha
  obtain ⟨ha',hmin⟩ := good a ha
  apply congrArg (fun v => (a.1,v))
  exact le_antisymm (Finset.le_inf' hx _ (fun j hj => hmin j (mem_keys.mpr hj)))
    (Finset.inf'_le _ (mem_keys.mp ha'))

private theorem read_map (g : Weights) {L : List ℤ} (h : x ∈ L) :
    read (L.map (fun i => (i,g i))) x = g x := by
  induction L with
  | nil => exact (List.not_mem_nil h).elim
  | cons i t ih =>
    by_cases he : x = i
    · subst i
      simp [read]
    · have hh := ih ((List.mem_cons.mp h).resolve_left he)
      have eq : (x == i) = false := by simp [he]
      simp only [List.map_cons,read,List.lookup_cons,eq]
      exact hh

theorem result_min (hc : 0 < c) (hx : x ∈ X) (f : Weights) :
    result c X f x = lineMin c X ⟨x,hx⟩ f x := by
  rw [result,pass_values hc ⟨x,hx⟩]
  exact read_map _ (mem_keys.mpr hx)

/-- A matrix indexed by the horizontal integer first, then the vertical
integer. `rows` materializes one horizontal envelope for each vertical
index. The second pass uses those exact entries as weights. -/
abbrev Matrix := ℤ → ℤ → ℝ

def rows (c : ℝ) (X : Finset ℤ) (g : Matrix) (x y : ℤ) :=
  result c X (fun u => g u y) x

def twoPass (c : ℝ) (X Y : Finset ℤ) (g : Matrix) (x y : ℤ) :=
  result c Y (rows c X g x) y

def inspections (c : ℝ) (X Y : Finset ℤ) (g : Matrix) :=
  (∑ v ∈ Y, (pass c X (fun u => g u v)).2) +
  ∑ u ∈ X, (pass c Y (rows c X g u)).2

theorem inspections_le (c : ℝ) (X Y : Finset ℤ) (g : Matrix) :
    inspections c X Y g ≤ 6*X.card*Y.card := by
  have r : (∑ v ∈ Y, (pass c X (fun u => g u v)).2) ≤ ∑ _ ∈ Y, 3*X.card :=
    Finset.sum_le_sum fun _ _ => pass_work _ _ _
  have q : (∑ u ∈ X, (pass c Y (rows c X g u)).2) ≤ ∑ _ ∈ X, 3*Y.card :=
    Finset.sum_le_sum fun _ _ => pass_work _ _ _
  apply (add_le_add r q).trans
  simp only [Finset.sum_const,smul_eq_mul]
  exact le_of_eq (by ring)

def candidate (c : ℝ) (g : Matrix) (x y u v : ℤ) :=
  g u v + c*((x:ℝ)-u)^2 + c*((y:ℝ)-v)^2

theorem twoPass_le (hc : 0 < c) (hx : x ∈ X) (hy : y ∈ Y) (g : Matrix)
    {u v : ℤ} (hu : u ∈ X) (hv : v ∈ Y) :
    twoPass c X Y g x y ≤ candidate c g x y u v := by
  rw [twoPass,result_min hc hy,lineMin]
  apply (Finset.inf'_le _ hv).trans
  change rows c X g x v + c*((y:ℝ)-v)^2 ≤ _
  rw [rows,result_min hc hx,lineMin]
  exact add_le_add (Finset.inf'_le _ hu) le_rfl

theorem twoPass_attained (hc : 0 < c) (hx : x ∈ X) (hy : y ∈ Y) (g : Matrix) :
    ∃ u ∈ X, ∃ v ∈ Y, twoPass c X Y g x y = candidate c g x y u v := by
  rw [twoPass,result_min hc hy,lineMin]
  obtain ⟨v,hv,he⟩ := Finset.exists_mem_eq_inf' (show Y.Nonempty from ⟨y,hy⟩)
    (atX c (rows c X g x) y)
  rw [he,atX,rows,result_min hc hx,lineMin]
  obtain ⟨u,hu,he'⟩ := Finset.exists_mem_eq_inf' (show X.Nonempty from ⟨x,hx⟩)
    (atX c (fun a => g a v) x)
  exact ⟨u,hu,v,hv,congrArg (· + c*((y:ℝ)-v)^2) he'⟩

end Conic.Envelope
