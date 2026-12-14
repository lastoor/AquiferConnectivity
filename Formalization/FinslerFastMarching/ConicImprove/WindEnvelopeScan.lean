import ConicImprove.WindEnvelope

/-!
# Certified linear scan of the lower envelope

For n columns and m queries in sorted order, the computed list contains
exactly the requested rows, each paired with a true minimizing column.
The total number of stack inspections (push and query combined) is at
most 2n+m; each visit uses a bounded number of field operations and
comparisons. Inputs are already ordered lattice coordinates.
-/

noncomputable section
namespace Conic.Envelope
variable {c : ℝ} {f : Weights} {x : ℝ} {i j q : ℤ} {L M N X : List ℤ}

theorem head_min (hc : 0 < c) (hv : Valid c f (i::L))
    (h : ∀ j t, L = j::t → cross c f j i ≤ x) :
    ∀ j ∈ i::L, atX c f x i ≤ atX c f x j := by
  induction L generalizing i with
  | nil => simp
  | cons j t ih =>
    rw [Valid] at hv
    have hh := h j t rfl
    have hb := (switch hc hv.1 f x).1.mpr hh
    have ht := ih hv.2.1 (fun k rest he => (hv.2.2 k rest he).le.trans hh)
    intro k hk
    rcases List.mem_cons.mp hk with rfl|hk'
    · exact le_rfl
    · exact hb.trans (ht k hk')

def trim (c : ℝ) (f : Weights) (x : ℝ) : List ℤ → List ℤ × ℕ
  | [] => ([],1)
  | [i] => ([i],1)
  | i::j::tail =>
    if x ≤ cross c f j i then
      let r := trim c f x (j::tail)
      (r.1,r.2+1)
    else (i::j::tail,1)

theorem trim_work (c : ℝ) (f : Weights) (x : ℝ) (L : List ℤ) :
    (trim c f x L).2 + (trim c f x L).1.length = L.length + 1 := by
  induction L with
  | nil => rfl
  | cons i t ih =>
    cases t with
    | nil => rfl
    | cons j u =>
      rw [trim]
      split <;> simp only [List.length_cons] at * <;> omega

theorem trim_ok (hc : 0 < c) (hv : Valid c f L) (hne : L ≠ []) (x : ℝ) :
    let r := (trim c f x L).1
    Valid c f r ∧ r ≠ [] ∧ r ⊆ L ∧
      (∀ y ≤ x, Covers c f y r L) ∧ ∀ j ∈ L, atX c f x (r.headD 0) ≤ atX c f x j := by
  induction L with
  | nil => exact (hne rfl).elim
  | cons i t ih =>
    cases t with
    | nil =>
      rw [trim]
      exact ⟨hv,hne,List.Subset.refl _,fun y _ => Covers.refl _ _ _ _,by simp⟩
    | cons j u =>
      have hs := hv
      rw [Valid] at hv
      rw [trim]
      split
      next h =>
        obtain ⟨hv',hne',hsub,hcv,hmin⟩ := ih hv.2.1 (List.cons_ne_nil _ _)
        refine ⟨hv',hne',List.subset_cons_of_subset _ hsub,?_,?_⟩
        · intro y hy
          apply (hcv y hy).trans
          intro k hk
          rcases List.mem_cons.mp hk with rfl|hk'
          · exact ⟨j,List.mem_cons_self,(switch hc hv.1 f y).2.mpr (hy.trans h)⟩
          · exact ⟨k,hk',le_rfl⟩
        · intro k hk
          rcases List.mem_cons.mp hk with rfl|hk'
          · exact (hmin j List.mem_cons_self).trans ((switch hc hv.1 f x).2.mpr h)
          · exact hmin _ hk'
      next h =>
        refine ⟨hs,hne,List.Subset.refl _,fun y _ => Covers.refl _ _ _ _,?_⟩
        apply head_min hc hs
        intro k l e
        cases e
        exact (lt_of_not_ge h).le

/-- Return a minimizing column at each query and the number of stack
inspections. The fallback 0 is unreachable on a nonempty envelope. -/
def scan (c : ℝ) (f : Weights) : List ℤ → List ℤ → List (ℤ × ℤ) × ℕ
  | [],_ => ([],0)
  | x::tail,L =>
    let r := trim c f (x:ℝ) L
    let s := scan c f tail r.1
    ((x,r.1.headD 0)::s.1,r.2+s.2)

theorem scan_work (c : ℝ) (f : Weights) (X L : List ℤ) :
    (scan c f X L).2 ≤ L.length + X.length := by
  induction X generalizing L with
  | nil => simp [scan]
  | cons x t ih =>
    have h := ih (trim c f (x:ℝ) L).1
    have ht := trim_work c f (x:ℝ) L
    simp only [scan,List.length_cons]
    omega

theorem scan_rows (c : ℝ) (f : Weights) (X L : List ℤ) :
    (scan c f X L).1.map Prod.fst = X := by
  induction X generalizing L with
  | nil => rfl
  | cons x t ih => simp only [scan,List.map_cons,ih]

theorem scan_ok (hc : 0 < c) (hv : Valid c f L) (hne : L ≠ [])
    (hsub : L ⊆ M) (hs : X.Pairwise (· > ·)) (hcov : ∀ x ∈ X, Covers c f (x:ℝ) L M) :
    ∀ a ∈ (scan c f X L).1, a.2 ∈ M ∧ ∀ j ∈ M, atX c f a.1 a.2 ≤ atX c f a.1 j := by
  induction X generalizing L with
  | nil => simp [scan]
  | cons x t ih =>
    obtain ⟨hx,ht⟩ := List.pairwise_cons.mp hs
    obtain ⟨hv',hne',hsub',hcv,hmin⟩ := trim_ok hc hv hne x
    intro a ha
    rw [scan] at ha
    rcases List.mem_cons.mp ha with rfl|ha'
    · constructor
      · apply hsub
        apply hsub'
        change (trim c f (x:ℝ) L).1.headD 0 ∈ (trim c f (x:ℝ) L).1
        cases hr : (trim c f (x:ℝ) L).1
        · exact (hne' hr).elim
        · exact List.mem_cons_self
      · intro j hj
        obtain ⟨i,hi,hij⟩ := hcov x List.mem_cons_self j hj
        exact (hmin i hi).trans hij
    · refine ih hv' hne' (fun _ h => hsub (hsub' h)) ht ?_ a ha'
      intro y hy
      exact (hcv (y:ℝ) (Int.cast_le.mpr (hx y hy).le)).trans
        (hcov y (List.mem_cons_of_mem _ hy))

def run (c : ℝ) (f : Weights) (X L : List ℤ) :=
  let r := build c f L
  let s := scan c f X r.1
  (s.1,r.2+s.2)

theorem run_work (c : ℝ) (f : Weights) (X L : List ℤ) :
    (run c f X L).2 ≤ 2*L.length + X.length := by
  have h := build_work c f L
  have hs := scan_work c f X (build c f L).1
  dsimp only [run]
  omega

/-- Correctness, completeness and operation budget of a single line. -/
theorem line (hc : 0 < c) (f : Weights) (hX : X.Pairwise (· > ·))
    (hL : L.Pairwise (· > ·)) (hne : L ≠ []) :
    let r := run c f X L
    r.1.map Prod.fst = X ∧
    (∀ a ∈ r.1, a.2 ∈ L ∧ ∀ j ∈ L, atX c f a.1 a.2 ≤ atX c f a.1 j) ∧
    r.2 ≤ 2*L.length + X.length := by
  obtain ⟨hv,hsub,hcov⟩ := build_ok hc f hL
  have hn : (build c f L).1 ≠ [] := by
    obtain ⟨j,t,e⟩ := List.ne_nil_iff_exists_cons.mp hne
    obtain ⟨i,hi,_⟩ := hcov 0 j (by rw [e]; exact List.mem_cons_self)
    exact fun he => by rw [he] at hi; exact List.not_mem_nil hi
  exact ⟨scan_rows ..,scan_ok hc hv hn hsub hX (fun _ _ => hcov _),run_work ..⟩

end Conic.Envelope
