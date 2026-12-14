import RegularImprove.ExecuteFast

/-! # Dense cubic addressing, direct enumeration and six-neighbor incidences

This construction avoids the reference program's list deduplication.
Only the proof of agreement uses that original enumeration.
-/
namespace Finsler.Execute.Fast.Box
open Finsler.Execute.Cube
variable {n : ℕ}

abbrev size (n : ℕ) := (n+2)*((n+2)*(n+2))

def addr (n : ℕ) : Address (Site n) (size n) where
  key i := finProdFinEquiv (i 0,finProdFinEquiv (i 1,i 2))
  injective := by
    intro i k h
    obtain ⟨h₀,h₁₂⟩ := Prod.mk.inj (finProdFinEquiv.injective h)
    obtain ⟨h₁,h₂⟩ := Prod.mk.inj (finProdFinEquiv.injective h₁₂)
    funext j
    fin_cases j
    · exact h₀
    · exact h₁
    · exact h₂

def interior (n : ℕ) : List (Site n) :=
  (List.finRange n).flatMap fun i => (List.finRange n).flatMap fun j =>
    (List.finRange n).map fun k => ![i.succ.castSucc,j.succ.castSucc,k.succ.castSucc]

theorem interior_iff (i : Site n) : i ∈ interior n ↔ i ∈ active n := by
  rw [active_iff]
  constructor
  · intro h
    obtain ⟨a,_,h⟩ := List.mem_flatMap.mp h
    obtain ⟨b,_,h⟩ := List.mem_flatMap.mp h
    obtain ⟨c,_,rfl⟩ := List.mem_map.mp h
    intro j
    fin_cases j <;> simp
  · intro h
    let k : Axis → Fin n := fun j => ⟨(i j).val-1,by have := h j; omega⟩
    have hk (j : Axis) : (k j).succ.castSucc = i j := by
      apply Fin.ext
      change (i j).val-1+1 = (i j).val
      have := h j
      omega
    refine List.mem_flatMap.mpr ⟨k 0,List.mem_finRange _,List.mem_flatMap.mpr ⟨k 1,
      List.mem_finRange _,List.mem_map.mpr ⟨k 2,List.mem_finRange _,?_⟩⟩⟩
    simp only [hk]
    funext j
    fin_cases j <;> rfl

theorem interior_size (n : ℕ) : (interior n).length = n^3 := by
  simp only [interior,List.length_flatMap,List.length_map,List.length_finRange,
    List.map_const',List.sum_replicate,smul_eq_mul]
  ring

theorem interior_set (n : ℕ) : (interior n).toFinset = (active n).toFinset := by
  ext i
  simp only [List.mem_toFinset,interior_iff]

theorem interior_distinct (n : ℕ) : (interior n).Nodup := by
  apply List.dedup_eq_self.mp
  apply (List.dedup_sublist _).eq_of_length
  have eq : (interior n).dedup.toFinset = (interior n).toFinset := by ext; simp
  rw [← List.toFinset_card_of_nodup (List.nodup_dedup _),eq,
    interior_set,node_count,interior_size]

theorem reciprocal {k : Site n} (hk : k ∈ active n) (j : Axis) (b : Bool) :
    neighbor (neighbor k j b) j (!b) = k := by
  funext l
  by_cases e : l = j
  · subst l
    obtain ⟨hu,hv⟩ := (active_iff k).mp hk j
    apply Fin.ext
    cases b <;> simp [neighbor,bump] <;> omega
  · simp [neighbor,Function.update_of_ne e]

/-- Store the three coordinates by value. This prevents a sequence of queue
reinserts from retaining a long chain of delayed Function.update calls. -/
abbrev Record (n : ℕ) := Fin (n+2) × Fin (n+2) × Fin (n+2)

@[noinline] def pack (i : Site n) : Record n := (i 0,i 1,i 2)
@[noinline] def unpack (p : Record n) : Site n := ![p.1,p.2.1,p.2.2]

theorem snap_eq (i : Site n) : unpack (pack i) = i := by
  funext j
  fin_cases j <;> rfl

def back (i : Site n) : List (Site n) :=
  (List.finRange 3).flatMap fun j => [unpack (pack (neighbor i j false)),unpack (pack (neighbor i j true))]

theorem back_size (i : Site n) : (back i).length = 6 := rfl

theorem touches {i k : Site n} (hk : k ∈ active n) (j : Axis) (b : Bool)
    (e : neighbor k j b = i) : k ∈ back i := by
  refine List.mem_flatMap.mpr ⟨j,List.mem_finRange _,?_⟩
  simp only [snap_eq]
  have h := reciprocal hk j b
  rw [e] at h
  cases b
  · exact List.mem_cons.mpr (Or.inr (List.mem_singleton.mpr h.symm))
  · exact List.mem_cons.mpr (Or.inl h.symm)

/-- Both fields already contain the mesh scaling. -/
structure Field (n : ℕ) where
  b : Site n → ℚ
  c : Site n → Axis → Bool → ℚ

namespace Field
variable (F : Field n)

def raw (l : List (Site n)) : Octants (Site n) := ⟨l,neighbor,F.b,F.c⟩
def fast := F.raw (interior n)
def slow := F.raw (active n)

def plan : Plan F.fast (size n) where
  addr := addr n
  seed := interior n
  complete _ := Iff.rfl
  active i := decide (∀ j, 0 < (i j).val ∧ (i j).val < n+1)
  inside i := by rw [decide_eq_true_eq,← active_iff]; exact (interior_iff _).symm
  back := back
  reverse _ _ k hk := touches ((interior_iff k).mp hk)

theorem proper (H : F.slow.table.Proper) : F.fast.table.Proper := by
  obtain ⟨u,hu⟩ := H.escape
  exact ⟨fun i hi => H.bnn i ((interior_iff i).mp hi),
    fun i hi => H.cpos i ((interior_iff i).mp hi),
    u,fun i hi => hu i ((interior_iff i).mp hi)⟩

theorem same_real (g u : Site n → ℝ) :
    F.slow.table.SolvesReal g u ↔ F.fast.table.SolvesReal g u := by
  constructor
  · intro h
    exact ⟨fun i hi => h.boundary i (mt (interior_iff i).mpr hi),
      fun i hi => h.below i ((interior_iff i).mp hi),
      fun i hi => h.attains i ((interior_iff i).mp hi)⟩
  · intro h
    exact ⟨fun i hi => h.boundary i (mt (interior_iff i).mp hi),
      fun i hi => h.below i ((interior_iff i).mpr hi),
      fun i hi => h.attains i ((interior_iff i).mpr hi)⟩

theorem same_labels (H : F.slow.table.Proper) (g : Site n → ℚ) :
    F.plan.result g = (F.slow.solve g).2 := by
  have h := (F.plan.exact_real (F.proper H) back_size (interior_distinct n) g _).mpr rfl
  have eq := (F.slow.table.solve_real H g _).mp ((F.same_real _ _).mpr h)
  funext i
  exact Rat.cast_injective (α := ℝ) (congrFun eq i)

/-- Eight refresh calls per unknown, including the initial frontier.
At most seven of these per unknown can invoke the seven-mask routine. -/
theorem checks (H : F.slow.table.Proper) (g : Site n → ℚ) :
    let r := F.plan.solve g
    r.order.Nodup ∧ r.order.toFinset = (active n).toFinset ∧ r.order.length = n^3 ∧
    r.visits = 8*n^3 ∧ r.batches ≤ 7*n^3 ∧
    masks.length*r.batches ≤ 49*n^3 ∧
    (∀ u, F.slow.table.SolvesReal (Table.lift g) u ↔ u = Table.lift (F.plan.label g r.values)) := by
  obtain ⟨hr,hv,hb⟩ := F.plan.run_count (F.proper H) back_size (interior_distinct n) g
  have se : F.plan.seed.length = n^3 := interior_size n
  rw [se] at hv hb
  obtain ⟨hd,he,hl⟩ := hr.once
  have eq : F.fast.table.problem.interior = (active n).toFinset := interior_set n
  rw [eq] at he hl
  rw [node_count] at hl
  refine ⟨hd,he,hl,hv,hb,?_,fun u => (F.same_real _ _).trans
    (F.plan.exact_real (F.proper H) back_size (interior_distinct n) g u)⟩
  rw [mask_count]
  omega

end Field
end Finsler.Execute.Fast.Box
