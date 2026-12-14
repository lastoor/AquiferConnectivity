import RegularImprove.ExecuteRandersAuto

/-!
# A self-contained rational Randers update with a verified error interval

The proposal stage tries each of the seven possible active sets. If Y
has independent columns on a support, let G=YᵀY there, u=G⁻¹1, v=G⁻¹d.
At an interior critical point p is proportional to λu−v, where
   A λ² − 2 B λ + C = 1,  A=1ᵀu, B=1ᵀv, C=dᵀv.
Use the larger root, round it upwards and clip negative weights. Degenerate
inputs are handled by total rational arithmetic and a feasible fallback.
The proof never trusts root selection, rank, or support identification:
every proposed point gets a fresh dual certificate for the *entire* face.
The final enclosing interval, rather than a success flag in the optimizer,
determines whether the requested tolerance was achieved. No uniform width
or runtime over all inputs is claimed.
-/
namespace Finsler.Execute.Randers
open Finset

def cross (x y : Triple) : Triple :=
  ![x 1*y 2 - x 2*y 1,x 2*y 0 - x 0*y 2,x 0*y 1 - x 1*y 0]

def linearSolve (g : Axis → Triple) (d : Triple) : Triple :=
  let a := cross (g 1) (g 2)
  let b := cross (g 2) (g 0)
  let c := cross (g 0) (g 1)
  let det := dot (g 0) a
  fun j => (d 0*a j + d 1*b j + d 2*c j) / det

/-- Outside the active block the system is padded with the identity. -/
def gram (F : Face) (s : Mask) (i j : Axis) : ℚ :=
  if i ∈ s ∧ j ∈ s then dot (F.y i) (F.y j) else if i = j then 1 else 0

def proposal (F : Face) (s : Mask) (k : ℕ) : Triple :=
  let one : Triple := fun j => if j ∈ s then 1 else 0
  let d : Triple := fun j => if j ∈ s then F.d j else 0
  let u := linearSolve (gram F s) one
  let v := linearSolve (gram F s) d
  let A := dot one u
  let B := dot one v
  let C := dot d v
  let t := (B + radius (B^2 - A*(C-1)) k) / A
  fun j => if j ∈ s then t*u j - v j else 0

def clip (x : Triple) : Triple :=
  let z := ∑ j, max (x j) 0
  if 0 < z then fun j => max (x j) 0 / z
  else fun j => if j = 0 then 1 else 0

theorem clip_feasible (x : Triple) : (∀ j, 0 ≤ clip x j) ∧ ∑ j, clip x j = 1 := by
  let z := ∑ j, max (x j) 0
  by_cases h : 0 < z
  · have e (j : Axis) : clip x j = max (x j) 0 / z := by
      simp only [clip,show 0 < ∑ j, max (x j) 0 from h,if_true,z]
    refine ⟨fun j => by rw [e]; exact div_nonneg (le_max_right _ _) h.le,?_⟩
    simp only [e,← sum_div]
    exact div_self h.ne'
  · have e (j : Axis) : clip x j = if j = 0 then 1 else 0 := by
      simp only [clip,show ¬ 0 < ∑ j, max (x j) 0 from h,if_false]
    simp only [e]
    exact ⟨fun _ => by split <;> norm_num, by simp⟩

def attempt (F : Face) (k : ℕ) (s : Mask) : Witness :=
  make F (clip (proposal F s k)) k

theorem attempt_ok (F : Face) (k : ℕ) (s : Mask) : check F (attempt F k s) = true :=
  make_checked _ (clip_feasible _).1 (clip_feasible _).2 _

def gap (C : Witness) := C.hi - C.lo

/-- Return the narrowest certified proposal. On a nonempty mask list
the fallback is unreachable. -/
def solve (F : Face) (k : ℕ) : Witness :=
  let best := (masks.map (attempt F k)).argmin gap
  match best with
  | some c => c
  | none => attempt F k {0}

theorem solve_checked (F : Face) (k : ℕ) : check F (solve F k) = true := by
  unfold solve
  dsimp only
  cases e : (masks.map (attempt F k)).argmin gap with
  | none => exact attempt_ok _ _ _
  | some c =>
    have hm : c ∈ (masks.map (attempt F k)).argmin gap := e
    obtain ⟨s,_,rfl⟩ := List.mem_map.mp (List.argmin_mem hm)
    exact attempt_ok F k s

theorem best_gap (F : Face) (k : ℕ) {s : Mask} (hs : s.Nonempty) :
    gap (solve F k) ≤ gap (attempt F k s) := by
  have hs' : attempt F k s ∈ masks.map (attempt F k) :=
    List.mem_map_of_mem ((masks_complete _).mpr hs)
  unfold solve
  dsimp only
  cases e : (masks.map (attempt F k)).argmin gap with
  | none =>
    rw [List.argmin_eq_none.mp e] at hs'
    exact False.elim (List.not_mem_nil hs')
  | some c =>
    have hm : c ∈ (masks.map (attempt F k)).argmin gap := e
    exact List.le_of_mem_argmin hs' hm

/-- For any requested tolerance, a narrow enough returned interval
certifies the actual primal against all continuous real competitors. -/
theorem solve_guarantee (F : Face) (k : ℕ) {ε : ℚ} (ok : gap (solve F k) ≤ ε) :
    Finsler.Geometry.Simplex (realWeights (solve F k)) ∧
    ∀ p, Finsler.Geometry.Simplex p →
      objective F (realWeights (solve F k)) ≤ objective F p + (ε:ℝ) := by
  obtain ⟨h,hl,hu⟩ := check_sound (solve_checked F k)
  refine ⟨h,fun p hp => ?_⟩
  have he : ((solve F k).hi:ℝ) - (solve F k).lo ≤ ε := by unfold gap at ok; exact_mod_cast ok
  linarith only [hl p hp,hu,he]

/-- Exact-rational replay tuple: lower bound, upper bound and barycentric weights. -/
def summary (F : Face) (k : ℕ) : ℚ × ℚ × ℚ × ℚ × ℚ :=
  let c := solve F k
  (c.lo,c.hi,c.p 0,c.p 1,c.p 2)

end Finsler.Execute.Randers
