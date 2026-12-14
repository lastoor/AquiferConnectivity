import RegularImprove.SharpPruned

/-!
# Certificate of the exact gauge reads sufficient for dyadic setup

Read a center and four probes at each root-reachable cell. The read set
depends on the input, but the algorithm needs only the answers at already
visited cells to decide on the next level. We prove both the quantitative
bound (five reads *per cell*, prior to deduplication) and that changing
the gauge at any unqueried point cannot change the answer. This is an
information and query count, not a machine-level construction-time bound.
-/
noncomputable section
namespace Finsler.Regular.Hybrid.Pruned
open Finsler.Geometry Finsler.Geometry.Cube Finsler.Geometry.Cube.Adaptive
open Finsler.StencilCount
open scoped Classical InnerProductSpace
variable {N J j : ℕ} {F F' : E → ℝ} {m M : ℝ} {i : Fin 3} {b : Bool}

def testPoints (i : Fin 3) (b : Bool) (a : Cell) : Finset E :=
  insert (center i b a.2) ((Finset.univ : Finset (Bool × Bool)).image (fun p =>
    probe i b (ctr a.2.1) (ctr a.2.2) p.1 (sign p.2 * step (2^a.1))))

def reads (F : E → ℝ) (m M : ℝ) (J : ℕ) : Finset E :=
  (Finset.univ : Finset (Fin 3 × Bool)).biUnion fun s =>
    (visited F m M s.1 s.2 J).biUnion (testPoints s.1 s.2)

def calls (F : E → ℝ) (m M : ℝ) (J : ℕ) : ℕ :=
  ∑ s : Fin 3 × Bool, 5 * (visited F m M s.1 s.2 J).card

theorem reads_le (F : E → ℝ) (m M : ℝ) (J : ℕ) :
    (reads F m M J).card ≤ calls F m M J := by
  have hf (s : Fin 3 × Bool) (a : Cell) : (testPoints s.1 s.2 a).card ≤ 5 := by
    apply (Finset.card_insert_le _ _).trans
    exact (Nat.add_le_add_right Finset.card_image_le 1).trans (by simp)
  apply Finset.card_biUnion_le.trans
  apply Finset.sum_le_sum
  intro s _
  apply Finset.card_biUnion_le.trans
  apply (Finset.sum_le_sum (fun a _ => hf s a)).trans
  rw [Finset.sum_const,smul_eq_mul,mul_comm]

theorem calls_le (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (hu : (2:ℝ)^J ≤ 3*(M/m)) :
    (calls F m M J : ℝ) ≤ min (104040*(M/m)) (1440*(M/m)^2) := by
  have hv (s : Fin 3 × Bool) :
      (visited F m M s.1 s.2 J).card ≤ (frontier F m M s.1 s.2 J).card :=
    Finset.card_le_card subset_frontier
  refine le_min ?_ ?_
  · have hl : calls F m M J ≤ 34680 * 2^J := by
      apply (Finset.sum_le_sum (s := Finset.univ) (fun s _ =>
        Nat.mul_le_mul_left 5 ((hv s).trans (frontier_count G hJ s.1 s.2)))).trans
      rw [Finset.sum_const,Finset.card_univ,smul_eq_mul]
      simp [Fintype.card_prod]
      omega
    have hc : (calls F m M J : ℝ) ≤ 34680 * (2:ℝ)^J := by exact_mod_cast hl
    linarith only [hc,hu]
  · have hx (s : Fin 3 × Bool) :
        3 * (5 * (visited F m M s.1 s.2 J).card) ≤ 80 * (2^J)^2 := by
      have := hv s
      have := frontier_size F m M s.1 s.2 J
      omega
    have hl : calls F m M J ≤ 160 * (2^J)^2 := by
      have h := Finset.sum_le_sum (s:=Finset.univ) (fun s _ => hx s)
      rw [← Finset.mul_sum,Finset.sum_const,Finset.card_univ,smul_eq_mul] at h
      rw [show Fintype.card (Fin 3 × Bool) = 6 by simp] at h
      unfold calls
      omega
    have hc : (calls F m M J : ℝ) ≤ 160 * ((2:ℝ)^J)^2 := by exact_mod_cast hl
    linarith only [hc,pow_le_pow_left₀ (by positivity) hu 2]

theorem same_pass (agree : ∀ z ∈ reads F m M J, F z = F' z)
    {a : Cell} (ha : a ∈ visited F m M i b J) :
    Pass F m M i b a.2 ↔ Pass F' m M i b a.2 := by
  have h (z) (hz : z ∈ testPoints i b a) : F z = F' z :=
    agree z (Finset.mem_biUnion.mpr ⟨(i,b),Finset.mem_univ _,
      Finset.mem_biUnion.mpr ⟨a,ha,hz⟩⟩)
  have hc : F (center i b a.2) = F' (center i b a.2) :=
    h _ (Finset.mem_insert_self ..)
  have hp (ax dir : Bool) :
      F (probe i b (ctr a.2.1) (ctr a.2.2) ax (sign dir * step (2^a.1))) =
      F' (probe i b (ctr a.2.1) (ctr a.2.2) ax (sign dir * step (2^a.1))) :=
    h _ (Finset.mem_insert_of_mem (Finset.mem_image.mpr ⟨(ax,dir),Finset.mem_univ _,rfl⟩))
  unfold Pass
  rw [hc]
  unfold Adaptive.center at hc
  simp only [Good,hp,hc]

theorem same_level (agree : ∀ z ∈ reads F m M J, F z = F' z)
    (i : Fin 3) (b : Bool) (hj : j ≤ J) : level F m M i b j = level F' m M i b j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [level,level,← ih (by omega)]
    apply Finset.biUnion_congr rfl
    intro a ha
    simp only [same_pass agree (enter (by omega : j ≤ J) ha)]

theorem same_kept (agree : ∀ z ∈ reads F m M J, F z = F' z)
    (i : Fin 3) (b : Bool) : kept F m M i b J = kept F' m M i b J := by
  have hv : visited F m M i b J = visited F' m M i b J := by
    apply Finset.biUnion_congr rfl
    intro j hj
    exact same_level agree i b (Nat.le_of_lt_succ (Finset.mem_range.mp hj))
  unfold kept
  rw [← hv]
  exact Finset.filter_congr fun _ ha => same_pass agree ha

/-- Agreement only on the input-dependent transcript, without any
regularity assumptions on the alternative replies, ensures every
emitted face is identical. -/
theorem determined (agree : ∀ z ∈ reads F m M J, F z = F' z) :
    output F m M J = output F' m M J := by
  unfold output records
  simp only [same_kept agree]

end Finsler.Regular.Hybrid.Pruned
end
