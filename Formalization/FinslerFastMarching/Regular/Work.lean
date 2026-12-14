import Regular.Triangles
import RegularError.Discrete
import Mathlib.Tactic.FieldSimp

/-!
# Reverse incidences and exact bucket work

This module counts label writes, face initializations and revisits, and
direct-index bucket positions in the real-RAM face-oracle model. It proves
that a face cache does not need refreshing when a nonincident node settles.
It does not implement an intrusive list or charge bit operations.
-/
noncomputable section
namespace Finsler.Regular.Triangles

open Finsler.RegularError Finsler.Geometry

variable {D : Domain} {I J R : Type*} {G : Grid D I (FaceAction J)} {Q : Gauge D}
variable (T : Triangles G Q)

/-- Total number of supplied faces, counting each at its own node. -/
def faceCount (W : Finset I) : ℕ := ∑ i ∈ W, (T.faces i).card

theorem face_bound {K : ℕ} {W : Finset I} (hk : ∀ i ∈ W, (T.faces i).card ≤ K) :
    T.faceCount W ≤ W.card * K := by
  simpa only [faceCount, smul_eq_mul] using
    (Finset.sum_le_card_nsmul W (fun i => (T.faces i).card) K hk)

variable [DecidableEq I]

def neighbors (G : Grid D I (FaceAction J)) (i : I) (f : J) : Finset I :=
  Finset.univ.image (G.next i (f,0))

/-- Reverse notifications after settling x. Count even a revisit to an
already settled face owner, to give an upper bound. A repeated neighbor
on one triangular face needs at most one notification. -/
def visits (W : Finset I) (x : I) : ℕ :=
  ∑ i ∈ W, ∑ f ∈ T.faces i, if x ∈ neighbors G i f then 1 else 0

theorem incidence (W : Finset I) :
    ∑ x ∈ W, T.visits W x ≤ 3 * T.faceCount W := by
  unfold visits faceCount
  rw [Finset.sum_comm, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [Finset.sum_comm, mul_comm, ← smul_eq_mul, ← Finset.sum_const]
  apply Finset.sum_le_sum
  intro f _
  rw [Finset.sum_boole, Nat.cast_id]
  have hs : W.filter (fun x => x ∈ neighbors G i f) ⊆ neighbors G i f :=
    fun _ hx => (Finset.mem_filter.mp hx).2
  apply le_trans (Finset.card_le_card hs)
  apply le_trans (Finset.card_image_le (s := Finset.univ) (f := G.next i (f,0)))
  simp

/-- Face-local attainable values, rather than an opaque refresh counter. -/
def cache (W : Finset I) (g : I → ℝ) (i : I) (f : J) : Set ℝ :=
  (fun p => G.trial Q i (f,p) g) '' weightsOn (G := G) W i f

theorem cache_stable {W : Finset I} {g : I → ℝ} {i x : I} {f : J}
    (hi : G.active i) (hf : f ∈ T.faces i) (hnot : x ∉ neighbors G i f) (t : ℝ) :
    cache (Q := Q) (G := G) (W.erase x) (Function.update g x t) i f = cache
      (Q := Q) (G := G) W g i f := by
  have hne (j : Fin 3) : G.next i (f,0) j ≠ x :=
    fun e => hnot (Finset.mem_image.mpr ⟨j,Finset.mem_univ _,e⟩)
  have hw : weightsOn (G := G) (W.erase x) i f = weightsOn (G := G) W i f := by
    have hj (j : Fin 3) : G.next i (f,0) j ∈ W.erase x ↔ G.next i (f,0) j ∈ W :=
      Finset.mem_erase.trans (and_iff_right (hne j))
    simp only [weightsOn, hj]
  have htr : (fun p => G.trial Q i (f,p) (Function.update g x t)) =
      (fun p => G.trial Q i (f,p) g) := by
    funext p
    simp only [T.trial_eq hi hf, Function.update_of_ne (hne _)]
  unfold cache
  rw [hw,htr]

variable [Fintype I] [LinearOrder R]

/-- On a genuine run, including the initialization, at most four
exact-minimization events per triangular face are needed. -/
theorem face_calls {rank : ℝ → R} {W : Finset I} {g u : I → ℝ} {L : List I}
    (run : (march G Q rank).Run W g L u) :
    T.faceCount W + (L.map (T.visits W)).sum ≤ 4 * T.faceCount W := by
  rw [← List.sum_toFinset _ run.once.1, run.once.2.1]
  have h : W.sum (T.visits W) ≤ 3 * T.faceCount W := T.incidence W
  omega

/-- The direct bucket array up to cap includes bucket zero. -/
def bins (gap cap : ℝ) : ℕ := ⌊cap / gap⌋₊ + 1

omit [DecidableEq I] [Fintype I] [LinearOrder R] in
theorem bins_exact {gap cap x : ℝ} (hg : 0 < gap) (hx : 0 ≤ x) (hu : x ≤ cap) :
    0 ≤ bucket gap x ∧ bucket gap x < (bins gap cap : ℤ) := by
  have hm := (bucket_priority hg).mono hu
  have hn : 0 ≤ bucket gap x := Int.floor_nonneg.mpr (div_nonneg hx hg.le)
  have hc : 0 ≤ bucket gap cap := le_trans hn hm
  have he : (bins gap cap : ℤ) = bucket gap cap + 1 := by
    unfold bucket at hc ⊢
    unfold bins
    rw [← Int.floor_toNat, Nat.cast_add, Nat.cast_one, Int.toNat_of_nonneg hc]
  exact ⟨hn,he.symm ▸ lt_of_le_of_lt hm (lt_add_of_pos_right _ zero_lt_one)⟩

/-- One common axial singleton at each node suffices for the sharper cap.
The other two nodes may have zero weights. `x` denotes the axial coordinate. -/
def Axis (G : Grid D I (FaceAction J)) (h width : ℝ) : Prop :=
  ∃ x : I → ℝ, ∃ α : ℝ, ∀ i, G.active i →
    α ≤ x i ∧ x i ≤ α + width ∧ ∃ j, x j = x i + h ∧
      ∃ a, G.admissible i a ∧ ‖G.w i a‖ ≤ h ∧ ∀ v, G.avg i a v = v j

omit [DecidableEq I] [LinearOrder R] in
theorem axial_cap {u : I → ℝ} (s : G.Solves Q u) {h width : ℝ}
    (axis : Axis G h width) (hh : 0 < h) (hw : 0 ≤ width) (k : I) :
    u k ≤ Q.M * (width + h) := by
  classical
  obtain ⟨x, α, hx⟩ := axis
  let V (j : I) := Q.M * (α + width + h - x j)
  have aux : ∀ i, G.active i → u i ≤ V i := by
    by_contra! hn
    let B := Finset.univ.filter fun i => G.active i ∧ V i < u i
    obtain ⟨j,hj,hj'⟩ := hn
    have hb : B.Nonempty := ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _,hj,hj'⟩⟩
    obtain ⟨i, hi, hmax⟩ := B.exists_max_image x hb
    obtain ⟨hai,hvi⟩ := (Finset.mem_filter.mp hi).2
    obtain ⟨_, hxi, z, hz, a, ha, hstep, havg⟩ := hx i hai
    have hvz : u z ≤ V z := by
      by_cases haz : G.active z
      · by_contra! hbad
        have hle := hmax z (Finset.mem_filter.mpr ⟨Finset.mem_univ _, haz, hbad⟩)
        linarith only [hz, hle, hh]
      · rw [s.terminal z haz]
        exact mul_nonneg Q.Mpos.le (sub_nonneg.mpr (by linarith only [hz,hxi]))
    have hcost := le_trans (Q.upper _ (G.mem hai) _) (mul_le_mul_of_nonneg_left hstep Q.Mpos.le)
    have ht := s.sub i hai a ha
    rw [Grid.trial, havg u] at ht
    have hev : V i = Q.M * h + V z := by unfold V; rw [hz]; ring
    linarith only [hev,hvi,hvz,hcost,ht]
  by_cases hk : G.active k
  · apply le_trans (aux k hk)
    exact mul_le_mul_of_nonneg_left (by linarith only [(hx k hk).1]) Q.Mpos.le
  · rw [s.terminal k hk]
    exact mul_nonneg Q.Mpos.le (add_nonneg hw hh.le)

/-- Oracle-event model: label extractions, one initialization per face,
reverse notifications, and a sequential pass through the bucket array.
Each face event costs one unit plus c for the accepted subface minimum. -/
def work (W : Finset I) (L : List I) (c B : ℕ) : ℕ :=
  L.length + (T.faceCount W + (L.map (T.visits W)).sum) * (1 + c) + B

theorem work_bounds {rank : ℝ → R} {W : Finset I} {g u : I → ℝ} {L : List I}
    (run : (march G Q rank).Run W g L u) (c B : ℕ) :
    W.card ≤ T.work W L c B ∧
    T.work W L c B ≤ W.card + 4 * T.faceCount W * (1 + c) + B := by
  unfold work
  rw [run.once.2.2]
  constructor
  · omega
  · exact add_le_add (add_le_add le_rfl (Nat.mul_le_mul_right _ (T.face_calls run))) le_rfl

omit [DecidableEq I] [Fintype I] [LinearOrder R] in
/-- The explicit scan term for the common 7m/36 margin from the rounded
layer certificate, with κ = M/m. -/
theorem sharp_bins {h m M width : ℝ} (hh : 0 < h) (hm : 0 < m) :
    bins (h * (7*m/36)) (M * (width+h)) =
      ⌊(36/7:ℝ) * (M/m) * (1 + width/h)⌋₊ + 1 := by
  have he : M * (width+h) / (h * (7*m/36)) = (36/7:ℝ) * (M/m) * (1 + width/h) := by
    field_simp
    ring
  rw [bins, he]

omit [LinearOrder R] in
/-- Combined exact solve and resource theorem. No axial assumption is needed:
the cap follows instead from the tangent-plane bound with overshoot δ. -/
theorem solve_with_work (c : ℕ) :
    let gap := T.step * T.margin
    let P := march G Q (bucket gap)
    let W := P.interior
    let B := bins gap (Q.M * D.r + Q.M * G.δ)
    ∃ L u, P.Run W 0 L u ∧ G.Solves Q u ∧ (∀ v, G.Solves Q v ↔ v = u) ∧
      (∀ i, 0 ≤ bucket gap (u i) ∧ bucket gap (u i) < (B : ℤ)) ∧
      W.card ≤ T.work W L c B ∧ T.work W L c B ≤ W.card + 4 * T.faceCount W * (1+c) + B := by
  obtain ⟨L,u,run,_,_,_,s,uniq⟩ := T.solve_buckets
  refine ⟨L,u,run,s,uniq,?_,T.work_bounds run c _⟩
  intro i
  apply bins_exact T.gap_pos (s.nonneg i)
  have hb := mul_nonneg Q.Mpos.le G.radius_pos.le
  by_cases hi : G.active i
  · exact s.uniform hb (G.general_shield Q) i hi
  · rw [s.terminal i hi]
    exact add_nonneg (mul_nonneg Q.Mpos.le D.radius_nonneg) hb

end Finsler.Regular.Triangles
end
