import Regular.March
import Geometry.Causality
import RegularError.Core
import Mathlib.Analysis.Convex.Topology
import Mathlib.Algebra.Order.Floor.Ring

/-!
# The regular three-dimensional scheme

An action comprises one face index and all three real barycentric coordinates.
We derive the local optimizer, consistency of recomputation, strict causality
and a frontier from finite faces, chart certificates and angular coverage.
The output is a solution in exactly the form used by the error theorem.
No smoothness of the gauges, oracle for minimizers, or existence of a global
fixed point enters the hypotheses. An exact minimization oracle is relevant
to the cost model, not to existence.
-/

noncomputable section
namespace Finsler.Regular

open Finsler.Geometry Finsler.RegularError
open scoped InnerProductSpace

abbrev Weights := Fin 3 → ℝ
abbrev FaceAction (J : Type*) := J × Weights

variable {I J R : Type*} {D : Domain}

/-- A finite family of faces at each interior node. The projected chart
points and integer ray scales are used to certify the gap. The assumptions
do not need the rays to be primitive or the fan to be nonoverlapping.
Every barycentric vector on every listed face is available. -/
structure Triangles (G : Grid D I (FaceAction J)) (Q : Gauge D) where
  faces : I → Finset J
  step : ℝ
  margin : ℝ
  step_pos : 0 < step
  margin_pos : 0 < margin
  chartPoint : I → J → Fin 3 → E
  scale : I → J → Fin 3 → ℝ
  subadd : ∀ i, G.active i → ∀ v w, Q.F (G.pos i) (v + w) ≤
    Q.F (G.pos i) v + Q.F (G.pos i) w
  all_weights : ∀ i, G.active i → ∀ f p,
    G.admissible i (f,p) ↔ f ∈ faces i ∧ Simplex p
  weights : ∀ i, G.active i → ∀ f ∈ faces i, ∀ p, G.p i (f,p) = p
  vertices : ∀ i, G.active i → ∀ f ∈ faces i, ∀ p, G.next i (f,p) = G.next i (f,0)
  offsets : ∀ i, G.active i → ∀ f ∈ faces i, ∀ k,
    G.pos (G.next i (f,0) k) - G.pos i = step • (scale i f k • chartPoint i f k)
  scale_ge : ∀ i, G.active i → ∀ f ∈ faces i, ∀ k, 1 ≤ scale i f k
  certificate : ∀ i, G.active i → ∀ f ∈ faces i,
    ChartMargin (Q.F (G.pos i)) (chartPoint i f) margin

/-- Ordered priorities preserving the predecessor gap. -/
structure Priority [LinearOrder R] (gap : ℝ) (rank : ℝ → R) : Prop where
  mono : Monotone rank
  jump : ∀ x y, x + gap ≤ y → rank x < rank y

theorem exact_priority {gap : ℝ} (h : 0 < gap) : Priority gap id := by
  exact ⟨monotone_id, fun x _ he => lt_of_lt_of_le (lt_add_of_pos_right x h) he⟩

def bucket (gap x : ℝ) : ℤ := ⌊x / gap⌋

theorem bucket_priority {gap : ℝ} (h : 0 < gap) : Priority gap (bucket gap) := by
  refine ⟨fun {_ _} hxy => Int.floor_mono (div_le_div_of_nonneg_right hxy h.le), ?_⟩
  intro x y hxy
  have e : x / gap + 1 ≤ y / gap := by
    simpa only [add_div, div_self h.ne'] using div_le_div_of_nonneg_right hxy h.le
  have a := Int.floor_mono e
  rw [Int.floor_add_one] at a
  exact lt_of_lt_of_le (lt_add_of_pos_right _ zero_lt_one) a

variable {G : Grid D I (FaceAction J)} {Q : Gauge D}

namespace Triangles

variable (T : Triangles G Q) {i : I} {f : J}

theorem gap_pos : 0 < T.step * T.margin := mul_pos T.step_pos T.margin_pos

/-- Subadditivity and the upper norm bound already imply continuity in the
last variable, without a separate regularity assumption. -/
theorem continuous_gauge (hi : G.active i) (hs : ∀ v w, Q.F (G.pos i) (v + w) ≤
    Q.F (G.pos i) v + Q.F (G.pos i) w) : Continuous (Q.F (G.pos i)) := by
  have hL : LipschitzWith ⟨Q.M, Q.Mpos.le⟩ (Q.F (G.pos i)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    rw [Real.dist_eq, dist_eq_norm]
    have xy := hs (x-y) y
    have yx := hs (y-x) x
    rw [sub_add_cancel] at xy yx
    have b := Q.upper _ (G.mem hi) (x-y)
    have c := Q.upper _ (G.mem hi) (y-x)
    rw [norm_sub_rev] at c
    change |Q.F (G.pos i) x - Q.F (G.pos i) y| ≤ Q.M * ‖x-y‖
    exact abs_le.mpr ⟨by linarith only [yx,c], by linarith only [xy,b]⟩
  exact hL.continuous

theorem trial_eq (hi : G.active i) (hf : f ∈ T.faces i) (p : Weights) (g : I → ℝ) :
    G.trial Q i (f,p) g =
    action (Q.F (G.pos i)) T.step (T.chartPoint i f) (T.scale i f)
      (fun j => g (G.next i (f,0) j)) p := by
  have he : G.w i (f,p) = T.step •
      bary (fun j => T.scale i f j • T.chartPoint i f j) p := by
    unfold Grid.w Grid.z bary
    rw [T.weights i hi f hf, T.vertices i hi f hf, Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [T.offsets i hi f hf j, smul_comm]
  unfold Grid.trial Grid.avg action
  rw [he, Q.hom _ (G.mem hi) _ T.step_pos.le,
    T.weights i hi f hf, T.vertices i hi f hf]

theorem continuous_trial (hi : G.active i) (hf : f ∈ T.faces i) (g : I → ℝ) :
    Continuous (fun p : Weights => G.trial Q i (f,p) g) := by
  simp only [T.trial_eq hi hf, action, bary]
  refine Continuous.add (continuous_const.mul ?_) ?_
  · apply (continuous_gauge hi (T.subadd i hi)).comp
    exact continuous_finset_sum _ fun j _ => (continuous_apply j).smul continuous_const
  · exact continuous_finset_sum _ fun j _ => (continuous_apply j).mul continuous_const

/-- The support restriction is closed, including at an edge or a vertex. -/
def weightsOn (W : Finset I) (i : I) (f : J) : Set Weights :=
  stdSimplex ℝ (Fin 3) ∩ ⋂ j : Fin 3, ⋂ _ : G.next i (f,0) j ∈ W, {p | p j = 0}

theorem compact_weightsOn (W : Finset I) (i : I) (f : J) :
    IsCompact (weightsOn (G := G) W i f) :=
  (isCompact_stdSimplex (Fin 3)).inter_right
    (isClosed_iInter fun j => isClosed_iInter fun _ =>
      isClosed_eq (continuous_apply j) continuous_const)

variable [Fintype I]

/-- Exactly those neighbors with a nonzero coefficient are used. -/
def march (G : Grid D I (FaceAction J)) (Q : Gauge D) (rank : ℝ → R) :
    Problem I (FaceAction J) ℝ R := by
  classical
  exact {
    interior := Finset.univ.filter G.active
    allowed := G.admissible
    uses := fun i a k => ∃ j, G.p i a j ≠ 0 ∧ G.next i a j = k
    eval := G.trial Q
    rank := rank }

variable {rank : ℝ → R}

@[simp] theorem mem_interior :
    i ∈ (march G Q rank).interior ↔ G.active i := by
  classical
  simp [march]

theorem enabled_iff (hi : G.active i) (W : Finset I) (p : Weights) :
    (march G Q rank).Enabled W i (f,p) ↔
    f ∈ T.faces i ∧ p ∈ weightsOn (G := G) W i f := by
  change ((G.admissible i (f,p)) ∧
    ∀ k, (∃ j, G.p i (f,p) j ≠ 0 ∧ G.next i (f,p) j = k) → k ∉ W) ↔ _
  rw [T.all_weights i hi]
  constructor
  · rintro ⟨⟨hf,hp⟩,hne⟩
    refine ⟨hf, hp, Set.mem_iInter₂.mpr ?_⟩
    intro j hj
    change p j = 0
    by_contra h
    rw [T.weights i hi f hf p, T.vertices i hi f hf p] at hne
    exact hne _ ⟨j, h, rfl⟩ hj
  · rintro ⟨hf,hp,h⟩
    refine ⟨⟨hf,hp⟩, ?_⟩
    rw [T.weights i hi f hf p, T.vertices i hi f hf p]
    rintro k ⟨j,hj,rfl⟩ hk
    exact hj (Set.mem_iInter₂.mp h j hk)

include T in
/-- Compactness of the entire set of attainable tentative costs, including
empty or partially settled faces. No postulated minimizer oracle. -/
theorem compact_trials (hi : G.active i) (g : I → ℝ) (W : Finset I) :
    IsCompact {t : ℝ | ∃ a, (march G Q rank).Enabled W i a ∧ G.trial Q i a g = t} := by
  let s := fun f => (fun p => G.trial Q i (f,p) g) '' weightsOn (G := G) W i f
  suffices heq : {t : ℝ | ∃ a, (march G Q rank).Enabled W i a ∧ G.trial Q i a g = t} =
      ⋃ f ∈ T.faces i, s f by
    rw [heq]
    exact (T.faces i).isCompact_biUnion fun f hf =>
      (compact_weightsOn W i f).image (T.continuous_trial hi hf g)
  ext t
  constructor
  · rintro ⟨⟨f,p⟩,h,rfl⟩
    obtain ⟨hf,hp⟩ := (T.enabled_iff hi W p).mp h
    exact Set.mem_iUnion₂.mpr ⟨f,hf,p,hp,rfl⟩
  · intro ht
    obtain ⟨f,hf,p,hp,rfl⟩ := Set.mem_iUnion₂.mp ht
    exact ⟨(f,p), (T.enabled_iff hi W p).mpr ⟨hf,hp⟩, rfl⟩

include T in
/-- Every complete stencil yields a globally increasing direction with
at least one forward vertex on some face at each interior point.
That vertex alone suffices to expose a trial at the frontier. -/
theorem forward (hi : G.active i) (e : E) (he : ‖e‖ = 1) :
    ∃ a, (march G Q rank).allowed i a ∧ ∀ j, (march G Q rank).uses i a j →
      ⟪e, G.pos i⟫_ℝ < ⟪e, G.pos j⟫_ℝ := by
  obtain ⟨⟨f,p⟩,ha,t,ht,heq⟩ := G.cover i hi e he
  have hf := ((T.all_weights i hi f p).mp ha).1
  have hsum : 0 < ⟪e,G.w i (f,p)⟫_ℝ := by
    change G.w i (f,p) = t • e at heq
    simpa only [heq, real_inner_smul_right, real_inner_self_eq_norm_sq, he, one_pow, mul_one]
      using ht
  rw [G.dot_w] at hsum
  have hinc : ∃ k : Fin 3, ⟪e, G.pos i⟫_ℝ < ⟪e, G.pos (G.next i (f,p) k)⟫_ℝ := by
    by_contra! h
    apply not_le_of_gt hsum
    apply Finset.sum_nonpos
    intro k _
    apply mul_nonpos_of_nonneg_of_nonpos (G.pnn i hi _ ha k)
    rw [Grid.z, inner_sub_right]
    exact sub_nonpos.mpr (h k)
  obtain ⟨k,hk⟩ := hinc
  let q : Weights := fun j => if j = k then 1 else 0
  have hq : Simplex q := by
    exact ⟨fun j => by simp [q]; split <;> norm_num, by simp [q]⟩
  refine ⟨(f,q), (T.all_weights i hi f q).mpr ⟨hf,hq⟩, ?_⟩
  rintro j ⟨b,hb,rfl⟩
  rw [T.weights i hi f hf q] at hb
  have eb : b = k := by
    by_contra h
    exact hb (by simp [q,h])
  rw [eb, T.vertices i hi f hf q]
  rwa [T.vertices i hi f hf p] at hk

variable [LinearOrder R]

/-- Derive all assumptions of the abstract march from the geometry and
the actual continuous simplex objective. -/
theorem valid (pr : Priority (T.step * T.margin) rank) : (march G Q rank).Valid := by
  constructor
  · intro i a _ u v h
    unfold march
    dsimp only
    unfold Grid.trial Grid.avg
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : G.p i a j = 0
    · simp only [hj, zero_mul]
    · rw [h _ ⟨j,hj,rfl⟩]
  · let e : E := EuclideanSpace.single (0 : Fin 3) (1 : ℝ)
    have he : ‖e‖ = 1 := by simp [e]
    exact (march G Q rank).accessible_of_progress (fun i => ⟪e,G.pos i⟫_ℝ)
      (fun i hi => T.forward (mem_interior.mp hi) e he)
  · intro i hi W g ha
    obtain ⟨a,ha⟩ := ha
    obtain ⟨t,⟨b,hb,hbt⟩,ht⟩ :=
      (T.compact_trials (rank := rank) (mem_interior.mp hi) g W).exists_isLeast
        ⟨_,a,ha,rfl⟩
    refine ⟨t,b,⟨hb,?_⟩,hbt⟩
    intro c hc
    change G.trial Q i b g ≤ G.trial Q i c g
    rw [hbt]
    exact ht ⟨c,hc,rfl⟩
  · exact pr.mono
  · rintro i hi g ⟨f,p⟩ hp k ⟨j,hj,rfl⟩
    have hi' := mem_interior.mp hi
    obtain ⟨hf,hs⟩ := (T.all_weights i hi' f p).mp hp.1.1
    rw [T.weights i hi' f hf p] at hj
    apply pr.jump
    change g (G.next i (f,p) j) + T.step * T.margin ≤ G.trial Q i (f,p) g
    rw [T.vertices i hi' f hf p, T.trial_eq hi' hf p g]
    refine bucketGap (d := fun j => g (G.next i (f,0) j)) (T.subadd i hi') (Q.hom _ (G.mem hi')) T.step_pos
      (T.scale_ge i hi' f hf) T.margin_pos.le (T.certificate i hi' f hf) hs ?_
      j (lt_of_le_of_ne (hs.1 j) (Ne.symm hj))
    intro q hq _
    have hq' : (march G Q rank).Enabled ∅ i (f,q) :=
      ⟨(T.all_weights i hi' f q).mpr ⟨hf,hq⟩, fun _ _ => Finset.not_mem_empty _⟩
    have hmin : G.trial Q i (f,p) g ≤ G.trial Q i (f,q) g := hp.2 (f,q) hq'
    rwa [T.trial_eq hi' hf p g, T.trial_eq hi' hf q g] at hmin

omit [LinearOrder R] in
theorem solves_iff (u : I → ℝ) :
    (march G Q rank).Solves (march G Q rank).interior 0 u ↔ G.Solves Q u := by
  constructor
  · intro sol
    constructor
    · intro i hi
      exact sol.1 i (fun h => hi (mem_interior.mp h))
    · intro i hi a ha
      obtain ⟨b,hb,he⟩ := sol.2 i (mem_interior.mpr hi)
      rw [← he]
      exact hb.2 a ⟨ha,fun _ _ => Finset.not_mem_empty _⟩
    · intro i hi
      obtain ⟨b,hb,he⟩ := sol.2 i (mem_interior.mpr hi)
      exact ⟨b,hb.1.1,he.symm⟩
  · intro sol
    refine ⟨fun i hi => sol.terminal i (fun h => hi (mem_interior.mpr h)), ?_⟩
    intro i hi
    have hact := mem_interior.mp hi
    obtain ⟨a,ha,he⟩ := sol.attains i hact
    refine ⟨a,⟨⟨ha,fun _ _ => Finset.not_mem_empty _⟩,?_⟩,he.symm⟩
    intro b hb
    exact le_trans he.symm.le (sol.sub i hact b hb.1)

variable [DecidableEq I]

/-- Existence and uniqueness of the discrete 3D Finsler solution, including
all edge, vertex and terminal cases. For `rank = id` this is ordinary fast
marching. For floor priorities this proves exact buckets. -/
theorem solve (pr : Priority (T.step * T.margin) rank) :
    let P := march G Q rank
    ∃ L u, P.Run P.interior 0 L u ∧ L.Nodup ∧ L.toFinset = P.interior ∧
      L.length = P.interior.card ∧
      L.Pairwise (fun i j => rank (u i) ≤ rank (u j)) ∧ G.Solves Q u ∧
      (∀ v, G.Solves Q v ↔ v = u) ∧
      (∀ L' v, P.Run P.interior 0 L' v → v = u) := by
  obtain ⟨L,u,run,nd,eq,len,ordered,sol,same⟩ := Problem.single_pass (T.valid pr) 0
  have hsol : ∀ v, G.Solves Q v ↔ v = u :=
    fun v => (solves_iff (rank := rank) v).symm.trans (sol v)
  exact ⟨L,u,run,nd,eq,len,ordered,(hsol u).mpr rfl,hsol,same⟩

theorem solve_buckets :
    let P := march G Q (bucket (T.step * T.margin))
    ∃ L u, P.Run P.interior 0 L u ∧ L.Nodup ∧ L.toFinset = P.interior ∧
      L.length = P.interior.card ∧ G.Solves Q u ∧ (∀ v, G.Solves Q v ↔ v = u) := by
  obtain ⟨L,u,r,nd,eq,len,_,s,uniq,_⟩ := T.solve (bucket_priority T.gap_pos)
  exact ⟨L,u,r,nd,eq,len,s,uniq⟩

end Triangles
end Finsler.Regular
end
