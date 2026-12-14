import RegularImprove.ScopeEstimate

/-!
# Adaptive 3D marching with prescribed, compatible nonconstant exit fees

The terminal extension is sampled on the actual exterior halo. The
interior equation still uses the *original* gauge and uncorrected update.
No differentiability of the fee, trace viscosity hypotheses or discrete
solution are supplied. All error and work statements refer to one run.
-/

noncomputable section
namespace Finsler.Regular.Dirichlet
open Finsler.RegularError Triangles
open scoped InnerProductSpace

variable {D : Domain} {I J : Type*} [Fintype I] {G : Grid D I (FaceAction J)}
    {Q : Gauge D}

def labels (G : Grid D I (FaceAction J)) (g : Payoff Q) (i : I) := g.fee (G.pos i)

theorem solves_iff {R : Type*} {rank : ℝ → R} {g : Payoff Q} {U : I → ℝ} :
    (march G Q rank).Solves (march G Q rank).interior (labels G g) U ↔ Solves G g U := by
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

def slots (T : Triangles G Q) (g : Payoff Q) :=
  bins (T.step*T.margin) (g.cap + g.K*D.r + g.C*G.δ)

variable [DecidableEq I]

structure Result (T : Triangles G Q) (g : Payoff Q) (c : ℕ)
    (L : List I) (U : I → ℝ) : Prop where
  execution : let P := march G Q (bucket (T.step*T.margin))
              P.Run P.interior (labels G g) L U
  unique_run : let P := march G Q (bucket (T.step*T.margin))
               ∀ L' V, P.Run P.interior (labels G g) L' V → V = U
  write_once : let P := march G Q (bucket (T.step*T.margin))
               L.Nodup ∧ L.toFinset = P.interior ∧ L.length = P.interior.card
  ordered : L.Pairwise (fun i j =>
    bucket (T.step*T.margin) (U i) ≤ bucket (T.step*T.margin) (U j))
  solves : Solves G g U
  unique : ∀ V, Solves G g V ↔ V = U
  bucket_range : ∀ i, 0 ≤ bucket (T.step*T.margin) (U i) ∧
    bucket (T.step*T.margin) (U i) < (slots T g : ℤ)
  work : let W := (march G Q (bucket (T.step*T.margin))).interior
         W.card ≤ T.work W L c (slots T g) ∧
         T.work W L c (slots T g) ≤ W.card + 4 * T.faceCount W * (1+c) + slots T g
  accuracy : ∀ ε : ℝ, 0 < ε → ∀ i, G.active i →
    |U i - g.pathValue (G.pos i)| ≤ g.C * G.δ +
      (g.K ^ 2 / 2 + g.p * Q.m + Q.L * Q.M * (g.cap + g.K * D.r) / Q.m) * ε +
      (Real.sqrt 3 * (g.cap + g.K * D.r) / (2 * Q.m)) * G.δ / ε
  opt : ∀ i, G.active i →
    |U i - g.pathValue (G.pos i)| ≤ g.C * G.δ + 2 * Real.sqrt
      ((g.K ^ 2 / 2 + g.p * Q.m + Q.L * Q.M * (g.cap + g.K * D.r) / Q.m) *
       (Real.sqrt 3 * (g.cap + g.K * D.r) / (2 * Q.m) * G.δ))

theorem solve (T : Triangles G Q) (g : Payoff Q) (hs : Q.Subadditive) (c : ℕ) :
    ∃ L U, Result T g c L U := by
  let rank := bucket (T.step*T.margin)
  obtain ⟨L,U,run,nd,all,len,ord,sol,un⟩ :=
    Problem.single_pass (T.valid (bucket_priority T.gap_pos)) (labels G g)
  have uniq (v : I → ℝ) : Solves G g v ↔ v = U :=
    (solves_iff (rank := rank)).symm.trans (sol v)
  have s := (uniq U).mpr rfl
  refine ⟨L,U,run,un,⟨nd,all,len⟩,ord,s,uniq,?_,T.work_bounds run c _,
    fun _ he => estimate s hs he, optimized s hs⟩
  intro i
  apply bins_exact T.gap_pos (s.nonneg i)
  by_cases hi : G.active i
  · exact s.uniform i hi
  · rw [s.terminal i hi]
    exact ((g.bounded _).trans (le_add_of_nonneg_right (mul_nonneg g.kpos.le D.radius_nonneg))).trans
      (le_add_of_nonneg_right (mul_nonneg g.cpos.le G.radius_pos.le))

/-- Every interior lattice site, actual piecewise-C¹ path infimum,
and the complete 3D adaptive one-pass complexity bound on the same run. -/
theorem adaptive_3d (H : Data) (g : Payoff H.gauge) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B : AdaptiveGrid := ⟨H,h,hh⟩
    ∃ L U, Result B.fan g c L U ∧
      (B.fan.faceCount B.interior : ℝ) ≤
        B.interior.card * (665856 * (H.M/H.m)) ∧
      ∀ x : Index3, B.baseGrid.point x ∈ H.Ω → ∃ i : B.Site, i.index = x ∧
        |U i - g.pathValue (B.baseGrid.point x)| ≤ g.C * B.radius + 2 * Real.sqrt
          ((g.K ^ 2 / 2 + g.p * H.m + H.L * H.M * (g.cap + g.K * inradius H.Ω) / H.m) *
           (Real.sqrt 3 * (g.cap + g.K * inradius H.Ω) / (2 * H.m) * B.radius)) := by
  let B : AdaptiveGrid := ⟨H,h,hh⟩
  obtain ⟨L,U,r⟩ := solve B.fan g H.subadditive c
  refine ⟨L,U,r,B.count _,?_⟩
  intro x hx
  obtain ⟨i,hi,he⟩ := B.all_interior x hx
  exact ⟨i,he,by rw [← he]; exact r.opt i hi⟩

/-- A nonconstant example: a capped distance fee to a specified target,
with the maximum compatible Lipschitz constant. -/
def distanceFee (H : Data) (target : E) {cap : ℝ} (hc : 0 ≤ cap) : Payoff H.gauge where
  fee x := min cap (H.m * ‖x-target‖)
  p := H.m
  cap := cap
  pnn := H.mpos.le
  compatible := le_rfl
  order := H.order
  nonneg x := le_min hc (mul_nonneg H.mpos.le (norm_nonneg _))
  bounded _ := min_le_left _ _
  lip := by
    have aux (x y : E) : min cap (H.m * ‖x-target‖) - min cap (H.m * ‖y-target‖) ≤
        H.m * ‖x-y‖ := by
      have h := mul_le_mul_of_nonneg_left (norm_sub_le_norm_sub_add_norm_sub x y target)
        H.mpos.le
      have hxy := mul_nonneg H.mpos.le (norm_nonneg (x-y))
      apply sub_le_iff_le_add.mpr
      rw [min_def cap (H.m * ‖y-target‖)]
      split
      · exact (min_le_left _ _).trans (le_add_of_nonneg_left hxy)
      · linarith only [h, min_le_right cap (H.m*‖x-target‖)]
    intro x y
    have h := aux y x
    rw [norm_sub_rev y x] at h
    exact abs_le.mpr ⟨by linarith only [h],aux x y⟩

end Finsler.Regular.Dirichlet
end
