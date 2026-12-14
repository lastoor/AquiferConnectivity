import RegularImprove.SharpCandidate
import RegularImprove.SharpMain

/-!
# A common budget for the dyadic and shell constructions

Choose the family by comparing proved bounds, *not* by constructing both.
The count is a bound on retained records even when multiple records represent
the same geometry. The smaller linear and quadratic bounds are from one
dyadic fallback; no hull or shell construction is used in that branch.
-/
noncomputable section
namespace Finsler.Regular.Hybrid
open Finsler.Geometry Finsler.Geometry.Cube Finsler.Geometry.Cube.Adaptive
open Finsler.StencilCount
open scoped Classical InnerProductSpace
variable {N J : ℕ} {F : E → ℝ} {m M : ℝ}

def dyadic (κ : ℝ) : ℝ := min (41616*κ) (576*κ^2)
def shell (κ : ℝ) : ℝ := Snap.shellFactor * Real.sqrt κ
def moderate (κ : ℝ) : Prop := dyadic κ ≤ shell κ
def budget (κ : ℝ) : ℝ := min (dyadic κ) (shell κ)

/-- A dyadic face is a special case of the more general three-corner record. -/
def embed (f : Record) : Snap.Record :=
  fun k => ⟨2^f.1,by positivity,f.2,k⟩

def dyadicFaces (F : E → ℝ) (m M : ℝ) (J : ℕ) :=
  (candidates F m M J).image embed

theorem dyadic_count (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (hupper : (2:ℝ)^J ≤ 3*(M/m)) :
    ((dyadicFaces F m M J).card : ℝ) ≤ dyadic (M/m) := by
  have him : (dyadicFaces F m M J).card ≤ (candidates F m M J).card := Finset.card_image_le
  apply le_trans (Nat.cast_le.mpr him)
  refine le_min ?_ ?_
  · have hc : ((candidates F m M J).card : ℝ) ≤ 13872 * (2:ℝ)^J := by
      exact_mod_cast candidate_count G hJ
    linarith only [hc,hupper]
  · have hc : ((candidates F m M J).card : ℝ) ≤ 64 * ((2:ℝ)^J)^2 := by
      exact_mod_cast candidate_size F m M J
    linarith only [hc,pow_le_pow_left₀ (by positivity) hupper 2]

theorem dyadic_radius (F : E → ℝ) (hupper : (2:ℝ)^J ≤ 3*(M/m)) :
    ∀ f ∈ dyadicFaces F m M J, ∀ k,
      ‖Snap.vertex f k‖ ≤ 3 * Real.sqrt 3 * (M/m) := by
  intro f hf k
  obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hf
  change ‖vertex a k‖ ≤ _
  linarith only [candidate_radius ha k,mul_le_mul_of_nonneg_left hupper (Real.sqrt_nonneg 3)]

theorem dyadic_cost (G : GaugeBounds F m M) (J : ℕ) :
    ∀ f ∈ dyadicFaces F m M J, ∀ k, F (Snap.vertex f k) ≤ 6 * M := by
  intro f hf k
  obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hf
  exact candidate_cost G ha k

theorem dyadic_certificate (G : GaugeBounds F m M) (hJ : 3*M/2 ≤ m*2^J)
    (hupper : (2:ℝ)^J ≤ 3*(M/m)) (ok : moderate (M/m)) :
    Snap.Certified F m M (dyadicFaces F m M J) := by
  have hm := G.positive
  have hM := G.upper_pos
  have hmargin : ∀ f ∈ dyadicFaces F m M J, ChartMargin F (Snap.proj f) (m/32) := by
    intro f hf
    obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hf
    exact candidate_margin G ha
  have hlarge : (dyadicFaces F m M J).card ≤ (1865493510 : ℝ) * Real.sqrt (M/m) :=
    ((dyadic_count G hJ hupper).trans ok).trans
      (mul_le_mul_of_nonneg_right Snap.shellFactor_le (Real.sqrt_nonneg _))
  refine ⟨hlarge,fun f _ => Snap.repRay_spec f,
    fun f _ => Snap.repRay_primitive f,?_,?_,?_,?_,?_,hmargin,?_⟩
  · intro f hf k
    exact (dyadic_radius F hupper f hf k).trans
      (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right (by norm_num : (3:ℝ) ≤ 17) (Real.sqrt_nonneg _))
        (by positivity))
  · intro f hf k
    exact (dyadic_cost G J f hf k).trans (mul_le_mul_of_nonneg_right (by norm_num) hM.le)
  · intro i b
    obtain ⟨a,ha,k,hk⟩ := candidate_axes F hJ i b
    exact ⟨embed a,Finset.mem_image_of_mem _ ha,k,hk⟩
  · intro f hf h hh
    obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hf
    exact chart_bound a hh
  · intro h hh d hd
    obtain ⟨a,ha,p,t,hp,ht,he⟩ := candidate_cover F hJ hh d hd
    exact ⟨embed a,Finset.mem_image_of_mem _ ha,p,t,hp,ht,he⟩
  · intro f hf h hh d p hp hmin
    exact bucketGap G.sub G.hom hh (Snap.repScale_ge f) (div_nonneg hm.le (by norm_num))
      (hmargin f hf) hp hmin

structure Improved (F : E → ℝ) (m M : ℝ) (T : Finset Snap.Record) : Prop where
  cert : Snap.Certified F m M T
  count : (T.card : ℝ) ≤ budget (M/m)
  cubic : moderate (M/m) → ∀ f ∈ T, ∃ a, embed a = f
  radius : moderate (M/m) → ∀ f ∈ T, ∀ k, ‖Snap.vertex f k‖ ≤ 3 * Real.sqrt 3 * (M/m)
  cost : moderate (M/m) → ∀ f ∈ T, ∀ k, F (Snap.vertex f k) ≤ 6 * M

/-- Existence only, not a machine implementation or a construction-time bound. -/
theorem improved_stencil (G : GaugeBounds F m M) :
    ∃ T, Improved F m M T := by
  by_cases ok : moderate (M/m)
  · obtain ⟨J,hJ,hup⟩ := depth G
    refine ⟨dyadicFaces F m M J,dyadic_certificate G hJ hup ok,?_,?_,
      fun _ => dyadic_radius F hup,fun _ => dyadic_cost G J⟩
    · rw [budget,min_eq_left ok]
      exact dyadic_count G hJ hup
    · intro _ f hf
      obtain ⟨a,_,he⟩ := Finset.mem_image.mp hf
      exact ⟨a,he⟩
  · obtain ⟨T,hT,hbound⟩ := Snap.compact_stencil G
    refine ⟨T,hT,?_,fun h => (ok h).elim,fun h => (ok h).elim,fun h => (ok h).elim⟩
    rw [budget,min_eq_right (le_of_not_ge ok)]
    exact hbound

end Finsler.Regular.Hybrid
end
