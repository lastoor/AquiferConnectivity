import ConicImprove.WindCriticalBox
import ConicImprove.WindEnvelopePass

/-!
# Critical wind: a separable finite solver linked to the continuum

A pair of exact-real lower-envelope passes gives the same result as
the full rectangular quadratic minimum. The clock sums stack inspections
for **shared** line tables, not the bit cost of transcendental functions,
linked-list lookup cost, or runtime of a floating-point implementation.
The terminal slice is copied. For J nonterminal slices over P sites,
the exact instrumented schedule has at most 6JP stack inspections.
-/

noncomputable section
namespace Conic.Wind.Critical

variable {m : Mesh} {s T G : ℝ} {g : E → ℝ} {lo hi i : I}

def curvature (m : Mesh) (s T : ℝ) := (m.h/2)^2/(2*duration s T)
def data (m : Mesh) (g : E → ℝ) : Envelope.Matrix := fun u v => g (site m (u,v))

def edt (m : Mesh) (s T : ℝ) (g : E → ℝ) (lo hi i : I) :=
  if s = T then g (site m i)
  else base s T + Envelope.twoPass (curvature m s T)
    (Finset.Icc lo.1 hi.1) (Finset.Icc lo.2 hi.2) (data m g) i.1 i.2

def clock (m : Mesh) (s T : ℝ) (g : E → ℝ) (lo hi : I) :=
  if s = T then 0
  else Envelope.inspections (curvature m s T)
    (Finset.Icc lo.1 hi.1) (Finset.Icc lo.2 hi.2) (data m g)

theorem clock_bound (m : Mesh) (s T : ℝ) (g : E → ℝ) (lo hi : I) :
    clock m s T g lo hi ≤ 6*(box lo hi).card := by
  unfold clock
  split
  · exact Nat.zero_le _
  · rw [box,Finset.card_product,← Nat.mul_assoc]
    exact Envelope.inspections_le .. 

theorem candidate_eq (m : Mesh) (s T : ℝ) (g : E → ℝ) (i j : I) :
    kernel s T (site m i) (site m j) + g (site m j) =
      base s T + Envelope.candidate (curvature m s T) (data m g) i.1 i.2 j.1 j.2 := by
  rw [kernel,PiLp.norm_sq_eq_of_L2,Fin.sum_univ_two]
  simp only [PiLp.sub_apply,site_fst,site_snd,Real.norm_eq_abs,sq_abs,
    Envelope.candidate,curvature,data]
  ring

theorem edt_table (hs : 0 ≤ s) (hst : s < T) (m : Mesh) (g : E → ℝ)
    (hi' : i ∈ box lo hi) :
    edt m s T g lo hi i = transform m s T (site m i) g (box lo hi) ⟨i,hi'⟩ := by
  have hd := duration_pos hs hst
  have hh := m.mesh_pos
  have hc : 0 < curvature m s T := by unfold curvature; positivity
  obtain ⟨hx,hy⟩ := Finset.mem_product.mp hi'
  rw [edt, if_neg hst.ne, transform]
  apply le_antisymm
  · apply Finset.le_inf'
    intro j hj
    obtain ⟨hu,hv⟩ := Finset.mem_product.mp hj
    rw [candidate_eq]
    exact add_le_add le_rfl (Envelope.twoPass_le hc hx hy (data m g) hu hv)
  · obtain ⟨u,hu,v,hv,he⟩ := Envelope.twoPass_attained hc hx hy (data m g)
    have hj : (u,v) ∈ box lo hi := Finset.mem_product.mpr ⟨hu,hv⟩
    apply (Finset.inf'_le _ hj).trans
    rw [candidate_eq,he]

/-- Exact-real computed result on a finite box, at every requested point
including the physical terminal slice. A clippable terminal fee cannot
benefit from leaving the window. -/
theorem edt_error (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G) (hg : Terminal G g)
    (hi' : i ∈ box lo hi) (hclip : Clippable m lo hi g) :
    let gap := edt m s T g lo hi i - law.value id g admissible s T (site m i)
    0 ≤ gap ∧ gap ≤ (2 + Real.sqrt 2)/4 * G * (m.h/2) := by
  rcases hst.eq_or_lt with he|hl
  · subst T
    have := m.mesh_pos
    simp only [edt, if_true, at_terminal hs, sub_self]
    exact ⟨le_rfl,by positivity⟩
  · rw [edt_table hs hl m g hi']
    exact box_error hs hl hG hg hi' hclip

/-- Arbitrary Lipschitz terminal fee with a specified dependency halo.
This alternative imposes no clipping property. -/
theorem edt_halo_error (hs : 0 ≤ s) (hst : s < T) (hG : 0 ≤ G) (hg : Terminal G g)
    (hi' : i ∈ box lo hi) (pad : ∀ j,
      site m lo j + (duration s T*G + m.h/2) ≤ site m i j ∧
      site m i j + (duration s T*G + m.h/2) ≤ site m hi j) :
    let gap := edt m s T g lo hi i - law.value id g admissible s T (site m i)
    0 ≤ gap ∧ gap ≤ allowance m G := by
  rw [edt_table hs hst m g hi']
  exact halo_error hs hst hG hg hi' pad

/-- Independent nonterminal layers; no uniform longitudinal spacing
or inter-layer propagation is required. -/
theorem edt_slices (m : Mesh) (T : ℝ) (g : E → ℝ) (lo hi : I)
    (J : ℕ) (times : Fin J → ℝ) :
    (∑ j, clock m (times j) T g lo hi) ≤ 6*J*(box lo hi).card := by
  apply (Finset.sum_le_sum (fun j _ => clock_bound m (times j) T g lo hi)).trans
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  exact le_of_eq (by ring)

end Conic.Wind.Critical
