import ConicImprove.BoundaryGrid

/-!
# Finite first-hit certificate against the continuous conic flight value

This connects the squared-distance comparison to an error against the
infimum over all admissible finite-cost curves and all endpoints in the
rectangle. It does not require an interior margin or assume the continuum
infimum is attained. The two sources of error here are shifted-time spacing
and terminal grid spacing; the two longitudinal statistics are exact.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned.Ball
open Set

variable {c h l r b δ K Smax : ℝ} {x z w lo hi : Y} {G : Y → ℝ} {a : ℝ → ℝ}

theorem grid_finite (hh : 0 < h) (lo hi x : Y) : (grid lo hi x h).Finite := by
  let ranges := fun i => Icc ⌈(lo i-x i)/h⌉ ⌊(hi i-x i)/h⌋
  let put := fun j : Fin 2 → ℤ =>
    (show Y from (WithLp.equiv 2 _).symm (fun i => x i + (j i:ℝ)*h))
  have hf : {j : Fin 2 → ℤ | ∀ i, j i ∈ ranges i}.Finite :=
    Set.Finite.pi' (t:=ranges) (fun _ => Set.finite_Icc _ _)
  apply (hf.image put).subset
  rintro z ⟨hz,hg⟩
  choose j hj using hg
  refine ⟨j,?_,?_⟩
  · intro i
    unfold ranges
    rw [mem_Icc,Int.ceil_le,Int.le_floor,div_le_iff₀ hh,le_div_iff₀ hh,← hj]
    exact ⟨sub_le_sub_right (hz i).1 _, sub_le_sub_right (hz i).2 _⟩
  · apply PiLp.ext
    intro i
    change x i + (j i:ℝ)*h = z i
    rw [← hj,add_sub_cancel]

/-- A set, rather than an asserted optimal trajectory. -/
def costs (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) (D : Set Y) (x : Y) (G : Y → ℝ) : Set ℝ :=
  {u | ∃ z T, Flight true c a l r D x z T ∧ u = T+G z}

def Certified (c : ℝ) (a : ℝ → ℝ) (l r : ℝ) (D : Set Y) (x w : Y) (G : Y → ℝ) (ε : ℝ) :=
  let t := time c a l r (w-x)
  let m := sInf (costs c a l r D x G)
  Flight true c a l r D x w t ∧ m ≤ t+G w ∧ t+G w ≤ m + ε

theorem certificate {t : ℝ} (H : Medium c a l r) (hc : 0 < c)
    (hh : 0 < h) (hK : 0 ≤ K) (hx : x ∈ rect lo hi)
    (hG : ∀ u ∈ rect lo hi, ∀ v ∈ rect lo hi, |G u - G v| ≤ K * ‖u-v‖)
    (hbefore : ¬Hit c (width a l r) (grid lo hi x h) x G (t-δ))
    (hw : w ∈ grid lo hi x h) (hit : score c (w-x) (G w) t < width a l r ^ 2) :
    Certified c a l r (rect lo hi) x w G (δ + Real.sqrt 2 * K * h) := by
  obtain ⟨hr,hu⟩ := witness hc H.width_pos hbefore hit
  have hp : Flight true c a l r (rect lo hi) x w (time c a l r (w-x)) :=
    attain H (rect_convex _ _) hx hw.1 ⟨hr.le,fun _ => hr⟩
  let q := time c a l r (w-x) + G w
  let ε := δ + Real.sqrt 2 * K * h
  have hw' : q ∈ costs c a l r (rect lo hi) x G := ⟨w,_,hp,rfl⟩
  have hl : ∀ u ∈ costs c a l r (rect lo hi) x G, q-ε ≤ u := by
    rintro _ ⟨z,T,hz,rfl⟩
    have hz' : z ∈ rect lo hi := by
      obtain ⟨v,_,_,hd,he,_⟩ := hz
      have hs := hd r ⟨H.forward.le,le_rfl⟩
      rwa [he,add_sub_cancel] at hs
    obtain ⟨hd,hT⟩ := hz.lower H
    obtain ⟨hs,hq⟩ := snap_feasible hh hc H.width_pos (hd.2 rfl)
    have hg := snap_grid hh hx hz'
    have hi := hu _ hg hs
    have hf := (le_abs_self _).trans ((hG _ hg.1 _ hz').trans
      (mul_le_mul_of_nonneg_left (snap_bounds hh x z).2 hK))
    unfold q ε time
    unfold time at hT
    linarith only [hi,hf,hT,hq]
  refine ⟨hp,csInf_le ⟨q-ε,fun _ h' => hl _ h'⟩ hw',?_⟩
  exact sub_le_iff_le_add.mp (le_csInf ⟨_,hw'⟩ hl)

/-- End-to-end mathematical certificate. It suffices to cover the
source payoff with the last shifted-time level. Any witness at the
first hit is admissible and within δ+√2Kh of the true integral value. -/
theorem finite_transform {n : ℕ} (H : Medium c a l r) (hc : 0 < c)
    (hh : 0 < h) (hδ : 0 < δ) (hK : 0 ≤ K) (hx : x ∈ rect lo hi)
    (hG : ∀ u ∈ rect lo hi, ∀ v ∈ rect lo hi, |G u - G v| ≤ K * ‖u-v‖)
    (hmax : width a l r ≤ Smax) (hb : ∀ z ∈ grid lo hi x h, b ≤ G z)
    (ht : G x ≤ b-Smax/c + (n:ℝ)*δ) :
    (grid lo hi x h).Finite ∧
    ∃ j : ℕ, j < n ∧
      (let t := b-Smax/c + (j:ℝ)*δ + δ
       (∀ u ≤ t-δ, ¬Hit c (width a l r) (grid lo hi x h) x G u) ∧
       t-δ < t ∧
       Hit c (width a l r) (grid lo hi x h) x G t ∧
       ∀ w ∈ grid lo hi x h, score c (w-x) (G w) t < width a l r ^ 2 →
         Certified c a l r (rect lo hi) x w G (δ + Real.sqrt 2 * K * h)) := by
  obtain ⟨j,hj,h0,h1⟩ := first_hit hc H.width_pos hmax hb (source_grid hx h) ht
  refine ⟨grid_finite hh _ _ _,j,hj,?_⟩
  dsimp only
  have hu : ¬Hit c (width a l r) (grid lo hi x h) x G
      (b-Smax/c + (j:ℝ)*δ + δ - δ) := by rwa [add_sub_cancel_right]
  refine ⟨?_,sub_lt_self _ hδ,h1,fun _ hw hit => certificate H hc hh hK hx hG hu hw hit⟩
  rintro u hle ⟨z,hz,hit⟩
  exact hu ⟨z,hz,score_mono hc H.width_pos hle hit⟩

end ConicImprove.Boundary.Aligned.Ball
