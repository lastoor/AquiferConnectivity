import Geometry.Triangles

/-! # Primitive integer representatives, radius and the six unit axes -/
namespace Finsler.Geometry.Cube
noncomputable section
open scoped Classical
variable {N : ℕ}

def LatticeScale (x : E) (n : ℕ) : Prop :=
  0 < n ∧ ∀ k, ∃ v : ℤ, (v : ℝ) = ((n : ℝ) • x) k

lemma coord_integer (hN : 0 < N) (l : Fin (2*N)) {u : ℝ} (hu : u = 0 ∨ u = 1) :
    ∃ v : ℤ, (v : ℝ) = (N : ℝ) * coord l u := by
  have hn : (N:ℝ) ≠ 0 := by positivity
  rcases hu with rfl|rfl
  · refine ⟨(l.val:ℤ) - N, ?_⟩
    unfold coord
    push_cast
    field_simp
  · refine ⟨(l.val:ℤ) + 1 - N, ?_⟩
    unfold coord
    push_cast
    field_simp

lemma point_integer (hN : 0 < N) (f : Face N) (j : Fin 3) :
    LatticeScale (point f j) N := by
  refine ⟨hN, fun k => ?_⟩
  obtain ⟨r,rfl⟩ := (Equiv.swap 0 f.1).surjective k
  obtain ⟨hu,hv⟩ := corner_binary f.2.2.2.2 j
  rw [PiLp.smul_apply, smul_eq_mul, point, chart_apply]
  fin_cases r
  · refine ⟨if f.2.1 then (N:ℤ) else -(N:ℤ), ?_⟩
    simp [sign, mul_ite]
  · exact coord_integer hN f.2.2.1 hu
  · exact coord_integer hN f.2.2.2.1 hv

/-- A canonical choice: the least positive integral multiple lying on the lattice.
Because each cube point has a component ±1, this gives a primitive ray. -/
def scaleNat (hN : 0 < N) (f : Face N) (j : Fin 3) : ℕ :=
  Nat.find (show ∃ n, LatticeScale (point f j) n from ⟨N, point_integer hN f j⟩)

theorem scaleNat_spec (hN : 0 < N) (f : Face N) (j : Fin 3) :
    LatticeScale (point f j) (scaleNat hN f j) := Nat.find_spec _

theorem scaleNat_min (hN : 0 < N) (f : Face N) (j : Fin 3) (n : ℕ)
    (hn : LatticeScale (point f j) n) : scaleNat hN f j ≤ n := Nat.find_min' _ hn

def scale (hN : 0 < N) (f : Face N) (j : Fin 3) : ℝ := scaleNat hN f j
theorem scale_bounds (hN : 0 < N) (f : Face N) (j : Fin 3) :
    1 ≤ scale hN f j ∧ scale hN f j ≤ N := by
  unfold scale
  exact ⟨by exact_mod_cast (scaleNat_spec hN f j).1,
         by exact_mod_cast scaleNat_min hN f j N (point_integer hN f j)⟩

def ray (hN : 0 < N) (f : Face N) (j k : Fin 3) : ℤ :=
  Classical.choose ((scaleNat_spec hN f j).2 k)
theorem ray_eq (hN : 0 < N) (f : Face N) (j k : Fin 3) :
    (ray hN f j k : ℝ) = (scale hN f j • point f j) k :=
  Classical.choose_spec ((scaleNat_spec hN f j).2 k)

/-- If two charts or cells give the same projected point, they produce the
same integer representative. -/
theorem ray_consistent (hN : 0 < N) (f g : Face N) (j k : Fin 3)
    (he : point f j = point g k) : ray hN f j = ray hN g k := by
  have hscale : scaleNat hN f j = scaleNat hN g k := le_antisymm
    (scaleNat_min _ _ _ _ (he.symm ▸ scaleNat_spec hN g k))
    (scaleNat_min _ _ _ _ (he ▸ scaleNat_spec hN f j))
  funext i
  apply Int.cast_injective (α := ℝ)
  rw [ray_eq,ray_eq,he,scale,scale,hscale]

theorem ray_normal (hN : 0 < N) (f : Face N) (j : Fin 3) :
    ray hN f j f.1 = if f.2.1 then (scaleNat hN f j : ℤ) else -(scaleNat hN f j : ℤ) := by
  apply Int.cast_injective (α := ℝ)
  rw [ray_eq, PiLp.smul_apply, smul_eq_mul, point]
  simp [scale, chart, sign, mul_ite]

/-- The integer rays have no common positive divisor greater than 1. -/
theorem primitive (hN : 0 < N) (f : Face N) (j : Fin 3) (d : ℕ)
    (hdiv : ∀ k, (d:ℤ) ∣ ray hN f j k) : d = 1 := by
  have hd' := hdiv f.1
  rw [ray_normal] at hd'
  have hd : d ∣ scaleNat hN f j := by
    apply Int.natCast_dvd_natCast.mp
    split at hd'
    · exact hd'
    · exact Int.dvd_neg.mp hd'
  obtain ⟨t,he⟩ := hd
  have hn : 0 < d * t := he ▸ (scaleNat_spec hN f j).1
  have hpos : 0 < d := Nat.pos_of_ne_zero (by intro h; simp [h] at hn)
  have ht : 0 < t := Nat.pos_of_ne_zero (by intro h; simp [h] at hn)
  have hq : LatticeScale (point f j) t := by
    refine ⟨ht, fun k => ?_⟩
    obtain ⟨v,hv⟩ := hdiv k
    refine ⟨v,?_⟩
    have he' := ray_eq hN f j k
    rw [hv, Int.cast_mul, Int.cast_natCast, PiLp.smul_apply, smul_eq_mul, scale, he,
        Nat.cast_mul, mul_assoc] at he'
    rw [PiLp.smul_apply, smul_eq_mul]
    exact mul_left_cancel₀ (by positivity : (d:ℝ) ≠ 0) he'
  have hm := scaleNat_min hN f j t hq
  rw [he] at hm
  by_contra hdne
  have htwo : 2 ≤ d := by omega
  have hh := Nat.mul_le_mul_right t htwo
  omega

theorem radius (hN : 0 < N) (f : Face N) (j : Fin 3) :
    ‖scale hN f j • point f j‖ ≤ Real.sqrt 3 * N := by
  have hs := scale_bounds hN f j
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (le_trans zero_le_one hs.1), mul_comm]
  exact mul_le_mul (point_norm hN f j) hs.2 (le_trans zero_le_one hs.1) (Real.sqrt_nonneg _)

theorem axis (hN : 0 < N) (i : Fin 3) (b : Bool) :
    ∃ (f : Face N) (j : Fin 3), ∀ k, ray hN f j k =
      if k = i then (if b then 1 else -1) else 0 := by
  let l : Fin (2*N) := ⟨N, by omega⟩
  let f : Face N := (i,b,l,l,false)
  have hn : (N:ℝ) ≠ 0 := by positivity
  have he : point f 0 = normal i b := by
    apply swap_ext i
    intro k
    change (chart i b (coord l 0) (coord l 0)) (Equiv.swap 0 i k) = normal i b (Equiv.swap 0 i k)
    have hz : coord l 0 = 0 := by simp [coord,l,hn]
    rw [hz, chart_apply, normal, EuclideanSpace.single_apply]
    have heq : Equiv.swap 0 i k = i ↔ k = 0 := by
      constructor
      · intro hk
        exact (Equiv.swap 0 i).injective (hk.trans (Equiv.swap_apply_left _ _).symm)
      · rintro rfl; exact Equiv.swap_apply_left _ _
    rw [if_congr heq rfl rfl]
    fin_cases k <;> simp
  let val := fun k : Fin 3 => if k = i then (if b then (1:ℤ) else -1) else 0
  have hv : ∀ k, (val k : ℝ) = ((1:ℝ) • point f 0) k := by
    intro k
    simp [val, he, normal, sign]
  have hunit : LatticeScale (point f 0) 1 :=
    ⟨Nat.zero_lt_one, fun k => ⟨val k, by rw [Nat.cast_one]; exact hv k⟩⟩
  have hs : scaleNat hN f 0 = 1 := le_antisymm (scaleNat_min hN f 0 1 hunit)
    (scaleNat_spec hN f 0).1
  refine ⟨f,0,fun k => ?_⟩
  change ray hN f 0 k = val k
  apply Int.cast_injective (α := ℝ)
  rw [ray_eq, scale, hs, Nat.cast_one]
  exact (hv k).symm

end
end Finsler.Geometry.Cube
