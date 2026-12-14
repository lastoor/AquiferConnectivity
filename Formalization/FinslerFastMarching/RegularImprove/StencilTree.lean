import RegularImprove.StencilBase

/-! # Balanced dyadic sector count

The old bounds on a level give min(2^j, 12544/(d 2^j)). Split at
112/√d rather than 1/√d, and charge only one additional leaf per
actual split. A narrower forced angular width costs nothing at these
scales: the level estimate still holds up to d=1/3. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry
open scoped Classical
noncomputable section

theorem balance {X : ℝ} (hx : 1 ≤ X) (f : ℕ → ℝ)
    (hn : ∀ j, 0 ≤ f j) (ha : ∀ j, f j ≤ 2^j) (hb : ∀ j, f j ≤ X^2 / 2^j)
    (n : ℕ) : 1 + (∑ j ∈ Finset.range n, f j) ≤ 3 * X := by
  obtain ⟨k, h1, h2⟩ := exists_nat_pow_near hx (by norm_num : (1:ℝ) < 2)
  let K := k+1
  let R := (2:ℝ)^K
  have hr : 0 < R := by unfold R; positivity
  have hk : R ≤ 2*X := by unfold R K; rw [pow_succ]; linarith
  have hlo : X ≤ R := h2.le
  have hfront : 1 + (∑ j ∈ Finset.range K, f j) ≤ R := by
    unfold R
    linarith only [geom_sum_mul (2:ℝ) K, Finset.sum_le_sum (s:=Finset.range K) (fun j _ => ha j)]
  have htail : (∑ j ∈ Finset.range n, f (K+j)) ≤ X^2/R * 2 := by
    calc
      _ ≤ ∑ j ∈ Finset.range n, X^2/R * (1/2)^j := by
        apply Finset.sum_le_sum
        intro j _
        apply (hb (K+j)).trans
        rw [pow_add, ← div_div, div_eq_mul_one_div (X^2 / 2 ^ K), one_div_pow]
      _ ≤ _ := by
        rw [← Finset.mul_sum]
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        linarith only [geom_sum_mul_neg (1/2:ℝ) n, pow_nonneg (by norm_num : 0 ≤ (1/2:ℝ)) n]
  have hr' : X^2/R * 2 ≤ 3*X - R := by
    rw [div_mul_eq_mul_div,div_le_iff₀ hr]
    linarith only [mul_nonneg (sub_nonneg.mpr hlo) (sub_nonneg.mpr hk)]
  have hsub : (∑ j ∈ Finset.range n, f j) ≤ ∑ j ∈ Finset.range (K+n), f j :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (by omega)) (fun j _ _ => hn j)
  rw [Finset.sum_range_add] at hsub
  linarith only [hsub,hfront,htail,hr']

def missed (g : ℝ → ℝ) (d : ℝ) (j : ℕ) :=
  if j < 8 then Finset.range (2^j) else failures g d j

def accept (g : ℝ → ℝ) (d : ℝ) (a : ℕ × ℕ) : Prop :=
  2 * width a.1 ≤ 1/128 ∧ defect g (center (width a.1) a.2) (width a.1) ≤ d/128

variable {g p : ℝ → ℝ} {d : ℝ}

theorem missed_budget (hp : Slopes g p) (hd : 0 < d) (h1 : d ≤ 1/3) (n : ℕ) :
    1 + (∑ j ∈ Finset.range n, ((missed g d j).card:ℝ)) ≤ 336 * Real.sqrt (1/d) := by
  have hx : 1 ≤ Real.sqrt (1/d) := Real.one_le_sqrt.mpr ((one_le_div hd).mpr (by linarith))
  rw [show (336:ℝ) = 3*112 by norm_num,mul_assoc]
  apply balance (by linarith only [hx] : 1 ≤ 112*Real.sqrt (1/d)) _ (fun _ => Nat.cast_nonneg _)
  · intro j
    unfold missed
    split
    · simp
    · exact failure_size g d j
  · intro j
    rw [mul_pow,Real.sq_sqrt (by positivity : 0 ≤ 1/d),
      show (112:ℝ)^2 * (1/d) = 12544 / d by ring]
    by_cases hj : j < 8
    · rw [missed,if_pos hj,Finset.card_range, Nat.cast_pow,Nat.cast_ofNat,
        le_div_iff₀ (by positivity),le_div_iff₀ hd]
      have hj' : (2:ℝ)^j ≤ 128 :=
        (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show j ≤ 7 by omega)).trans (by norm_num)
      have hsq : (2:ℝ)^j * 2^j ≤ 128*128 :=
        mul_le_mul hj' hj' (by positivity) (by norm_num)
      linarith only [mul_le_mul hsq h1 hd.le (by norm_num)]
    · rw [missed,if_neg hj]
      exact failure_decay hp hd (by linarith) j

theorem pass_or_miss {j i : ℕ} (hi : i < 2^j) :
    accept g d (j,i) ∨ i ∈ missed g d j := by
  by_cases hj : j < 8
  · exact Or.inr (by simpa [missed,hj])
  have hw : 2*width j ≤ 1/128 := by
    unfold width
    have h : (256:ℝ) ≤ 2^j := by
      apply le_trans _ (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (Nat.le_of_not_lt hj))
      norm_num
    rw [← mul_div_assoc,div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith only [h]
  rcases le_or_gt (defect g (center (width j) i) (width j)) (d/128) with h|h
  · exact Or.inl ⟨hw,h⟩
  · rw [missed,if_neg hj]
    exact Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hi,Or.inr h⟩)

def contains (a : ℕ × ℕ) (t : ℝ) : Prop := |t - center (width a.1) a.2| ≤ width a.1

theorem children {j i : ℕ} {t : ℝ} (ht : contains (j,i) t) :
    contains (j+1,2*i) t ∨ contains (j+1,2*i+1) t := by
  have hw : width (j+1) = width j / 2 := by unfold width; rw [pow_succ, ← div_div]
  change |t - center (width j) i| ≤ width j at ht
  have hlr := abs_le.mp ht
  unfold contains
  simp only [hw]
  rcases le_total t (center (width j) i) with h|h
  · left
    rw [show center (width j / 2) (2*i) = center (width j) i - width j / 2 by
      unfold center; push_cast; ring]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · right
    rw [show center (width j / 2) (2*i+1) = center (width j) i + width j / 2 by
      unfold center; push_cast; ring]
    exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem stage (g : ℝ → ℝ) (d : ℝ) (n : ℕ) :
    ∃ S : Finset (ℕ × ℕ), S.card ≤ 1 + ∑ j ∈ Finset.range n, (missed g d j).card ∧
      (∀ a ∈ S, accept g d a ∨ (a.1 = n ∧ a.2 ∈ missed g d n)) ∧
      ∀ t : ℝ, |t| ≤ 1 → ∃ a ∈ S, contains a t := by
  induction n with
  | zero =>
    refine ⟨{(0,0)},by simp,?_,fun t ht => ⟨(0,0),by simp,by simpa [contains,width,center]⟩⟩
    simp [missed]
  | succ n ih =>
    obtain ⟨S,hcount,htest,cover⟩ := ih
    let ok := S.filter (accept g d)
    let bad := S.filter (fun a => ¬accept g d a)
    let nxt := fun a : ℕ × ℕ => ({(n+1,2*a.2),(n+1,2*a.2+1)}:Finset (ℕ × ℕ))
    have hp : ∀ a ∈ bad, a.1 = n ∧ a.2 ∈ missed g d n :=
      fun a ha => (htest a (Finset.mem_filter.mp ha).1).resolve_left (Finset.mem_filter.mp ha).2
    have hbad : bad.card ≤ (missed g d n).card := by
      apply Finset.card_le_card_of_injOn Prod.snd
      · exact fun a ha => (hp a ha).2
      · exact fun a ha b hb he => Prod.ext ((hp a ha).1.trans (hp b hb).1.symm) he
    have hchildren : (bad.biUnion nxt).card ≤ bad.card * 2 := by
      apply Finset.card_biUnion_le.trans
      apply (Finset.sum_le_sum (fun a _ => (show (nxt a).card ≤ 2 from
        (Finset.card_insert_le _ _).trans (by simp)))).trans
      simp
    refine ⟨ok ∪ bad.biUnion nxt,?_,?_,?_⟩
    · have he : ok.card + bad.card = S.card := Finset.filter_card_add_filter_neg_card_eq_card _
      rw [Finset.sum_range_succ]
      exact (Finset.card_union_le _ _).trans (by omega)
    · intro a ha
      rcases Finset.mem_union.mp ha with h|h
      · exact Or.inl (Finset.mem_filter.mp h).2
      obtain ⟨b,hb,h⟩ := Finset.mem_biUnion.mp h
      have hi : b.2 < 2^n := by
        have h' := (hp b hb).2
        unfold missed at h'
        split at h'
        · exact Finset.mem_range.mp h'
        · exact Finset.mem_range.mp (Finset.mem_filter.mp h').1
      have hl : a.1 = n+1 ∧ a.2 < 2^(n+1) := by
        simp [nxt] at h
        rcases h with rfl|rfl <;> refine ⟨rfl,?_⟩ <;> dsimp <;> rw [pow_succ] <;> omega
      rcases pass_or_miss (g:=g) (d:=d) hl.2 with h|h
      · exact Or.inl (by rw [← hl.1] at h; exact h)
      · exact Or.inr ⟨hl.1,h⟩
    · intro t ht
      obtain ⟨a,ha,h⟩ := cover t ht
      by_cases he : accept g d a
      · exact ⟨a,Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨ha,he⟩),h⟩
      have hb : a ∈ bad := Finset.mem_filter.mpr ⟨ha,he⟩
      have h' : contains (n,a.2) t := by rw [← (hp a hb).1]; exact h
      rcases children h' with hl|hr
      · exact ⟨_,Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨a,hb,by simp [nxt]⟩),hl⟩
      · exact ⟨_,Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨a,hb,by simp [nxt]⟩),hr⟩

theorem tree (hp : Slopes g p) (hd : 0 < d) (h1 : d ≤ 1/3) :
    ∃ S : Finset (ℕ × ℕ), (S.card:ℝ) ≤ 336 * Real.sqrt (1/d) ∧
      (∀ a ∈ S, accept g d a) ∧ ∀ t : ℝ, |t| ≤ 1 → ∃ a ∈ S, contains a t := by
  obtain ⟨n,hn⟩ := pow_unbounded_of_one_lt (12544/d) (by norm_num : 1 < (2:ℝ))
  let J := max 8 n
  have hj : 12544/d < (2:ℝ)^J := hn.trans_le (pow_le_pow_right₀ (by norm_num) (le_max_right _ _))
  have he : missed g d J = ∅ := by
    rw [missed,if_neg (not_lt_of_ge (le_max_left 8 n)),angular_stop hp hd (by linarith) hj]
  obtain ⟨S,hc,hg,ht⟩ := stage g d J
  refine ⟨S,?_,?_,ht⟩
  · apply le_trans _ (missed_budget hp hd h1 J)
    rw [← Nat.cast_sum]
    exact_mod_cast hc
  · intro a ha
    exact (hg a ha).resolve_right (by simp [he])

end
end Finsler.StencilCount.Snap
