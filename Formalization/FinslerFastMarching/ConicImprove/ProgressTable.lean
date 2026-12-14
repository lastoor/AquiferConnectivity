import ConicImprove.ProgressListed
import ConicImprove.LiftSchedule

/-!
# A finite rotating-field table and a proved dependency halo

The transverse component of a normalized saddle control has norm ≤ 1.
Consequently the same finite halo as in the purely longitudinal example
suffices, despite the varying speed and turning axes. The list is shared
for *all* layers and nodes, while the local frame, drift and cost must be
evaluated at the node. Terminal data are sampled on the chart, and the
error statement applies inside its requested square only.
-/
noncomputable section
namespace Conic.Progress.CapList
open Finsler.RegularError Saddle Lift.Dense
open scoped InnerProductSpace

/-- Stronger than the rough norm bound used in the existence proof. -/
theorem drift_one (x : Y) (a : A) : ‖drift x a.val‖ ≤ 1 := by
  have hg := g_pos x
  have hs := g_floor x
  rcases le_total (4/3:ℝ) ((g x)^2) with hl|hl
  · have hn : ‖raw x a.val‖^2 ≤ (g x)^2 := by
      rw [raw,norm_add_sq_real,dir_norm,real_inner_smul_right,frame_orth,
        norm_smul_of_nonneg βpos.le,frame_norm,mul_pow,βsq]
      linarith only [hl,(sq_le_sq₀ (norm_nonneg _) zero_le_one).mpr a.2]
    apply (flat_le _).trans
    rw [full,norm_smul_of_nonneg (inv_nonneg x),inv_mul_le_iff₀ hg,mul_one]
    exact (sq_le_sq₀ (norm_nonneg _) hg.le).mp hn
  · have hβ : g x * β ≤ 2/3 := by
      apply (sq_le_sq₀ (mul_nonneg hg.le βpos.le) (by norm_num)).mp
      rw [mul_pow,βsq]
      linarith only [hl]
    have hf : ‖flat (w x)‖ ≤ (g x)^2 - 3/4 := by
      have hw := flat_sq (w x)
      change ‖flat (w x)‖^2 + (1:ℝ)^2 = (g x)^2 at hw
      linarith only [hw,sq_nonneg (‖flat (w x)‖ - 1/2)]
    have h₁ : ‖flat (frame x a.val)‖ ≤ 1 :=
      (flat_le _).trans ((frame_norm x _).le.trans a.2)
    have he : (g x)^2 • drift x a.val = flat (w x)+(g x * β) • flat (frame x a.val) := by
      have hh : (g x)^2 • full x a.val = (1:ℝ) • w x + (g x*β) • frame x a.val := by
        rw [sq,mul_smul,full,smul_inv_smul₀ hg.ne',raw,smul_add,dir_scale,one_smul,
          mul_smul]
      have he' : ∀ c : ℝ, ∀ v : E, flat (c • v) = c • flat v := by
        intro c v; ext j; fin_cases j <;> rfl
      rw [drift,← he',hh,flat_mix,one_smul]
    have h := norm_add_le (flat (w x)) ((g x*β) • flat (frame x a.val))
    rw [← he,norm_smul_of_nonneg (sq_nonneg _),
      norm_smul_of_nonneg (mul_nonneg hg.le βpos.le)] at h
    apply le_of_mul_le_mul_left _ (sq_pos_of_pos hg)
    linarith only [h,hf,hβ,mul_le_of_le_one_right (mul_nonneg hg.le βpos.le) h₁]

variable {k d n J : ℕ} {m : Mesh} {G : Y → ℝ} {i : I}

/-- Fixed action table, independent of spatial location and layer. -/
def stored (k : ℕ) : Row (Lift.Index k) A := tabulate (action k)
def operator (k a : ℕ) (h : Step m) (G : Y → ℝ) :=
  Lift.Patch.finite ((slab h G (fun _ _ => read (I := Lift.Index a) (stored a))).scheme m)
    (Lift.Wind.box k) (Lift.Wind.base k)

def rows (k a : ℕ) (h : Step m) (G : Y → ℝ) : ℕ → Row (↥(Lift.Wind.box k)) ℝ
  | 0 => tabulate (fun j : ↥(Lift.Wind.box k) => G (Wind.site m j.val))
  | l+1 => tabulate ((operator k a h G).step l
      (read (I := ↥(Lift.Wind.box k)) (rows k a h G l)))

theorem row_eq (k a : ℕ) (h : Step m) (G : Y → ℝ) (n : ℕ) (i : ↥(Lift.Wind.box k)) :
    read (I := ↥(Lift.Wind.box k)) (rows k a h G n) i =
      (operator k a h G).sweep n i := by
  induction n generalizing i with
  | zero => rw [rows,read_tabulate,Scheme.sweep_zero]; rfl
  | succ n ih =>
    rw [rows, read_tabulate,Scheme.sweep_succ,
      show read (I := ↥(Lift.Wind.box k)) (rows k a h G n) =
        (operator k a h G).sweep n by exact funext ih]

def output (k a : ℕ) (h : Step m) (G : Y → ℝ) (n : ℕ) (i : I) :=
  read (I := ↥(Lift.Wind.box k)) (rows k a h G n)
    (Lift.Patch.clip (Lift.Wind.box k) (Lift.Wind.base k) i)

theorem output_eq (h : Setup m G J) (a : ℕ) (hk : 0 < k) (fine : m.h ≤ m.τ)
    (pitch : m.h = 1/(k:ℝ)^3) (hn : n ≤ J) (hi : Lift.Wind.requested m i) :
    output k a h.toStep G n i = ((slab h.toStep G (listAt a)).scheme m).sweep n i := by
  rw [output,row_eq,operator,
    show read (I := Lift.Index a) (stored a) = action a from funext (read_tabulate _)]
  apply Lift.Patch.exact_patch ((slab h.toStep G (listAt a)).scheme m)
    (Lift.Wind.box k) (Lift.Wind.base k) (Lift.Wind.safe m J)
    (fun _ _ => Lift.Wind.inside hk h.horizon fine pitch) _ n i (Lift.Wind.safe_start hn hi)
  intro l z hz q j
  exact Lift.Wind.safe_child hz ⟨drift (Wind.site m z) (action a q).val,
    drift_one _ _⟩ j

theorem finite_error (h : Setup m G J) (hk : 0 < k) (hd : 0 < d)
    (size : 16*(Lift.budget m 1+1) ≤ (d:ℝ)^2)
    (fine : m.h ≤ m.τ) (pitch : m.h = 1/(k:ℝ)^3)
    (net : m.η = 1/(k:ℝ)^2) (hn : n ≤ J) (hi : Lift.Wind.requested m i) :
    |output k (d*k) h.toStep G n i -
      law.value id G Wind.allow (1 - n*m.τ) 1 (Wind.site m i)| ≤
        m.prefactor 1 * (m.rate + m.τ) := by
  rw [output_eq h _ hk fine pitch hn hi]
  exact turning_error h (Nat.mul_pos hd hk) le_rfl ((schedule hk hd size).1.trans_eq net.symm) hn i

end Conic.Progress.CapList
