import RegularImprove.SoftMinFinite
import RegularImprove.AccuracyMain

/-!
# Calibrated controls for the rational drift cube

The actual uniform fan at K=16 has every required control on a lattice
vertex, not merely as the mean of several vertices. Longitudinal controls
are the signed axis; the four transverse controls are the primitive
(3,±4,0) and (3,0,±4) rays. Every one costs at most 16h/5.
-/
namespace Finsler.Accuracy.Drift
open Finsler.RegularError Finsler.Regular Finsler.Geometry Finsler.SoftMin.DriftCube
open scoped InnerProductSpace
noncomputable section

def rayFace (d : Wall) : Cube.Face 16 :=
  (d.1,d.2,if d.1 = 1 then ⟨28,by decide⟩ else ⟨16,by decide⟩,if d.1.val = 2 then ⟨28,by decide⟩ else ⟨16,by decide⟩,false)

def scaleGoal (d : Wall) : ℝ := if d.1 = 0 then 1 else 5/4
def den (d : Wall) : ℕ := if d.1 = 0 then 1 else 4

theorem goal_pos (d : Wall) : 0 < scaleGoal d := by unfold scaleGoal; split <;> norm_num

theorem point (d : Wall) : Cube.point (rayFace d) 0 = scaleGoal d • normal d := by
  apply PiLp.ext
  intro k
  rcases d with ⟨i,s⟩
  fin_cases i <;> fin_cases k <;> cases s <;>
    norm_num [rayFace,Cube.point,Cube.ξ,Cube.υ,Cube.coord,Cube.chart,
      Cube.sign,Equiv.swap_apply_def,scaleGoal,normal,b,SoftMin.DriftCube.price,EuclideanSpace.single_apply]

theorem lattice (d : Wall) : Cube.LatticeScale (Cube.point (rayFace d) 0) (den d) := by
  rw [point]
  refine ⟨by unfold den; split <;> norm_num,?_⟩
  intro j
  let v : ℤ := if j = d.1 then
      (if d.2 then (den d:ℤ) else -(den d:ℤ))
    else if j = 0 then 3 else 0
  refine ⟨v,?_⟩
  rcases d with ⟨i,s⟩
  fin_cases i <;> fin_cases j <;> cases s <;>
    norm_num [v,scaleGoal,den,normal,b,SoftMin.DriftCube.price,EuclideanSpace.single_apply]

theorem bill (d : Wall) : (den d:ℝ) * (scaleGoal d * F (normal d)) ≤ 16/5 := by
  rw [F,unit_normal]
  rcases d with ⟨i,s⟩
  fin_cases i <;> cases s <;> norm_num [den,scaleGoal,normal,b,SoftMin.DriftCube.price,
    EuclideanSpace.inner_single_left,EuclideanSpace.single_apply]

end
end Finsler.Accuracy.Drift
