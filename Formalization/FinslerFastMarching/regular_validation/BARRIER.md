# A first-order barrier for a finite minimum of smooth exit branches

This mathematical supplement explains the soft-min column of the figure. The inequalities here are for exact real labels of the stated scheme. Numerical evaluation of constants is in ordinary floating point, **not interval arithmetic**. This document goes beyond the general Lipschitz theorem. Do not infer that every geometric construction, analytic reference, or constant evaluation below is part of the Lean kernel check.

## The result

Let the scheme use an entire exterior zero collar on the aligned unit cube and a complete triangular fan of primitive integer offsets zⱼ, including grid scaling h. Its accepted discrete solution is U. At each point x, write the gauge as

    Fₓ(w) = ‖Aₓw‖ − bₓ·w,

where Aₓ is invertible and ‖Aₓ⁻ᵀbₓ‖<1. The continuum exit value on the interior is the minimum of k branches ℓᵢ (six in the benchmarks). At each interior x suppose

    −∇ℓᵢ(x) = Aₓᵀuᵢ − bₓ  with ‖uᵢ‖=1.

The branches extend to the exterior collar, where −D ≤ min ℓᵢ ≤ 0. For each action with probabilities pⱼ and mean jump w=Σpⱼzⱼ, let tⱼ≥0 bound the absolute Taylor remainder of *every* branch at zⱼ. Assume Σpⱼ tⱼ ≤ ρ Fₓ(w), with 0≤ρ<1.

On each triangular face put yⱼ=Aₓzⱼ. Require positive pairwise cosines in transformed coordinates. Let cⱼ be the smallest of the cosines between yⱼ and the other vertices on this face, sⱼ=√(1−cⱼ²), and choose a common positive σ satisfying

    σ ≥ max over all x, faces and j of  ‖yⱼ‖ [sⱼ + sⱼ² / cⱼ].

Then, at every interior node,

    −(σ log k + ρ u(x))/(1+ρ) ≤ U(x)−u(x) ≤ (D+ρ u(x))/(1−ρ).

For fixed transformed angles, radii in lattice units and bounded branch curvature, σ,D,ρ are O(h), proving **first-order** maximum error for this class. This does not upgrade a general Lipschitz estimate to first order. A caustic or a continuum of active branches with no fixed finite representation may fall outside the hypotheses.

## Proof

For v=Aₓw/‖Aₓw‖ write yⱼ=lⱼv+Wⱼ with Wⱼ perpendicular to v. Since w is the convex combination, ΣpⱼWⱼ=0. Also lⱼ≥cⱼ‖yⱼ‖>0: take the dot product with the positive combination defining v, then use the triangle inequality on its denominator. Thus ‖Wⱼ‖≤sⱼ‖yⱼ‖ and σ≥‖Wⱼ‖+‖Wⱼ‖²/lⱼ.

For any unit u, put d=1−u·v≥0 and a=u·Wⱼ/σ. If Wⱼ is nonzero, |a|<1 and a²≤2d‖Wⱼ‖²/σ² by Cauchy–Schwarz applied to u−v. Integrating t/(1+t) from 0 to a gives a−log(1+a)≤a²/[2(1−|a|)]. Consequently

    a−log(1+a) ≤ d‖Wⱼ‖²/[σ(σ−‖Wⱼ‖)] ≤ d lⱼ/σ,
    exp[(u−v)·yⱼ/σ] ≤ 1 + u·Wⱼ/σ.

The last inequality also holds when Wⱼ=0. Averaging over j makes the right side exactly 1.

Set φ=−σ log Σᵢ exp(−ℓᵢ/σ); then u−σ log k ≤ φ ≤ u. Write πᵢ for the associated normalized exponential weights at x. Using the Taylor lower bound and the previous exponential inequality gives

    Σⱼ pⱼ [φ(x)−φ(x+zⱼ)]
      ≤ Σⱼ pⱼ [ (Aₓᵀv−bₓ)·zⱼ + tⱼ
                  + σ log Σᵢ πᵢ exp((uᵢ−v)·yⱼ/σ) ]
      ≤ (1+ρ) Fₓ(w).

The logarithmic term is nonpositive on average by log q≤q−1 and the preceding cancellation. Hence φ/(1+ρ) is a discrete subsolution, nonpositive on the collar.

For each branch choose a fan action with Aₓw a positive multiple of uᵢ. Such a barycenter exists by completeness, not by requiring a ray exactly parallel to the optimizer. Then −∇ℓᵢ(x)·w=Fₓ(w). The Taylor upper bound gives Σpⱼ [ℓᵢ(x)−ℓᵢ(x+zⱼ)]≥(1−ρ) Fₓ(w). Thus (ℓᵢ+D)/(1−ρ) is a supersolution, nonnegative on the collar. Discrete comparison and the minimum over i finish the proof.

## Constants for the archived experiments

For constant Randers metrics use ℓᵢ=dᵢ/H(nᵢ), the signed supporting-plane distance divided by dual speed. The identity above follows from the unit dual level: F(v)≥nᵢ·v/H(nᵢ) with equality on a nonzero ray, hence ‖A⁻ᵀ(nᵢ/H(nᵢ)+b)‖=1. Here ρ=0 and D=(R−1)h/min H, since the most extreme halo coordinate lies only (R−1)h outside the box.

For the two graded cases (see README), use transformed coordinates X=A x and S=1+λX₁ with λ=g/b. The instantaneous Aₓ is A/S and the drift is zero. In X coordinates the Hessian norm of each longitudinal branch is λ/S². For a transverse branch, let v=λ times the signed transverse distance in X divided by S. In the height and transverse coordinates its Hessian, up to reflection, is

    (λ/S²) (1+v²)^(−3/2) [[v(2+v²), −1], [−1, −v]].

The dimensionless factor has trace t=v/√(1+v²) and determinant −(1−t²), hence spectral norm (|t|+√(4−3t²))/2 ≤ 2/√3. Along any jump S remains at least S(x)−gRh>0. The Taylor error is at most λ‖Azⱼ‖²/[√3(S(x)−gRh)²]. With C=max ‖Azⱼ‖/cⱼ, the projection bound already proved yields Σpⱼ‖Azⱼ‖²≤C‖Aw‖. Since S(x)≥1, admissible constants are

    ρ=(g/b) C / [√3 (1−gRh)²],   D=b(R−1)h/(1−gRh).

For D, move normally from the violated plane to the exterior point, using the transformed gradient bound. Use the same σ formula with A in place of Aₓ, since S(x)≥1. These constants are specific to the stated graded models and grid; the formula is not an arbitrary heterogeneous-medium certificate.

## What is checked in Lean

- `RegularImprove/SoftMinStep.lean`, `SoftMinLog.lean` and `SoftMinFace.lean` prove the scalar/log inequalities, the projection estimate and cancellation for every barycentric action. The scalar estimate uses derivative monotonicity rather than the integral written above. `SoftMinAngle.lean` proves the finite ray-pair test implies the projected aperture inequality for every such action.
- `Finsler.SoftMin.branch_error` in `SoftMinGlobal.lean` proves the two-sided inequality for the exact minimum of the supplied finite family on any grid satisfying the chart hypotheses. The lower direction `underestimate` is separately valid for any ρ≥0. The formal lower collar requirement only concerns points reached from the interior, so unused padding cannot change the result.
- `Finsler.SoftMin.Polytope.minimum` and `below_branch` identify the actual path integral infimum for a homogeneous Randers gauge on a polytope specified by dual-unit half-spaces. `Polytope.tested_error` applies the finite angular checks to this result; the affine remainder is proved zero. `cartesian_polytope_3d` also constructs a conservative uniform fan, with K=⌈4κ⌉ and error ≤Mh max(√3 K, 4 log k). Its aperture σ=4Mh is proved without a numerical angle check. This last theorem is **not** the formula applied to the smaller numerical fans.
- The numerical finite tests, the identification and curvature budgets for the graded hyperbolic examples, the generation of the exact input fields and the floating-point solver are **not** verified by Lean. The table compares analytic envelopes with floating outputs; it does not enclose machine errors.

## Transverse comparison for exactly these numerical meshes

`quality.py` checks the integer geometry of every distinct numerical fan. Write K for its actual cube resolution, not ⌈4κ⌉. Each ray is h sⱼ uⱼ with uⱼ on a normalized cube face, 1≤sⱼ≤K. Restoring the pre-gcd integer vertices gives two complementary unit right triangles per face cell, with either diagonal permitted. The code checks all 24K² cells, including the positive and negative axial rays. In the normalized chart every corner has squared distance 1/(2K²) from its cell center.

For any barycentric pⱼ write T=Σpⱼh sⱼ and d=Σpⱼ h sⱼ uⱼ/T, so w=T d. Compare each jump to a collinear shadow vⱼ=h sⱼ d. The weighted shadow mean is w. The common unit face normal has dot product one with d, so T≤‖w‖; also ‖d‖≤√3. The weighted mean d minimizes the squared chart variance with weights pⱼ h sⱼ. Comparing it to the cell center gives

    Σpⱼ ‖zⱼ−vⱼ‖² ≤ hK Σpⱼ h sⱼ ‖uⱼ−d‖² ≤ hK T/(2K²) ≤ [h/(2K)]‖w‖.

This directly verifies `Finsler.Accuracy.Quality` with q=h/(2K), R=√3 hK for either diagonal. Here R bounds the shadow vectors (it is not the integer index radius denoted R in the other sections). The argument is the one behind `AccuracyMesh.split_face`, not an assumption that the solver's particular triangulation equals the automatic Lean fan. The numerical-representation check is external to Lean.

For domain radius r=1/2 set g₀=L/m, P=M√[(1+2g₀r)qκr]. `Accuracy.lower_global` gives u−U≤M g₀Rr+P. For U−u use `Accuracy.variable_error` with the axial box shield Mh: Mh+M(1+3g₀r)R+P. For homogeneous gauges take the smaller upper estimate from `Accuracy.homogeneous_upper`, using the maximum actual one-jump gauge cost over all the rays. Both one-sided values and the normalized maximum are in results/quality.csv, including coarse cases where a theorem is uninformative.
