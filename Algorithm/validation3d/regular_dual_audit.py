"""All-face float64 Bellman audit for the regular tenfold outlet experiment.

This is a numerical cross-check, NOT an interval enclosure or a Lean run.
Only the local fan definitions and the saved T and policy are reused.
No marching incidence, queue ordering or analytic face optimizer is reused.

For each local triangle (restricted to its in-box rays r_i), let
 Z_i = [10 I - 4.5 e e'] r_i,   d_i = s (T(x)-T(x+r_i)) + 4.5 e' r_i.
The residual times s is min_lambda |sum lambda_i Z_i| - sum lambda_i d_i.
A feasible barycentric combination bounds that minimum from above; any
g with norm <= 1 gives the lower bound min_i g'Z_i-d_i by Cauchy-Schwarz.
Find a lower witness for every nonempty face, an upper witness per node.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from numba import njit
import numpy as np

from fmm_core import FMASR3D
if __package__:
    from .regular_benchmark import digest, load_flow, validate_policy
else:
    from regular_benchmark import digest, load_flow, validate_policy


@njit(cache=True, inline="always")
def _defect(x, y, z, vectors, d, n):
    # Normalize rather than trust that the candidate lies in the unit ball.
    scale = 1./max(1., math.sqrt(x*x + y*y + z*z))
    error = 0.
    for i in range(n):
        p = x*vectors[i, 0]+y*vectors[i, 1]+z*vectors[i, 2]
        error = max(error, d[i]-scale*p)
    return error


@njit(cache=True)
def _dual(v, d, n, inv, ex, ey, ez, tolerance):
    # If the half-spaces g'Z_i >= d_i meet the unit ball, the shortest
    # feasible g lies on zero, one, two or three bounding planes. Enumerate
    # their minimum-norm intersections. Each witness is checked directly.
    best = 0.
    for i in range(n):
        best = max(best, d[i])
    if best <= tolerance:
        return best
    for i in range(n):
        x, y, z = v[i, 0], v[i, 1], v[i, 2]
        aa = x*x + y*y + z*z
        t = d[i]/aa
        best = min(best, _defect(t*x, t*y, t*z, v, d, n))
        if best <= tolerance:
            return best
        for j in range(i):
            a, b, c = v[j, 0], v[j, 1], v[j, 2]
            bb, ab = a*a+b*b+c*c, x*a+y*b+z*c
            det = aa*bb-ab*ab
            s = (bb*d[i]-ab*d[j])/det
            t = (aa*d[j]-ab*d[i])/det
            best = min(best, _defect(s*x+t*a, s*y+t*b, s*z+t*c, v, d, n))
            if best <= tolerance:
                return best
    if n == 3:
        # Solve R A g=d using the integer inverse of each unimodular R.
        x = inv[0, 0]*d[0]+inv[0, 1]*d[1]+inv[0, 2]*d[2]
        y = inv[1, 0]*d[0]+inv[1, 1]*d[1]+inv[1, 2]*d[2]
        z = inv[2, 0]*d[0]+inv[2, 1]*d[1]+inv[2, 2]*d[2]
        tau = (1./5.5-.1)*(ex*x+ey*y+ez*z)
        best = min(best, _defect(.1*x+tau*ex, .1*y+tau*ey, .1*z+tau*ez, v, d, n))
    return best


@njit(cache=True)
def _audit(wind, T, policy, lengths, group, offsets, faces, inverse):
    nz, ny, nx = T.shape
    nfaces, nonempty, nprimal = 0, 0, 0
    abslo, abshi, rello, relhi = 0., 0., 0., 0.
    vectors, d = np.empty((3, 3)), np.empty(3)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx-1):
                t = T[k, j, i]
                scale = max(1., t)
                ex, ey, ez = wind[k, j, i]
                speed = math.sqrt(ex*ex+ey*ey+ez*ez)
                ex, ey, ez = ex/speed, ey/speed, ez/speed
                L = lengths[k, j, i]
                vx, vy, vz = policy[k, j, i]
                vx, vy, vz = vx*L, vy*L, vz*L
                owner = group[k, j, i]
                upper = np.inf
                for f in range(offsets[owner], offsets[owner+1]):
                    nfaces += 1
                    n = 0
                    sx = sy = sz = sd = total = 0.
                    feasible = True
                    for r in range(3):
                        x, y, z = faces[f, r]
                        a, b, c = i+x, j+y, k+z
                        # Recover the recorded primal displacement from
                        # barycentric weights, clipping and renormalizing
                        # to yield a feasible upper witness in float64.
                        w = vx*inverse[f, 0, r]+vy*inverse[f, 1, r]+vz*inverse[f, 2, r]
                        if a < 0 or a >= nx or b < 0 or b >= ny or c < 0 or c >= nz:
                            if abs(w) > 1.e-9:
                                feasible = False
                            continue
                        h = 4.5*(ex*x+ey*y+ez*z)
                        vectors[n, 0] = 10*x-h*ex
                        vectors[n, 1] = 10*y-h*ey
                        vectors[n, 2] = 10*z-h*ez
                        d[n] = speed*(t-T[c, b, a])+h
                        if w < -1.e-9:
                            feasible = False
                        w = max(0., w)
                        total += w
                        sx += w*vectors[n, 0]
                        sy += w*vectors[n, 1]
                        sz += w*vectors[n, 2]
                        sd += w*d[n]
                        n += 1
                    if not n:
                        continue
                    nonempty += 1
                    if feasible and abs(total-1.) < 1.e-9:
                        val = (math.sqrt(sx*sx+sy*sy+sz*sz)-sd)/(speed*total)
                        upper = min(val, upper)
                    loss = _dual(vectors, d, n, inverse[f], ex, ey, ez,
                                 2.e-15*scale*speed)/speed
                    abslo = max(abslo, loss)
                    rello = max(rello, loss/scale)
                if not np.isfinite(upper):
                    raise ArithmeticError("missing feasible barycentric witness")
                nprimal += 1
                abshi = max(abshi, abs(upper))
                relhi = max(relhi, abs(upper)/scale)
    return nfaces, nonempty, nprimal, abslo, abshi, rello, relhi


def audit(inputs, out, seed):
    start = time.perf_counter()
    flow = inputs / f"flow_{seed}.npz"
    path = out / "adaptive" / f"policy_{seed}.npz"
    wind = load_flow(flow, seed)
    with np.load(path, allow_pickle=False) as z:
        validate_policy(z, seed, "adaptive", digest(flow))
        T, P, L = z["T"], z["P"], z["step_length"]
    if (T.shape != wind.shape[:3] or P.shape != wind.shape or L.shape != T.shape
            or not all(np.isfinite(v).all() for v in (wind, T, P, L))
            or np.any(T[..., -1] != 0.) or np.any(T[..., :-1] <= 0.)
            or np.any(L[..., -1] != 0.) or np.any(L[..., :-1] <= 0.)
            or np.any(P[:, :, -1] != 0.)):
        raise ValueError("invalid field, boundary data or stored control")
    np.testing.assert_allclose(np.linalg.norm(P[:, :, :-1], axis=3), 1., rtol=0., atol=1.e-12)
    S = FMASR3D(wind, back_factor=10., perp_ratio=.1, direction="to_source",
                 queue="heap", stencil="adaptive")
    group = S._groups
    if group is None:
        raise ValueError("expected adaptive hierarchy, not uniform fallback")
    _, representatives = np.unique(group, return_index=True)
    arrays = [S.faces_at(np.unravel_index(r, T.shape)) for r in representatives]
    offsets = np.cumsum([0]+[len(f) for f in arrays])
    faces = np.concatenate(arrays, axis=0)
    inv = np.rint(np.linalg.inv(faces))
    if not np.all((faces@inv) == np.eye(3)):
        raise ValueError("expected unimodular local triangles")
    result = _audit(wind, T, P, L, group, offsets, faces, inv)
    keys = ("face_records", "nonempty_faces", "nonterminal_nodes",
            "dual_max_deficit", "primal_max_abs_residual",
            "dual_max_scaled_deficit", "primal_max_scaled_abs_residual")
    stats = dict(zip(keys, result))
    if result[2] != T[..., :-1].size or max(result[-2:]) > 1.e-9:
        raise ArithmeticError(stats)
    return dict(seed=seed, numerical_only=True, scale="max(1, T(node))",
                policy_sha256=digest(path), seconds=time.perf_counter()-start, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=133)
    args = parser.parse_args()
    report = audit(args.inputs, args.out, args.seed)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    (args.out/f"dual_audit_{args.seed}.json").write_text(text+"\n", encoding="utf-8")
