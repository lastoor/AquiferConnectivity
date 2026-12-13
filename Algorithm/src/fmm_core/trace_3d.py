"""Reconstruct physical 3-D characteristics from the settled Hopf–Lax policy."""
import numpy as np


def _direction(policy, xyz, spacing, last):
    """Trilinear in the box; continue the penultimate policy at the outlet."""
    p = np.clip(xyz/spacing, 0., last)
    p[0] = min(p[0], last[0]-1)
    cell = np.minimum(p.astype(int), last-1)
    i, j, k = cell
    a, b, c = p-cell
    V = policy[k:k+2, j:j+2, i:i+2]
    # Convex interpolation of neighboring unit *controls*, not -grad(T).
    v = ((1-c)*((1-b)*((1-a)*V[0, 0, 0] + a*V[0, 0, 1]) +
                b*((1-a)*V[0, 1, 0] + a*V[0, 1, 1])) +
         c*((1-b)*((1-a)*V[1, 0, 0] + a*V[1, 0, 1]) +
             b*((1-a)*V[1, 1, 0] + a*V[1, 1, 1])))
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1.e-10:
        raise RuntimeError("The interpolated controls cancel: no unique trace")
    return v/norm


def trace_to_outlet(policy, start_xyz, *, spacing=(1., 1., 1.), step=None,
                    max_steps=None):
    """Integrate winning physical predecessor directions towards x=L.

    For an FMASR3D policy with the entire last x plane as its zero set.
    Use a fourth-order Runge–Kutta step in arc length, clipping only the
    final segment where it intersects the outlet. Interpolating a discrete
    policy gives a representative path; it need not minimize a continuous
    action exactly. At a cut locus different optimal directions can compete.
    A stalled, escaping or cancelling trajectory raises rather than quietly
    appending a straight line to the target.
    """
    policy = np.asarray(policy, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    start = np.asarray(start_xyz, dtype=float)
    if policy.ndim != 4 or policy.shape[-1] != 3 or min(policy.shape[:3]) < 2:
        raise ValueError("expected policy[nz,ny,nx,3], at least two points per axis")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing must be a positive finite (dx,dy,dz)")
    last = np.array(policy.shape[:3][::-1])-1
    end = last*spacing
    if (start.shape != (3,) or not np.isfinite(start).all() or
            np.any(start < 0.) or np.any(start > end)):
        raise ValueError("start_xyz must be in the physical grid box")
    if np.any(policy[..., -1, :] != 0):
        raise ValueError("the whole last x-plane must have zero policy")
    if step is None:
        step = .125*min(spacing)
    if not np.isfinite(step) or step <= 0. or step > min(spacing):
        raise ValueError("require 0 < step <= min(spacing)")
    if max_steps is None:
        max_steps = int(np.ceil(4.*np.sum(end)/step))
    pts = [start.copy()]
    if start[0] == end[0]:
        return np.array(pts)

    def v(x):
        return _direction(policy, x, spacing, last)

    for _ in range(max_steps):
        p = pts[-1]
        k1 = v(p)
        k2 = v(p+.5*step*k1)
        k3 = v(p+.5*step*k2)
        k4 = v(p+step*k3)
        q = p + step/6.*(k1+2*k2+2*k3+k4)
        if q[0] >= end[0]:
            q = p + ((end[0]-p[0])/(q[0]-p[0]))*(q-p)
            q[0] = end[0]
        if np.any(q < 0.) or np.any(q > end):
            raise RuntimeError("policy trace left the box before reaching the outlet")
        pts.append(q)
        if q[0] == end[0]:
            return np.array(pts)
    raise RuntimeError("policy trace did not reach the outlet within max_steps")
