"""Compiled tetrahedral-fan front propagation with the winning 3-D control.

All positions, offsets and directions are physical (x,y,z), all data arrays
are indexed [z,y,x]. Numba is optional for the rest of the package.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from numba import njit


def _ordered_rings(solver, padded_shape):
    """List the link polygon around each primitive ray of a complete fan."""
    rays, _, faces = solver._supports
    rays = rays[:, 0]
    lookup = {tuple(r): i for i, r in enumerate(rays)}
    links = [{} for _ in rays]
    for face in faces:
        i, j, k = (lookup[tuple(r)] for r in face)
        links[i].setdefault(j, []).append(k)
        links[i].setdefault(k, []).append(j)
    order = []
    offsets = [0]
    for link in links:
        # Listing the initial vertex twice closes the polygon. Consecutive
        # vertices correspond to exactly one triangular face.
        start = cur = min(link)
        prev = -1
        for _ in link:
            order.append(cur)
            a, b = link[cur]
            prev, cur = cur, a if a != prev else b
        if cur != start:
            raise AssertionError("open fan link")
        order.append(start)
        offsets.append(len(order))
    strides = (1, padded_shape[2], padded_shape[2]*padded_shape[1])
    return rays @ strides, rays*solver.spacing, np.array(order), np.array(offsets)


def _adaptive_incidence(solver, padded_shape):
    """Two consecutive neighbors per face incident on a selected ray.

    A coarse cone can abut multiple refined cones. Instead of requiring a
    closed link polygon, enumerate each triangle with every possible last
    accepted vertex. A shared edge may be visited twice; no edge outside an
    active triangle enters the minimum. Rows are shared across equal fans.
    """
    rays = solver._supports[0][:, 0]
    lookup = {tuple(r): i for i, r in enumerate(rays)}
    tri = np.array([[lookup[tuple(r)] for r in face] for face in solver._faces])
    owner, index = np.nonzero(solver._active)
    f = tri[index]
    keys = (owner[:, None]*len(rays) + f).ravel()
    other = f[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
    ring = other[np.argsort(keys, kind="stable")].ravel()
    count = np.bincount(keys, minlength=len(solver._active)*len(rays))
    offsets = np.concatenate(([0], np.cumsum(2*count)))
    strides = (1, padded_shape[2], padded_shape[2]*padded_shape[1])
    return rays @ strides, rays*solver.spacing, ring, offsets


@njit(cache=True)
def _march(speed, axis, state, seeds, groups, stride, rays, ring, offsets, a, b, drift):
    """Settle each node once; inspect each support on its last settlement.

    For each pending center u affected by the settlement of i, inspect
    the singleton i, all incident edges, then all incident triangles with
    other accepted vertices. The ring allows reuse of their scalar products.
    Work in units of speed[u]*T; M=b²I+(a²-b²)ee^T. With p the offset to
    i and columns D the differences to other offsets, the interior optimum
    of sqrt((p+Dt)'M(p+Dt)) + z0 + dz't solves
      t = -(D'MD)^(-1) (D'Mp + r dz),    r = ||p+Dt||_M.
    Reject non-interior stationary points: subfaces are separate updates.
    """
    time = np.full(len(speed), np.inf)
    policy = np.zeros((len(speed), 3))
    step_length = np.zeros(len(speed))
    adaptive = len(groups) != 0
    queue = [(0., i) for i in seeds]
    heapq.heapify(queue)
    for i in seeds:
        time[i] = 0.
    b2 = b*b
    delta = a*a - b2
    while queue:
        ti, i = heapq.heappop(queue)
        if state[i] != 0:
            continue  # outdated copy after a better tentative label
        state[i] = 1
        for f in range(len(stride)):
            u = i-stride[f]
            if state[u] != 0 or time[u] <= ti:
                continue
            row = f + groups[u]*len(stride) if adaptive else f
            begin, end = offsets[row], offsets[row+1]
            if begin == end:
                continue
            px, py, pz = rays[f, 0], rays[f, 1], rays[f, 2]
            ex, ey, ez = axis[u, 0], axis[u, 1], axis[u, 2]
            s = speed[u]
            ep = ex*px + ey*py + ez*pz
            pp = b2*(px*px + py*py + pz*pz) + delta*ep*ep
            # Minimize speed*(Tnew-ti) + drift*ep.
            best = math.sqrt(pp)
            wx, wy, wz = px, py, pz
            prev_ok = False
            dx = dy = dz = ed = g = q = dt = 0.
            for l in range(begin, end):
                if adaptive and (l-begin) % 2 == 0:
                    prev_ok = False  # next independent pair of neighbors
                ray = ring[l]
                j = u+stride[ray]
                if state[j] != 1:
                    prev_ok = False
                    continue
                hx = rays[ray, 0]-px
                hy = rays[ray, 1]-py
                hz = rays[ray, 2]-pz
                eh = ex*hx + ey*hy + ez*hz
                k = b2*(hx*hx + hy*hy + hz*hz) + delta*eh*eh
                m = b2*(px*hx + py*hy + pz*hz) + delta*ep*eh
                dh = (time[j]-ti)*s - drift*eh
                denom = k-dh*dh
                if denom > 0 and (adaptive or l+1 < end):
                    r = math.sqrt((pp*k-m*m)/denom)
                    t = -(m + r*dh)/k
                    if 0. < t < 1.:
                        val = r + t*dh
                        if val < best:
                            best = val
                            wx, wy, wz = px+t*hx, py+t*hy, pz+t*hz
                if prev_ok:
                    off = b2*(dx*hx + dy*hy + dz*hz) + delta*ed*eh
                    det = g*k-off*off
                    slope1 = k*dt-off*dh
                    slope2 = g*dh-off*dt
                    denom = det - dt*slope1 - dh*slope2
                    if denom > 0:
                        proj1 = k*q-off*m
                        proj2 = g*m-off*q
                        r = math.sqrt((pp*det-q*proj1-m*proj2)/denom)
                        t1 = -(proj1+r*slope1)/det
                        t2 = -(proj2+r*slope2)/det
                        if t1 > 0. and t2 > 0. and t1+t2 < 1.:
                            val = r + t1*dt + t2*dh
                            if val < best:
                                best = val
                                wx = px+t1*dx+t2*hx
                                wy = py+t1*dy+t2*hy
                                wz = pz+t1*dz+t2*hz
                prev_ok = True
                dx, dy, dz, ed, g, q, dt = hx, hy, hz, eh, k, m, dh
            cost = ti + (best-drift*ep)/s
            if not cost > ti:
                raise FloatingPointError("numerical causality lost")
            if cost < time[u]:
                norm = math.sqrt(wx*wx + wy*wy + wz*wz)
                time[u] = cost
                step_length[u] = norm
                policy[u, 0] = wx/norm
                policy[u, 1] = wy/norm
                policy[u, 2] = wz/norm
                heapq.heappush(queue, (cost, u))
    return time, policy, step_length


def solve_with_policy(solver, source_mask):
    """Exact heap order, same complete triangular supports as FMASR3D.solve.

    Return (T, policy), where policy[z,y,x] is the unit direction of the
    winning barycentric predecessor from this node towards the zero set.
    It is zero on that set. Use direction='to_source' for downstream paths
    from the inlet toward an outlet mask. This method always uses a heap.
    """
    r = solver.radius
    shape = solver.speed.shape
    mask = np.asarray(source_mask, dtype=bool)
    if mask.shape != shape or not mask.any():
        raise ValueError("source_mask must match the grid and contain a source")
    state = np.pad(np.zeros(shape, dtype=np.int8), r, constant_values=-1)
    speed = np.pad(solver.speed, r).ravel()
    axis = np.pad(solver.axis, ((r, r), (r, r), (r, r), (0, 0))).reshape(-1, 3)
    seeds = np.flatnonzero(np.pad(mask, r))
    if solver._groups is None:
        groups = np.empty(0, np.int32)
        incidence = _ordered_rings(solver, state.shape)
    else:
        groups = np.pad(solver._groups, r).ravel()
        incidence = _adaptive_incidence(solver, state.shape)
    time, policy, lengths = _march(speed, axis, state.ravel(), seeds, groups, *incidence,
                                  solver.parallel, solver.transverse, solver.drift)
    T = time.reshape(state.shape)[r:-r, r:-r, r:-r].copy()
    if not np.all(np.isfinite(T)):
        raise FloatingPointError("unresolved nodes; check metric scale and mask")
    solver.last_step_length = lengths.reshape(state.shape)[r:-r, r:-r, r:-r].copy()
    return T, policy.reshape(state.shape+(3,))[r:-r, r:-r, r:-r].copy()
