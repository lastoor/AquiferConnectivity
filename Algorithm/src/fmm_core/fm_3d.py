"""3-D Randers fast marching and downstream Zermelo layer updates.

Array indices are (z, y, x); physical vectors, spacings and offsets are
(x, y, z). The static solver uses complete triangular fans, not a 26-edge
Dijkstra graph. The slab solver requires a separate progress hypothesis.
"""
from __future__ import annotations

import heapq
import math
from itertools import product

import numpy as np


def _field(W, spacing):
    W = np.asarray(W, dtype=float)
    if W.ndim != 4 or W.shape[-1] != 3 or min(W.shape[:-1]) < 1:
        raise ValueError("W must have shape (nz, ny, nx, 3)")
    if not np.isfinite(W).all():
        raise ValueError("W must be finite")
    step = np.asarray(spacing, dtype=float)
    if step.shape != (3,) or not np.isfinite(step).all() or np.any(step <= 0):
        raise ValueError("spacing must be a positive finite (dx, dy, dz)")
    return W, step


def _interpolate(layer, y, z, boundary):
    """Positive bilinear interpolation, avoiding 0 * infinity at unreachable nodes."""
    nz, ny = layer.shape
    if boundary == "periodic":
        y, z = y % ny, z % nz
        outside = False
    else:
        outside = ((y < 0) | (z < 0) | (y > ny - 1) | (z > nz - 1))
        y, z = np.clip(y, 0, ny - 1), np.clip(z, 0, nz - 1)
    iy, iz = np.floor(y).astype(int), np.floor(z).astype(int)
    fy, fz = y - iy, z - iz
    value = np.zeros_like(y)
    for j, k in product(range(2), repeat=2):
        w = (fy if j else 1 - fy) * (fz if k else 1 - fz)
        cost = layer[(iz + k) % nz, (iy + j) % ny]
        value += np.multiply(w, cost, out=np.zeros_like(w), where=w > 0)
    if boundary == "reject":
        value[outside] = np.inf
    return value


def _unit_controls(n):
    """Six axial controls plus equal-area spiral samples on the unit sphere."""
    if not isinstance(n, (int, np.integer)) or n < 6:
        raise ValueError("n_controls must be an integer >= 6")
    axes = np.vstack([np.eye(3), -np.eye(3)])
    if n == 6:
        return axes
    k = np.arange(n - 6)
    x = 1 - (2 * k + 1) / (n - 6)
    theta = k * (math.pi * (3 - math.sqrt(5)))
    r = np.sqrt(1 - x * x)
    return np.vstack([axes, np.column_stack([x, r * np.cos(theta), r * np.sin(theta)])])


def solve_conic_slab_3d(W, *, spacing=(1., 1., 1.), self_speed=0., n_controls=64,
                        boundary="reject", terminal=None):
    """Cost to the entire last x-plane for a strictly downstream control problem.

    W is nodal pore velocity. A particle may move with velocity W + s*u for
    unit u, s=self_speed (scalar or nodal). For s>0 only the fast branch
    (W+s*u).u > 0 is used. The finite action set is a discretization, not
    a sharp complexity construction or a general mixed-wind solver. For s=0
    this is a semi-Lagrangian approximation to steady pure advection.

    Require W_x>0 and s<=W_x. Boundary 'reject' discards departures outside
    the transverse grid, 'edge' extends nearest transverse values constantly,
    and 'periodic' uses nonduplicated grids. In 'reject' mode +inf means no
    finite discrete action: every positive-weight interpolation vertex must
    remain viable. Repeated interpolation spreads the support and can return
    +inf even if the exact characteristic stays inside. Use no-flow-consistent
    nodal velocities at walls, or choose a physically appropriate extension.
    The optional terminal cost is finite with shape (nz, ny).
    """
    W, step = _field(W, spacing)
    dx, dy, dz = step
    if boundary not in ("edge", "periodic", "reject"):
        raise ValueError("boundary must be 'edge', 'reject' or 'periodic'")
    s = np.broadcast_to(np.asarray(self_speed, dtype=float), W.shape[:-1])
    if not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("self_speed must be finite and nonnegative")
    if np.any(W[..., 0] <= 0) or np.any(W[..., 0] < s):
        raise ValueError("downstream sweep requires W_x > 0 and self_speed <= W_x")
    nz, ny, nx = s.shape
    if terminal is None:
        terminal = np.zeros((nz, ny))
    terminal = np.asarray(terminal, dtype=float)
    if terminal.shape != (nz, ny) or not np.isfinite(terminal).all():
        raise ValueError("terminal must be a finite (nz, ny) array")
    controls = _unit_controls(n_controls)
    if not np.any(s):
        controls = controls[:1]
    z, y = np.indices((nz, ny), dtype=float)
    T = np.full(s.shape, np.inf)
    T[..., -1] = terminal
    for i in range(nx - 2, -1, -1):
        wind = W[..., i, :]
        for u in controls:
            v = wind + s[..., i, None] * u
            valid = (v[..., 0] > 0) & ((s[..., i] == 0) | (v @ u > 0))
            dt = np.divide(dx, v[..., 0], out=np.zeros_like(y), where=valid)
            yy = y + dt * v[..., 1] / dy
            zz = z + dt * v[..., 2] / dz
            value = dt + _interpolate(T[..., i + 1], yy, zz, boundary)
            np.minimum(T[..., i], value, out=T[..., i], where=valid)
    return T


def _cube(radius):
    """Primitive rays through unit triangles on the six faces of [-R,R]^3."""
    r = radius
    faces = []
    for d, sign in product(range(3), (-1, 1)):
        for u, v in product(range(-r, r), repeat=2):
            def point(i, j):
                a = [u + i, v + j]
                a.insert(d, sign * r)
                g = math.gcd(*a)
                return tuple(x // g for x in a)
            a, b, c, e = point(0, 0), point(1, 0), point(0, 1), point(1, 1)
            # Diagonal from near to far corner in each octant.
            if (u >= 0) == (v >= 0):
                faces.extend([(a, b, e), (a, c, e)])
            else:
                faces.extend([(b, a, c), (b, e, c)])
    return np.asarray(faces, dtype=int)


def _certificate(faces, step, parallel, transverse, drift, max_speed, *, scaled=True):
    """Uniform lower bound on every active-predecessor gap.

    For unit directions x,y, x'Ay >= mean(eigenvalues)*x.y - halfspread
    where A has extreme eigenvalues parallel^2 and transverse^2. If the
    bound is positive, summing over any conic combination and using the
    triangle inequality gives the same lower bound on x'Aw/||w||_A, after
    division by max(parallel, transverse). Subtract the drift bound. This
    certifies whole faces, unlike a pairwise F-acuteness test.
    """
    vectors = faces * step
    lengths = np.linalg.norm(vectors, axis=-1)
    unit = vectors / lengths[..., None]
    cosine = np.min(np.sum(unit * np.roll(unit, 1, axis=1), axis=-1))
    lo, hi = sorted([parallel, transverse])
    cross = .5 * ((hi**2 + lo**2) * cosine - (hi**2 - lo**2))
    # A second bound eventually succeeds even for a distant indicatrix
    # centre: F(w) >= m for unit w, and every supporting covector has norm
    # <= M. For unit w in a face cone and a unit vertex x, x.w >= cosine.
    m = lo * (1 - drift / parallel)
    M = hi + drift
    nearby = m - M * math.sqrt(max(0., 2 - 2 * cosine))
    if not scaled:
        return max(cross / hi - drift, nearby) * lengths.min() / max_speed
    # Use angles after metric scaling as a third bound. For unit v,w,
    # ||Av-Aw|| / ||Av+Aw|| <= cond(A) * tan(angle(v,w)/2).
    # When the right-hand side q<1, the scaled dot product is positive;
    # AM–GM then implies cos(angle(Av,Aw)) >= (1-q²)/(1+q²).
    # F subtracts a drift whose ratio to ||Av|| is at most drift/parallel.
    # Every unit direction inside the face cone has dot >= cosine with
    # each unit vertex, by the triangle inequality on the normalizer.
    q2 = (hi/lo)**2 * ((1.-cosine)/(1.+cosine))
    margin = (1.-q2)/(1.+q2) - drift/parallel
    scaled_angle = lo*margin if margin > 0. else -math.inf
    gap = max(cross / hi - drift, nearby, scaled_angle)
    return gap * lengths.min() / max_speed


def _face_tree(step, parallel, transverse, drift, max_speed, max_radius):
    """Create a finite binary hierarchy with an orientation-free leaf bound.

    Bisect the largest physical angle with the primitive ray of the sum.
    The two subcones cover their parent exactly. Adjacent cells need not
    choose the same depth: this is a cover, not a conforming FE mesh.
    Return None to request the original certified cube if that hierarchy
    would exceed the radius budget. No uncertified leaves are used.
    """
    faces, parents, leaves = [], [], []

    def grow(tri, parent):
        index = len(faces)
        faces.append(tri)
        parents.append(parent)
        gap = _certificate(tri[None], step, parallel, transverse, abs(drift), max_speed)
        if gap > 0. and math.isfinite(gap):
            leaves.append(gap)
            return True
        leaves.append(0.)
        v = tri * step
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        i = np.argmin(np.sum(v * np.roll(v, -1, axis=0), axis=1))
        p, q, r = np.roll(tri, -i, axis=0)
        mid = p + q
        mid //= math.gcd(*mid)
        if np.max(np.abs(mid)) > max_radius:
            return False
        return (grow(np.array([p, r, mid]), index) and
                grow(np.array([mid, r, q]), index))

    if not all(grow(tri, -1) for tri in _cube(1)):
        return None
    return np.array(faces), np.array(parents), np.array(leaves)


def _local_failures(unit, cosines, axes, a, b, drift, margin):
    """Strict support test for a whole Randers face, not pairwise F-acuteness.

    Write B = b² I + (a²-b²) ee', A = sqrt(B), and F(w)s = |Aw|-c e'w.
    For unit rays x_i put m_i=|Ax_i| and d_i=c e'x_i / m_i. Require
      (x_i' B x_j)/(m_i m_j) >= max(0,d_i,d_j) + margin
    for each pair, including the diagonals. For w = sum t_j x_j with
    t_j >= 0, summing over j and using |Aw| <= sum t_j m_j gives
      s grad F(w)' x_i >= m_i * margin.
    The nonnegative threshold matters when d_i<0. Rescaling each x_i
    back to a physical lattice ray preserves positivity. By stationarity
    and homogeneity the active label gap is precisely grad F(w)' ray_i.
    """
    proj = np.einsum("ij,kj->ik", unit, axes)
    delta = a*a - b*b
    m = np.sqrt(b*b + delta*proj*proj)
    rhs = np.maximum(drift*proj, 0.) + margin*m
    ok = np.all(m >= rhs, axis=0)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cross = b*b*cosines[i] + delta*proj[i]*proj[j]
        ok &= cross >= np.maximum(rhs[i]*m[j], rhs[j]*m[i])
    return ~ok


def _adaptive_cover(tree, axis, step, a, b, drift, max_speed):
    """Share incidences only for exactly equal split decisions, never bin e."""
    faces, parents, leaf_gaps = tree
    physical = faces * step
    unit = physical / np.linalg.norm(physical, axis=2, keepdims=True)
    cosines = np.sum(unit * np.roll(unit, -1, axis=1), axis=2)
    # A fixed positive safety margin, not a claim of interval arithmetic.
    margin = 1.e-3
    internal = np.flatnonzero(leaf_gaps == 0.)
    gap = leaf_gaps[leaf_gaps > 0.].min()
    if len(internal):
        gap = min(gap, margin*min(a, b)*min(step)/max_speed)
    # A packed signature contains only bits for non-leaf triangles.
    axes = axis.reshape(-1, 3)
    packed = np.zeros((len(axes), (len(internal)+7)//8), np.uint8)
    for begin in range(0, len(axes), 32768):
        e = axes[begin:begin+32768]
        # Tree order is preorder. Only children of failed faces need testing.
        failed = {-1: np.arange(len(e))}
        for bit, face in enumerate(internal):
            node = failed[parents[face]]
            if len(node):
                bad = _local_failures(unit[face], cosines[face], e[node], a, b,
                                      drift, margin)
                node = node[bad]
                packed[begin+node, bit//8] |= np.uint8(1 << (bit % 8))
            failed[face] = node
    # Compact the split decisions before building the full face masks.
    if len(internal):
        keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        _, first, groups = np.unique(keys, return_index=True, return_inverse=True)
        bits = np.unpackbits(packed[first], axis=1, bitorder="little")
    else:
        groups = np.zeros(len(axes), np.int32)
        bits = np.zeros((1, 0), np.uint8)
    split = np.zeros((len(bits), len(faces)), bool)
    split[:, internal] = bits[:, :len(internal)]
    active = split[:, parents]
    active[:, parents == -1] = True
    active &= ~split
    used = active.any(axis=0)
    return faces[used], active[:, used], groups.astype(np.int32).reshape(axis.shape[:-1]), gap


def _member_mask(active, faces, supports):
    """Map undirected face membership onto each rotated subface incidence."""
    width = supports.shape[1]
    if width == 3:
        return np.tile(active, (1, 3))
    lookup = {tuple(map(tuple, off)): i for i, off in enumerate(supports)}
    result = np.zeros((len(active), len(supports)), bool)
    for k, face in enumerate(faces):
        for i in range(3):
            p = tuple(face[i])
            if width == 1:
                result[:, lookup[(p,)]] |= active[:, k]
            else:
                q = tuple(face[(i+1) % 3])
                result[:, lookup[(p, q)]] |= active[:, k]
                result[:, lookup[(q, p)]] |= active[:, k]
    return result


def _incidences(faces):
    """All nonempty simplex supports, once for each possible last accepted ray."""
    rays = np.unique(faces.reshape(-1, 3), axis=0)
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    # A nonconforming angular cover can have open links. Deduplicate both
    # orientations even for an edge belonging to a single triangle.
    edges = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
    triangles = np.concatenate([np.roll(faces, i, axis=1) for i in range(3)])
    return rays[:, None], edges, triangles


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _support_minimum(offsets, labels, axis, speed, parallel, transverse, drift):
    """Analytic interior minimizer per support; smaller supports are tested separately.

    In metric-scaled coordinates minimize ||p + D t|| + z0 + dz.t, subject
    to barycentric positivity. At a stationary point r=||p+D t|| and
    t = -(D'D)^-1 (D'p + r dz). Orthogonal splitting determines r. A
    singular or noninterior stationary point cannot improve the subfaces.
    """
    longitudinal = np.sum(offsets * axis[:, None, :], axis=2)
    points = (transverse * offsets +
              (parallel - transverse) * longitudinal[..., None] * axis[:, None, :])
    points /= speed[:, None, None]
    z = labels - drift * longitudinal / speed[:, None]
    p = points[:, 0]
    if points.shape[1] == 1:
        return np.linalg.norm(p, axis=1) + z[:, 0]
    D = points[:, 1:] - p[:, None, :]
    G = D @ D.transpose(0, 2, 1)
    dz = z[:, 1:] - z[:, :1]
    a = np.sum(D * p[:, None, :], axis=2)
    if points.shape[1] == 2:
        inv = 1 / G
    else:
        det = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2
        if np.any(det <= 0):
            raise FloatingPointError("ill-conditioned triangular metric")
        inv = G[:, ::-1, ::-1].copy()
        inv[:, 0, 1] *= -1
        inv[:, 1, 0] *= -1
        inv /= det[:, None, None]
    t0 = -np.sum(inv * a[:, None, :], axis=2)
    slope = np.sum(inv * dz[:, None, :], axis=2)
    denom = 1 - _dot(slope, dz)
    residual = p + np.sum(D * t0[..., None], axis=1)
    r = np.sqrt(_dot(residual, residual) / np.where(denom > 0, denom, 1.))
    t = t0 - r[:, None] * slope
    valid = (denom > 0) & (np.min(t, axis=1) > 0) & (np.sum(t, axis=1) < 1)
    return np.where(valid, z[:, 0] + r + _dot(t, dz), np.inf)


class FMASR3D:
    """Static 3-D isotropic or velocity-aligned Randers Hopf-Lax solver.

    At each node F(v) = (sqrt(a²(e.v)² + b²|v_perp|²) - c e.v) / speed
    with e parallel to W, a=(back_factor+1)/2, b=1/perp_ratio and
    c=(back_factor-1)/2. 'from_source' reverses F for outward marching.
    stencil="uniform" shares the legacy certified cube fan across all nodes.
    stencil="adaptive" prunes a primitive mediant hierarchy using the local
    Randers axis; failure to build the hierarchy within max_radius triggers
    a certified uniform fallback or an error, never an uncertified update.
    radius and face_count are maxima. stencil_stats reports node averages.

    solve(mask) imposes zero at mask nodes and uses no exterior neighbors.
    solve() imposes zero on the first exterior stencil collar instead.
    No internal obstacles are inferred. The result is a value field, not
    an advective particle trajectory. Inspect queue_used: 'bucket' uses
    direct-index unsorted buckets; excessive ranges fall back to 'heap'.
    """

    def __init__(self, W, *, spacing=(1., 1., 1.), direction="from_source",
                 perp_ratio=.5, back_factor=2., isotropic_only=False,
                 min_speed=None, max_radius=8, queue="bucket", stencil="uniform"):
        W, self.spacing = _field(W, spacing)
        if direction not in ("from_source", "to_source"):
            raise ValueError("direction must be 'from_source' or 'to_source'")
        if queue not in ("bucket", "heap"):
            raise ValueError("queue must be 'bucket' or 'heap'")
        if not isinstance(max_radius, (int, np.integer)) or max_radius < 1:
            raise ValueError("max_radius must be a positive integer")
        if not 0 < perp_ratio <= 1 or not np.isfinite(back_factor) or back_factor < 1:
            raise ValueError("require 0 < perp_ratio <= 1 and finite back_factor >= 1")
        self.queue = queue
        self.speed = np.linalg.norm(W, axis=-1)
        if not np.isfinite(self.speed).all():
            raise ValueError("velocity norm overflow")
        self.axis = np.divide(W, self.speed[..., None],
                              out=np.zeros_like(W), where=self.speed[..., None] > 0)
        if min_speed is not None:
            if not math.isfinite(min_speed) or min_speed <= 0:
                raise ValueError("min_speed must be positive and finite")
            self.axis[self.speed == 0] = (1., 0., 0.)
            self.speed = np.maximum(self.speed, min_speed)
        if np.any(self.speed <= 0):
            raise ValueError("zero speed: supply an explicit positive min_speed to regularize")
        self.parallel = 1. if isotropic_only else .5 * (back_factor + 1)
        self.transverse = 1. if isotropic_only else 1. / perp_ratio
        self.drift = 0. if isotropic_only else .5 * (back_factor - 1)
        if direction == "from_source":
            self.drift = -self.drift
        if stencil not in ("uniform", "adaptive"):
            raise ValueError("stencil must be 'uniform' or 'adaptive'")
        self.stencil = stencil
        self.last_step_length = None
        speed_max = float(self.speed.max())
        tree = None
        self._groups = self._active = None
        if stencil == "adaptive":
            tree = _face_tree(self.spacing, self.parallel, self.transverse, self.drift,
                              speed_max, max_radius)
        if tree is not None:
            faces, self._active, self._groups, gap = _adaptive_cover(
                tree, self.axis, self.spacing, self.parallel, self.transverse,
                self.drift, speed_max)
        else:
            # Preserve the original default stencil and all legacy labels.
            # A failed adaptive hierarchy can fall back only to a certified fan.
            for scaled in (False, True):
                for radius in range(1, max_radius + 1):
                    faces = _cube(radius)
                    gap = _certificate(faces, self.spacing, self.parallel, self.transverse,
                                       abs(self.drift), speed_max, scaled=scaled)
                    if np.isfinite(gap) and gap > 0:
                        break
                else:
                    continue
                break
            else:
                raise ValueError("cannot certify a causal fan; increase max_radius or reduce "
                                 "anisotropy / grid aspect ratio")
        if not np.isfinite(gap) or gap <= 0:
            raise FloatingPointError("nonpositive numerical support gap")
        self._faces = faces
        self.radius = int(np.max(np.abs(faces)))
        self._supports = _incidences(faces)
        self.bucket_width = .5 * gap  # slack against roundoff
        if self._active is None:
            counts = np.array([len(faces)])
            freq = np.array([self.speed.size])
            ray_counts = np.array([len(self._supports[0])])
        else:
            counts = self._active.sum(axis=1)
            freq = np.bincount(self._groups.ravel())
            ray_counts = _member_mask(self._active, faces, self._supports[0]).sum(axis=1)
        self.face_count = int(counts.max())
        self.stencil_stats = dict(
            min_faces=int(counts.min()), max_faces=self.face_count,
            mean_faces=float(np.average(counts, weights=freq)),
            mean_rays=float(np.average(ray_counts, weights=freq)),
            max_ray_length=float(np.linalg.norm(faces*self.spacing, axis=2).max()),
            distinct_fans=len(counts), min_gap=float(gap),
            fallback_nodes=self.speed.size if stencil == "adaptive" and tree is None else 0,
        )

        # A monotone axial path reaches any source, or an exterior node,
        # for at most this cost. Allocate O(N) bucket slots or use a heap.
        max_cost = ((np.array(self.speed.shape[::-1]) @ self.spacing) *
                    (max(self.parallel, self.transverse) + abs(self.drift)) /
                    self.speed.min())
        levels = max_cost / self.bucket_width
        self.queue_used = ("bucket" if queue == "bucket" and
                           levels < max(1024, 8 * self.speed.size) else "heap")
        self._levels = math.ceil(levels) + 2 if self.queue_used == "bucket" else 0

    @classmethod
    def from_velocity_field(cls, W_field, **kwargs):
        """Build a solver from physical nodal velocity W_field[nz,ny,nx,3]."""
        return cls(W_field, **kwargs)

    def faces_at(self, index):
        """Integer xyz offsets of all triangles for one (z,y,x) node."""
        node = np.asarray(index)
        if node.shape != (3,) or not np.issubdtype(node.dtype, np.integer):
            raise ValueError("index must be an integer (z, y, x) triple")
        if np.any(node < 0) or np.any(node >= self.speed.shape):
            raise IndexError("node outside solver grid")
        if self._groups is None:
            return self._faces.copy()
        return self._faces[self._active[self._groups[tuple(node)]]]

    def solve(self, source_mask=None):
        """Return T[nz,ny,nx]. A bucket is an ordering device, not rounding."""
        r = self.radius
        shape = self.speed.shape
        if source_mask is None:
            source = np.pad(np.zeros(shape, dtype=bool), r, constant_values=True)
        else:
            source = np.asarray(source_mask, dtype=bool)
            if source.shape != shape or not source.any():
                raise ValueError("source_mask must match the grid and contain a source")
            source = np.pad(source, r)
        speed = np.pad(self.speed, r).ravel()
        axis = np.pad(self.axis, ((r, r), (r, r), (r, r), (0, 0))).reshape(-1, 3)
        strides = np.array([1, source.shape[2], source.shape[2] * source.shape[1]])
        dims = np.array(shape[::-1])
        ranks = np.full(source.size, -1, dtype=int)
        T = np.full(source.size, np.inf)
        seeds = np.flatnonzero(source)
        T[seeds] = 0.
        dense = self.queue_used == "bucket"
        buckets = [None] * self._levels if dense else {}
        buckets[0] = set(seeds.tolist())
        keys = [0]

        def key(cost):
            return math.floor(cost / self.bucket_width) if dense else cost

        def events():
            if dense:
                for group in buckets:
                    if group:
                        yield group
            else:
                while keys:
                    yield buckets.pop(heapq.heappop(keys))

        def relax(targets, costs):
            improve = costs < T[targets]
            for index, cost in zip(targets[improve].tolist(), costs[improve].tolist()):
                previous = T[index]
                if cost >= previous:
                    continue
                new_key = key(cost)
                if dense and new_key >= self._levels:
                    continue  # larger than the known axial-path upper bound
                if np.isfinite(previous):
                    old_key = key(previous)
                    if old_key == new_key:
                        T[index] = cost
                        continue
                    buckets[old_key].remove(index)
                if dense:
                    if buckets[new_key] is None:
                        buckets[new_key] = set()
                elif new_key not in buckets:
                    buckets[new_key] = set()
                    heapq.heappush(keys, new_key)
                buckets[new_key].add(index)
                T[index] = cost

        supports = [(o[:, 0], o @ strides, o * self.spacing) for o in self._supports]
        groups = None if self._groups is None else np.pad(self._groups, r).ravel()
        masks = ([None]*3 if groups is None else
                 [_member_mask(self._active, self._faces, s) for s in self._supports])
        count = 0
        for group in events():
            accepted = np.fromiter(group, dtype=int)
            if accepted.size == 0:
                continue
            ranks[accepted] = np.arange(count, count + accepted.size)
            count += accepted.size
            xyz = np.column_stack(np.unravel_index(accepted, source.shape))[:, ::-1]
            # Enumerate each support only when its last vertex settles. The
            # positive margin excludes a dependency inside the current bucket.
            for (first, flat, physical), mask in zip(supports, masks):
                chunk = max(1, 65536 // len(first))
                for start in range(0, accepted.size, chunk):
                    origins = xyz[start:start+chunk, None, :] - first
                    valid = ((origins >= r) & (origins < dims + r)).all(axis=2)
                    row, face = np.nonzero(valid)
                    node = origins[row, face] @ strides
                    pending = ranks[node] < 0
                    if mask is not None:
                        pending &= mask[groups[node], face]
                    node, face = node[pending], face[pending]
                    if not node.size:
                        continue
                    support = node[:, None] + flat[face]
                    if flat.shape[1] > 1:
                        first_rank = ranks[support[:, :1]]
                        others = ranks[support[:, 1:]]
                        last = ((others >= 0) & (others < first_rank)).all(axis=1)
                        support, node, face = support[last], node[last], face[last]
                        if not node.size:
                            continue
                    labels = T[support]
                    costs = _support_minimum(physical[face], labels, axis[node],
                                             speed[node], self.parallel,
                                             self.transverse, self.drift)
                    if np.any(costs <= labels.max(axis=1)):
                        raise FloatingPointError("loss of numerical causality in Hopf-Lax update")
                    relax(node, costs)

        result = T.reshape(source.shape)[r:-r, r:-r, r:-r].copy()
        if not np.isfinite(result).all():
            raise FloatingPointError("unresolved nodes; check metric scale and mask")
        return result

    def solve_with_policy(self, source_mask):
        """Return (T, unit_predecessor_directions) using the compiled heap.

        Requires Numba, and an explicit source mask. The compiled variant
        uses a binary heap even when solve() would choose direct buckets.
        Use direction="to_source" to follow a downstream path to an outlet.
        last_step_length records the physical norm of the winning weighted
        predecessor offset (zero at sources), not an integrated trajectory.
        """
        from .march_policy_3d import solve_with_policy

        return solve_with_policy(self, source_mask)

    def solve_escape_time(self):
        """Escape to the zero-valued exterior collar of the box."""
        return self.solve()
