"""Optional Numba kernels for the local 3-D path optimizer (not the march)."""
import math

import numpy as np
from numba import njit


@njit(cache=True, inline='always')
def _component(W, i, j, k, x, y, z, c):
    """Trilinear component and transverse derivatives in unit grid coordinates."""
    a = (1.-x)*W[k, j, i, c]     + x*W[k, j, i+1, c]
    b = (1.-x)*W[k, j+1, i, c]   + x*W[k, j+1, i+1, c]
    d = (1.-x)*W[k+1, j, i, c]   + x*W[k+1, j, i+1, c]
    e = (1.-x)*W[k+1, j+1, i, c] + x*W[k+1, j+1, i+1, c]
    lo = (1.-y)*a + y*b
    hi = (1.-y)*d + y*e
    return (1.-z)*lo + z*hi, (1.-z)*(b-a) + z*(e-d), hi-lo


@njit(cache=True)
def _edge(wind, h, p, q, a, b, c, gradient):
    """Three-point Gauss surrogate and its gradient wrt (p_yz,q_yz)."""
    dx, dy, dz = q[0]-p[0], q[1]-p[1], q[2]-p[2]
    cost = py = pz = qy = qz = 0.
    if dx == 0. and dy == 0. and dz == 0.:
        return cost, py, pz, qy, qz
    delta = a*a - b*b
    for n in range(3):
        u = .5 + .5*math.sqrt(.6)*(n-1)
        wt = 4./9. if n == 1 else 5./18.
        x = (p[0] + u*dx)/h[0]
        y = (p[1] + u*dy)/h[1]
        z = (p[2] + u*dz)/h[2]
        i = min(max(int(x), 0), wind.shape[2]-2)
        j = min(max(int(y), 0), wind.shape[1]-2)
        k = min(max(int(z), 0), wind.shape[0]-2)
        wx, xy, xz = _component(wind, i, j, k, x-i, y-j, z-k, 0)
        wy, yy, yz = _component(wind, i, j, k, x-i, y-j, z-k, 1)
        wz, zy, zz = _component(wind, i, j, k, x-i, y-j, z-k, 2)
        s = math.sqrt(wx*wx + wy*wy + wz*wz)
        if s <= 0.:
            return np.inf, 0., 0., 0., 0.
        ex, ey, ez = wx/s, wy/s, wz/s
        t = ex*dx + ey*dy + ez*dz
        rx, ry, rz = dx-t*ex, dy-t*ey, dz-t*ez
        norm = math.sqrt((a*t)**2 + b*b*(rx*rx + ry*ry + rz*rz))
        f = (norm - c*t)/s
        cost += wt*f
        if gradient:
            # dF/dd = (b^2 d/norm + r e)/s and
            # dF/dW = r (d - t e)/s^2 - F e/s, r=delta t/norm - c.
            r = delta*t/norm - c
            gy, gz = (b*b*dy/norm + r*ey)/s, (b*b*dz/norm + r*ez)/s
            ux, uy, uz = (r*rx/s - f*ex)/s, (r*ry/s - f*ey)/s, (r*rz/s - f*ez)/s
            sy = (ux*xy + uy*yy + uz*zy)/h[1]
            sz = (ux*xz + uy*yz + uz*zz)/h[2]
            py += wt*((1.-u)*sy - gy)
            pz += wt*((1.-u)*sz - gz)
            qy += wt*(u*sy + gy)
            qz += wt*(u*sz + gz)
    return cost, py, pz, qy, qz


@njit(cache=True)
def objective(wind, h, path, a, b, c):
    grad = np.zeros((len(path), 2))
    total = 0.
    for i in range(1, len(path)):
        f, py, pz, qy, qz = _edge(wind, h, path[i-1], path[i], a, b, c, True)
        grad[i-1, 0] += py
        grad[i-1, 1] += pz
        grad[i, 0] += qy
        grad[i, 1] += qz
        total += f
    return total, grad[1:].ravel()


@njit(cache=True)
def corridor(wind, h, stations, a, b, c):
    """Least surrogate cost in a finite transverse tube, inlet fixed."""
    n, m = stations.shape[:2]
    parents = np.zeros((n, m), dtype=np.int64)
    values = np.full(m, np.inf)
    values[0] = 0.
    for i in range(1, n):
        new = np.full(m, np.inf)
        for j in range(m):
            q = stations[i, j]
            for k in range(m):
                if values[k] >= new[j]:
                    continue
                p = stations[i-1, k]
                if abs(p[1]-q[1]) > 3.*h[1] or abs(p[2]-q[2]) > 3.*h[2]:
                    continue
                cost = values[k] + _edge(wind, h, p, q, a, b, c, False)[0]
                if cost < new[j]:
                    new[j] = cost
                    parents[i, j] = k
        values = new
    j = np.argmin(values)
    if not np.isfinite(values[j]):
        return stations[:, 0].copy()
    result = np.empty((n, 3))
    for i in range(n-1, -1, -1):
        result[i] = stations[i, j]
        j = parents[i, j]
    return result
