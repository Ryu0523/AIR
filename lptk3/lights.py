"""Light models of lptk3, in Blender (Cycles) units, unit strength, white.

A light is a dict:
  {'name': str, 'type': 'point' | 'spot' | 'area' | 'sun' | 'emitter', ...}
  point : location [x,y,z], radius (m, default 0: a sphere light of that radius)
  spot  : location, direction (where it points), spot_size (full cone angle, rad), spot_blend (0..1), radius
  area  : location (centre), direction (the side it emits to), size [sx, sy] (m), shape 'rect' | 'disk',
          xaxis (optional, direction of sx; default any axis perpendicular to direction)
  sun   : direction (the direction light travels), angle (full angular diameter, rad; default 0.00918 = 0.526 deg)
  emitter: objects [names] (or faces [indices]): those surfaces emit radiance = strength (Emission node strength)
  world : uniform world radiance (handled by the gather: rays that leave the scene)
Unit strength: 1 W (point, spot, area), 1 W/m^2 (sun), emission strength 1 (emitter), world strength 1.
Cycles conventions used (checked against Cycles renders in tests): point / spot intensity P / (4 pi) W/sr; area
radiance P / (pi A), one-sided; emitter radiance = strength, both sides; sun irradiance = strength on a surface facing
it.
"""
import math
import numpy as np


def _frame(z, xaxis=None):
    z = np.asarray(z, np.float64); z = z / np.linalg.norm(z)
    if xaxis is None:
        a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    else:
        a = np.asarray(xaxis, np.float64)
    x = a - (a @ z) * z; x /= np.linalg.norm(x)
    return x, np.cross(z, x), z


def _cone_dirs(axis, half, k, n, rng):
    """n directions uniform in solid angle within a cone of half-angle half around axis, per receiver (k, n, 3)"""
    x, y, z = _frame(axis)
    u1, u2 = rng.random((k, n)), rng.random((k, n))
    cz = 1 - u1 * (1 - math.cos(half))
    sz = np.sqrt(np.maximum(0, 1 - cz * cz)); ph = 2 * np.pi * u2
    return (sz * np.cos(ph))[..., None] * x + (sz * np.sin(ph))[..., None] * y + cz[..., None] * z


def spot_factor(cosang, spot_size, blend):
    ca = math.cos(spot_size / 2)
    smooth = (1 - ca) * blend
    f = np.where(cosang > ca, 1.0, 0.0)
    if smooth > 0:
        t = np.clip((cosang - ca) / smooth, 0, 1)
        f = f * np.where(cosang - ca < smooth, t * t * (3 - 2 * t), 1.0)
    return f


def sample_light(sc, L, P, N, n, rng):
    """per receiver: n sample directions (k,n,3), distances (k,n) and contributions to E/pi before visibility (k,n);
    E/pi = mean over the n samples of contrib * visible."""
    k = len(P)
    t = L['type']
    if t in ('point', 'spot'):
        c = np.asarray(L['location'], np.float64)
        r = float(L.get('radius', 0.0))
        if r > 0:  # points on the sphere's disc facing the receiver (approximation of a sphere light)
            dc = c - P; dn = dc / np.linalg.norm(dc, axis=1, keepdims=True)
            a = np.where(np.abs(dn[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
            tx = np.cross(dn, a); tx /= np.linalg.norm(tx, axis=1, keepdims=True); ty = np.cross(dn, tx)
            rr = r * np.sqrt(rng.random((k, n))); ph = 2 * np.pi * rng.random((k, n))
            Q = c + (rr * np.cos(ph))[..., None] * tx[:, None] + (rr * np.sin(ph))[..., None] * ty[:, None]
        else:
            Q = np.broadcast_to(c, (k, n, 3))
        v = Q - P[:, None]
        d = np.linalg.norm(v, axis=-1); w = v / np.maximum(d, 1e-12)[..., None]
        cosr = np.maximum((w * N[:, None]).sum(-1), 0)
        I = 1.0 / (4 * np.pi)
        if t == 'spot':
            ax = np.asarray(L['direction'], np.float64); ax /= np.linalg.norm(ax)
            I = I * spot_factor((-w * ax).sum(-1), float(L.get('spot_size', math.radians(45))), float(L.get('spot_blend', 0.15)))
        return w, d, I * cosr / np.maximum(d * d, 1e-12) / np.pi
    if t == 'area':
        c = np.asarray(L['location'], np.float64)
        x, y, z = _frame(L['direction'], L.get('xaxis'))
        sx, sy = (L['size'] if np.ndim(L['size']) else (L['size'], L['size']))
        if L.get('shape', 'rect') == 'disk':
            rr = np.sqrt(rng.random((k, n))); ph = 2 * np.pi * rng.random((k, n))
            a, b = 0.5 * sx * rr * np.cos(ph), 0.5 * sy * rr * np.sin(ph); A = np.pi * sx * sy / 4
        else:
            m = int(round(math.sqrt(n)))  # stratified
            g = (np.arange(n) % m + rng.random((k, n))) / m, (np.arange(n) // m + rng.random((k, n))) / max(1, math.ceil(n / m))
            a, b = (g[0] - 0.5) * sx, (g[1] - 0.5) * sy; A = sx * sy
        Q = c + a[..., None] * x + b[..., None] * y
        v = Q - P[:, None]
        d = np.linalg.norm(v, axis=-1); w = v / np.maximum(d, 1e-12)[..., None]
        cosr = np.maximum((w * N[:, None]).sum(-1), 0)
        cosl = np.maximum((-w * z).sum(-1), 0)          # emits towards +direction
        Lr = 1.0 / (np.pi * A)
        return w, d, Lr * cosr * cosl * A / np.maximum(d * d, 1e-12) / np.pi
    if t == 'sun':
        dl = -np.asarray(L['direction'], np.float64); dl /= np.linalg.norm(dl)
        w = _cone_dirs(dl, 0.5 * float(L.get('angle', 0.00918)), k, n, rng)
        cosr = np.maximum((w * N[:, None]).sum(-1), 0)
        return w, np.full((k, n), 1e30), cosr / np.pi
    if t == 'emitter':
        faces = L.get('_faces')
        if faces is None:
            faces = np.nonzero(np.isin(sc.obj, [sc.names.index(o) for o in L['objects']]))[0] if 'objects' in L else np.asarray(L['faces'])
            L['_faces'] = faces
        A = sc.Af[faces]; cdf = np.cumsum(A) / A.sum(); At = A.sum()
        fi = faces[np.searchsorted(cdf, rng.random((k, n)))]
        u, v_ = rng.random((k, n)), rng.random((k, n))
        sw = u + v_ > 1; u = np.where(sw, 1 - u, u); v_ = np.where(sw, 1 - v_, v_)
        V0, V1, V2 = sc.V[sc.F[fi, 0]], sc.V[sc.F[fi, 1]], sc.V[sc.F[fi, 2]]
        Q = V0 + u[..., None] * (V1 - V0) + v_[..., None] * (V2 - V0)
        v = Q - P[:, None]
        d = np.linalg.norm(v, axis=-1); w = v / np.maximum(d, 1e-12)[..., None]
        cosr = np.maximum((w * N[:, None]).sum(-1), 0)
        cosl = np.abs((w * sc.Nf[fi]).sum(-1))           # both sides emit
        return w, d, cosr * cosl * At / np.maximum(d * d, 1e-12) / np.pi  # radiance 1
    raise ValueError('light type ' + t)
