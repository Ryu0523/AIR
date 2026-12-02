"""Light models of lptk4 on the GPU, Blender (Cycles) units, unit strength, white.

A light is a dict {'name', 'type', ...}:
  point : location, radius (m, default 0)
  spot  : location, direction (where it points), spot_size (full cone angle, rad), spot_blend (0..1), radius
  area  : location (centre), direction (the side it emits to), size [sx, sy] (m), shape 'rect' | 'disk', xaxis
  sun   : direction (where the light travels), angle (full angular diameter, rad)
  tube  : location (centre), axis (direction of the tube), length (m), radius (m): a cylinder emitting from its side
  emitter: objects [names] or faces [indices] of the scene that emit radiance = strength (for checks with GT lights;
          agents do not declare scene objects as emitters, see STEP9_SEMANTIC_DESIGN.md)
Unit strength: 1 W (point, spot, area, tube), 1 W/m^2 (sun), emission strength 1 (emitter). Conventions as lptk3
(checked against Cycles there): point / spot intensity P / (4 pi); area and tube radiance P / (pi A), one side;
emitter radiance = strength, both sides; sun irradiance = strength on a surface facing it.

sample(sc, L, P, N, ul): receivers P (k,n,3) with normals N (k,3), random numbers ul shared by all receivers (n,3) or
each receiver's own (k,n,3) -> directions to the light w (k,n,3), distances (k,n), contributions to E / pi before
visibility (k,n). E/pi = mean(contrib * visible).
"""
import math
import torch

DEV = 'cuda'


def _v(a):
    return torch.as_tensor(a, dtype=torch.float32, device=DEV)


def frame(z, xaxis=None):
    z = _v(z); z = z / z.norm()
    if xaxis is None:
        a = _v([1.0, 0, 0]) if abs(float(z[0])) < 0.9 else _v([0, 1.0, 0])
    else:
        a = _v(xaxis)
    x = a - (a @ z) * z; x = x / x.norm()
    return x, torch.linalg.cross(z, x), z


def spot_factor(cosang, spot_size, blend):
    ca = math.cos(spot_size / 2)
    smooth = (1 - ca) * blend
    f = (cosang > ca).float()
    if smooth > 0:
        t = ((cosang - ca) / smooth).clamp(0, 1)
        f = f * torch.where(cosang - ca < smooth, t * t * (3 - 2 * t), torch.ones_like(t))
    return f


def _towards(Q, P, N):
    v = Q - P
    d = v.norm(dim=-1).clamp(min=1e-12)
    w = v / d[..., None]
    cosr = (w * N[:, None]).sum(-1).clamp(min=0)
    return w, d, cosr


def _per(a):
    """a per-sample random number, (n,) when shared by all receivers or (k,n) per receiver, as (1,n) or (k,n), so that
    it broadcasts against the receivers' (k,n,...)"""
    return a[None] if a.dim() == 1 else a


def sample(sc, L, P, N, ul):
    t = L['type']
    u0, u1 = _per(ul[..., 0]), _per(ul[..., 1])                              # (1,n) shared or (k,n) per receiver
    if t in ('point', 'spot'):
        c = _v(L['location'])
        r = float(L.get('radius', 0.0))
        if r > 0:   # points on the sphere's disc facing each receiver
            dc = c - P
            dn = dc / dc.norm(dim=-1, keepdim=True)
            a = torch.where(dn[..., :1].abs() < 0.9, _v([1.0, 0, 0]), _v([0, 1.0, 0]))
            tx = torch.linalg.cross(dn, a); tx = tx / tx.norm(dim=-1, keepdim=True); ty = torch.linalg.cross(dn, tx)
            rr = r * u0.sqrt(); ph = 2 * math.pi * u1
            Q = c + (rr * ph.cos())[..., None] * tx + (rr * ph.sin())[..., None] * ty
        else:
            Q = c.expand_as(P)
        w, d, cosr = _towards(Q, P, N)
        I = 1.0 / (4 * math.pi)
        if t == 'spot':
            ax = _v(L['direction']); ax = ax / ax.norm()
            I = I * spot_factor((-w * ax).sum(-1), float(L.get('spot_size', math.radians(45))), float(L.get('spot_blend', 0.15)))
        return w, d, I * cosr / (d * d) / math.pi
    if t == 'area':
        c = _v(L['location'])
        x, y, z = frame(L['direction'], L.get('xaxis'))
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        sx, sy = float(sz[0]), float(sz[1])
        if L.get('shape', 'rect') == 'disk':
            rr = u0.sqrt(); ph = 2 * math.pi * u1
            a, b = 0.5 * sx * rr * ph.cos(), 0.5 * sy * rr * ph.sin(); A = math.pi * sx * sy / 4
        else:
            a, b = (u0 - 0.5) * sx, (u1 - 0.5) * sy; A = sx * sy
        Q = c + a[..., None] * x + b[..., None] * y                              # (1,n,3) or (k,n,3)
        w, d, cosr = _towards(Q.expand_as(P), P, N)
        cosl = (-w * z).sum(-1).clamp(min=0)
        return w, d, cosr * cosl / (d * d) / (math.pi * math.pi)     # radiance P/(pi A) x solid angle A cosl/d^2: A cancels
    if t == 'sun':
        dl = -_v(L['direction']); dl = dl / dl.norm()
        x, y, z = frame(dl)
        half = 0.5 * float(L.get('angle', 0.00918))
        cz = 1 - u0 * (1 - math.cos(half)); sz_ = (1 - cz * cz).clamp(min=0).sqrt(); ph = 2 * math.pi * u1
        wd = (sz_ * ph.cos())[..., None] * x + (sz_ * ph.sin())[..., None] * y + cz[..., None] * z   # (1,n,3) or (k,n,3)
        w = wd.expand_as(P)
        cosr = (w * N[:, None]).sum(-1).clamp(min=0)
        return w, torch.full(P.shape[:2], 1e30, device=DEV), cosr / math.pi
    if t == 'tube':
        c = _v(L['location']); x, y, z = frame(L['axis'])
        ln, r = float(L['length']), float(L['radius'])
        s = (u0 - 0.5) * ln; ph = 2 * math.pi * u1
        nrm = ph.cos()[..., None] * x + ph.sin()[..., None] * y                   # (1,n,3) or (k,n,3) outward normals
        Q = c + s[..., None] * z + r * nrm
        A = 2 * math.pi * r * ln
        w, d, cosr = _towards(Q.expand_as(P), P, N)
        cosl = (-w * nrm).sum(-1).clamp(min=0)
        return w, d, cosr * cosl / (d * d) / (math.pi * math.pi)     # radiance P/(pi A) x solid angle A cosl/d^2: A cancels
    if t == 'emitter':
        faces = L.get('_faces_t')
        if faces is None:
            import numpy as np
            fa = (np.nonzero(np.isin(sc.obj, [sc.names.index(o) for o in L['objects']]))[0] if 'objects' in L
                  else np.asarray(L['faces']))
            faces = torch.as_tensor(fa, device=DEV, dtype=torch.int64); L['_faces_t'] = faces
        A = torch.as_tensor(sc.Af, device=DEV, dtype=torch.float32)[faces]
        cdf = torch.cumsum(A, 0) / A.sum(); At = float(A.sum())
        fi = faces[torch.clamp(torch.searchsorted(cdf, u0.contiguous()), max=len(faces) - 1)]     # (1,n) or (k,n)
        u, v = u1, _per(ul[..., 2])
        swp = u + v > 1; u = torch.where(swp, 1 - u, u); v = torch.where(swp, 1 - v, v)
        Fv = sc.Ft[fi]
        V0, V1, V2 = sc.Vt[Fv[..., 0]], sc.Vt[Fv[..., 1]], sc.Vt[Fv[..., 2]]
        Q = V0 + u[..., None] * (V1 - V0) + v[..., None] * (V2 - V0)            # (1,n,3) or (k,n,3)
        w, d, cosr = _towards(Q.expand_as(P), P, N)
        cosl = (w * sc.Nft[fi]).sum(-1).abs()
        return w, d, cosr * cosl * At / (d * d) / math.pi
    raise ValueError('light type ' + t)


def sample_rows(sc, lights, li, P, N, ul):
    """lights4.sample for receivers that each have their own light: li (m,) the index into lights of each row, P
    (m,n,3), N (m,3), ul (m,n,3) each row's own numbers. Area, point and spot lights in one pass per kind with the
    light's numbers gathered per row (the same operations per row, in the same order, as sample); other kinds light by
    light (STEP26 notes 2026-11-20 item B). Returns w (m,n,3), d (m,n), contrib (m,n)."""
    m, n = P.shape[0], P.shape[1]
    w = torch.zeros((m, n, 3), device=DEV); d = torch.zeros((m, n), device=DEV); con = torch.zeros((m, n), device=DEV)
    if not m:
        return w, d, con
    kinds = [L['type'] for L in lights]
    kind_t = torch.as_tensor([{'area': 0, 'point': 1, 'spot': 1}.get(k_, 2) for k_ in kinds], device=DEV)[li]
    # ---- area lights
    ia = (kind_t == 0).nonzero().squeeze(1)
    if len(ia):
        C, X, Y, Z, SX, SY, HX, HY, DK = [], [], [], [], [], [], [], [], []
        for L in lights:
            if L['type'] == 'area':
                x, y, z = frame(L['direction'], L.get('xaxis'))
                sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
                sx, sy = float(sz[0]), float(sz[1])
                C.append(_v(L['location'])); X.append(x); Y.append(y); Z.append(z)
                SX.append(sx); SY.append(sy); HX.append(0.5 * sx); HY.append(0.5 * sy); DK.append(L.get('shape', 'rect') == 'disk')
            else:
                z0 = torch.zeros(3, device=DEV)
                C.append(z0); X.append(z0); Y.append(z0); Z.append(z0); SX.append(0.0); SY.append(0.0); HX.append(0.0); HY.append(0.0); DK.append(False)
        l_ = li[ia]
        c = torch.stack(C)[l_][:, None]; x = torch.stack(X)[l_][:, None]; y = torch.stack(Y)[l_][:, None]; z = torch.stack(Z)[l_][:, None]
        f32 = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV)[l_][:, None]
        u0, u1 = ul[ia][..., 0], ul[ia][..., 1]
        rr = u0.sqrt(); ph = 2 * math.pi * u1
        a_d, b_d = f32(HX) * rr * ph.cos(), f32(HY) * rr * ph.sin()          # disk: 0.5 sx rr cos, as sample
        a_r, b_r = (u0 - 0.5) * f32(SX), (u1 - 0.5) * f32(SY)                 # rect
        dk = torch.tensor(DK, device=DEV)[l_][:, None]
        a = torch.where(dk, a_d, a_r); b = torch.where(dk, b_d, b_r)
        Q = c + a[..., None] * x + b[..., None] * y
        Pa = P[ia]
        w_, d_, cosr = _towards(Q.expand_as(Pa), Pa, N[ia])
        cosl = (-w_ * z).sum(-1).clamp(min=0)
        w[ia] = w_; d[ia] = d_; con[ia] = cosr * cosl / (d_ * d_) / (math.pi * math.pi)
    # ---- point and spot lights
    ip = (kind_t == 1).nonzero().squeeze(1)
    if len(ip):
        C, R, AX, SP, CA, SM, IS = [], [], [], [], [], [], []
        for L in lights:
            if L['type'] in ('point', 'spot'):
                C.append(_v(L['location'])); R.append(float(L.get('radius', 0.0)))
                if L['type'] == 'spot':
                    ax = _v(L['direction']); AX.append(ax / ax.norm())
                    ca = math.cos(float(L.get('spot_size', math.radians(45))) / 2)
                    sm_ = (1 - ca) * float(L.get('spot_blend', 0.15))
                    CA.append(ca); SM.append(sm_); SP.append(True)
                    IS.append(1.0 / sm_ if sm_ > 0 else 0.0)  # a division by a number is a product with its reciprocal (double)
                else:
                    AX.append(torch.zeros(3, device=DEV)); CA.append(0.0); SM.append(0.0); SP.append(False); IS.append(0.0)
            else:
                C.append(torch.zeros(3, device=DEV)); R.append(0.0); AX.append(torch.zeros(3, device=DEV)); CA.append(0.0); SM.append(0.0); SP.append(False); IS.append(0.0)
        l_ = li[ip]
        c = torch.stack(C)[l_][:, None]
        Pp, Np = P[ip], N[ip]
        r_ = torch.tensor(R, dtype=torch.float32, device=DEV)[l_][:, None]
        Q = c.expand_as(Pp)
        if bool((r_ > 0).any()):            # points on the sphere's disc facing each receiver, where the light has a radius
            dc = c - Pp
            dn = dc / dc.norm(dim=-1, keepdim=True)
            ref = torch.where(dn[..., :1].abs() < 0.9, _v([1.0, 0, 0]), _v([0, 1.0, 0]))
            tx = torch.linalg.cross(dn, ref); tx = tx / tx.norm(dim=-1, keepdim=True); ty = torch.linalg.cross(dn, tx)
            u0, u1 = ul[ip][..., 0], ul[ip][..., 1]
            rr = r_ * u0.sqrt(); ph = 2 * math.pi * u1
            Qs = c + (rr * ph.cos())[..., None] * tx + (rr * ph.sin())[..., None] * ty
            Q = torch.where((r_ > 0)[..., None], Qs, Q)
        w_, d_, cosr = _towards(Q, Pp, Np)
        I = 1.0 / (4 * math.pi)
        sp = torch.tensor(SP, device=DEV)[l_][:, None]
        if bool(sp.any()):
            ax = torch.stack(AX)[l_][:, None]
            ca = torch.tensor(CA, dtype=torch.float32, device=DEV)[l_][:, None]
            sm = torch.tensor(SM, dtype=torch.float32, device=DEV)[l_][:, None]
            cosang = (-w_ * ax).sum(-1)
            f = (cosang > ca).float()
            isv = torch.tensor(IS, dtype=torch.float32, device=DEV)[l_][:, None]
            t_ = ((cosang - ca) * isv).clamp(0, 1)          # as spot_factor's (cosang - ca) / smooth
            f2 = f * torch.where(cosang - ca < sm, t_ * t_ * (3 - 2 * t_), torch.ones_like(t_))
            f = torch.where(sm > 0, f2, f)
            Iv = torch.where(sp, I * f, torch.full_like(f, I))
            con[ip] = Iv * cosr / (d_ * d_) / math.pi
        else:
            con[ip] = I * cosr / (d_ * d_) / math.pi
        w[ip] = w_; d[ip] = d_
    # ---- other kinds: light by light
    io = (kind_t == 2).nonzero().squeeze(1)
    if len(io):
        for j in torch.unique(li[io]).tolist():
            rows = io[li[io] == j]
            w_, d_, c_ = sample(sc, lights[j], P[rows], N[rows], ul[rows])
            w[rows] = w_; d[rows] = d_; con[rows] = c_
    return w, d, con
