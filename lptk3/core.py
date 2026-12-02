"""lptk3 core: measurements on known geometry from multi-view LDR photos (no Blender).

Units: everything is in photo-linear units at exposure 0 (sRGB-decoded 8-bit codes). A unit light gives, at a surface
point, an irradiance E; we store E / pi, so that a diffuse surface of albedo rho shows radiance rho * E / pi.

Texels: every triangle carries an n x n grid over its barycentric coordinates (b1, b2) in [0, 1)^2 (half of it is
unused); n = the triangle's longest edge over its texel size, and a triangle's texel size is the geometric mean of the
footprints of the photo pixels that land on it (so resolution follows how closely the photos see each surface, and
scales with the scene). Triangles no photo sees have n = 1. Only observed texels are stored (sorted ids).
"""
import os, json, math, time, hashlib
import numpy as np
import open3d as o3d
import torch

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def _t(a, dt=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=DEV)


def cosine_dirs(N, n, rng):
    """n cosine-weighted directions around each normal N (m,3) -> (m, n, 3), stratified in a sqrt(n) grid."""
    m = len(N)
    k = int(round(math.sqrt(n)))
    u1 = (np.arange(n) % k + rng.random((m, n))) / k
    u2 = (np.arange(n) // k + rng.random((m, n))) / max(1, int(math.ceil(n / k)))
    r, ph = np.sqrt(u1), 2 * np.pi * u2
    local = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(np.maximum(0, 1 - u1))], -1)
    a = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t = np.cross(N, a); t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(N, t)
    return local[..., :1] * t[:, None] + local[..., 1:2] * b[:, None] + local[..., 2:] * N[:, None]


class Scene:
    def __init__(self, scene_dir, verbose=True, glass=()):
        self.sd = scene_dir
        self.dir = os.path.join(scene_dir, 'lptk3')
        self.glass = sorted(glass)
        if self.glass:
            import hashlib, prep
            d = os.path.join(self.dir, 'glass_' + hashlib.md5(json.dumps(self.glass).encode()).hexdigest()[:10])
            if not os.path.exists(os.path.join(d, 'views.npz')):
                prep.main(scene_dir, self.glass)
            self.dir = d
        t0 = time.time()
        m = np.load(os.path.join(self.dir, 'mesh.npz'))
        self.V, self.F, self.obj, self.names = m['V'], m['F'], m['obj'], [str(x) for x in m['names']]
        self.Nf, self.Af = m['Nf'].astype(np.float64), m['Af']
        self.poly = m['poly'] if 'poly' in m else None
        z = np.load(os.path.join(self.dir, 'views.npz'), mmap_mode='r')
        self.vnames = [str(x) for x in z['names']]
        self.c2w, self.f, self.W, self.H = z['c2w'], float(z['K']), int(z['W']), int(z['H'])
        self.z = z
        self.diag = float(np.linalg.norm(self.V.max(0) - self.V.min(0)))
        self.eps = 1e-5 * self.diag            # (kept for reference; ray origins use offset() below)
        self.rc = o3d.t.geometry.RaycastingScene()
        self.rc.add_triangles(o3d.core.Tensor(self.V.astype(np.float32)), o3d.core.Tensor(self.F.astype(np.uint32)))
        self._texels()
        self._cache()
        if verbose:
            print('[lptk3] scene %s: %d tris, %d objects, %d views, %d observed texels, %.1fs'
                  % (os.path.basename(scene_dir.rstrip('/\\')), len(self.F), len(self.names), len(self.vnames),
                     self.nobs, time.time() - t0))

    # ---------------------------------------------------------------- texels
    def _texels(self):
        p = os.path.join(self.dir, 'texels.npz')
        if os.path.exists(p):
            t = np.load(p)
            self.tex_n, self.tex_off, self.texel_f = t['n'], t['off'], t['texel_f']
        else:
            fid, dist = self.z['fid'], self.z['dist']
            nF = len(self.F)
            sl = np.zeros(nF); cn = np.zeros(nF)
            for k in range(len(self.vnames)):  # footprint of a pixel on the surface: dist / f / |cos|
                fk = np.asarray(fid[k]); ok = fk >= 0
                d = self._view_dirs(k)[ok]
                cos = np.abs((d * self.Nf[fk[ok]]).sum(-1))
                fp = np.asarray(dist[k])[ok] / self.f / np.maximum(cos, 1e-3)
                sl += np.bincount(fk[ok], np.log(fp), nF); cn += np.bincount(fk[ok], None, nF)
            self.texel_f = np.where(cn > 0, np.exp(sl / np.maximum(cn, 1)), np.inf)
            e = np.maximum.reduce([np.linalg.norm(self.V[self.F[:, a]] - self.V[self.F[:, b]], axis=1)
                                   for a, b in ((0, 1), (0, 2), (1, 2))])
            self.tex_n = np.maximum(1, np.ceil(np.where(cn > 0, e / self.texel_f, 1))).astype(np.int64)
            self.tex_off = np.concatenate([[0], np.cumsum(self.tex_n ** 2)])[:-1]
            np.savez(p, n=self.tex_n, off=self.tex_off, texel_f=self.texel_f)
        self.ntex = int(self.tex_off[-1] + self.tex_n[-1] ** 2)

    def texel_of(self, fid, b1, b2):
        n = self.tex_n[fid]
        i = np.minimum((b1 * n).astype(np.int64), n - 1)
        j = np.minimum((b2 * n).astype(np.int64), n - 1)
        return self.tex_off[fid] + i * n + j

    def _view_dirs(self, k):
        j, i = np.meshgrid(np.arange(self.H) + 0.5, np.arange(self.W) + 0.5, indexing='ij')
        d = np.stack([(i - self.W / 2) / self.f, -(j - self.H / 2) / self.f, -np.ones_like(i)], -1) @ self.c2w[k][:3, :3].T
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def bary(self, fid, P):
        """barycentric (b1, b2) of points P on faces fid"""
        a, b, c = self.V[self.F[fid, 0]], self.V[self.F[fid, 1]], self.V[self.F[fid, 2]]
        v0, v1, v2 = b - a, c - a, P - a
        d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
        d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        b1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        b2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        return b1, b2

    # ---------------------------------------------------------------- radiance cache
    def _cache(self):
        p = os.path.join(self.dir, 'cache.npz')
        if os.path.exists(p):
            c = np.load(p)
            self.tex_id, self.tex_L, self.tex_cnt, self.tex_sat, self.tex_lb, self.tex_var = (
                c['id'], c['L'], c['cnt'], c['sat'], c['lb'], c['var'])
            self.lev = [(c['lev%d_id' % l], c['lev%d_L' % l]) for l in range(int(c['nlev']))]
        else:
            ids, mids, sats, los = [], [], [], []
            for k in range(len(self.vnames)):
                fid = np.asarray(self.z['fid'][k]); ok = fid >= 0
                P = np.asarray(self.z['pos'][k])[ok].astype(np.float64)
                f = fid[ok]
                b1, b2 = self.bary(f, P)
                ids.append(self.texel_of(f, b1, b2))
                lo = np.asarray(self.z['lo'][k])[ok].astype(np.float32); hi = np.asarray(self.z['hi'][k])[ok].astype(np.float32)
                mids.append(0.5 * (lo + np.minimum(hi, 1.0))); los.append(lo); sats.append(np.asarray(self.z['sat'][k])[ok])
            ids = np.concatenate(ids); mid = np.concatenate(mids); lo = np.concatenate(los); sat = np.concatenate(sats)
            uid, inv = np.unique(ids, return_inverse=True)
            nt = len(uid); u = ~sat
            C = np.bincount(inv[u], None, nt); CS = np.bincount(inv[sat], None, nt)
            S = np.stack([np.bincount(inv[u], mid[u, c], nt) for c in range(3)], 1)
            S2 = np.stack([np.bincount(inv[u], mid[u, c].astype(np.float64) ** 2, nt) for c in range(3)], 1)
            LB = np.zeros((nt, 3)); np.maximum.at(LB, inv[sat], lo[sat])
            L = S / np.maximum(C, 1)[:, None]
            var = np.maximum(S2 / np.maximum(C, 1)[:, None] - L ** 2, 0)
            satonly = (C == 0) & (CS > 0)
            L[satonly] = LB[satonly]
            self.tex_id = uid
            self.tex_L, self.tex_cnt, self.tex_sat, self.tex_lb, self.tex_var = L.astype(np.float32), C.astype(np.int32), CS.astype(np.int32), LB.astype(np.float32), var.astype(np.float32)
            # coarser levels for texels no pixel hit: 2x2, 4x4, ... blocks of the face's grid, up to the whole face
            fo = np.searchsorted(self.tex_off, uid, side='right') - 1
            loc = uid - self.tex_off[fo]; n = self.tex_n[fo]
            ii, jj = loc // n, loc % n
            w = (C + CS).astype(np.float64)
            self.lev, l = [], 1
            while True:
                nl = -(-n // (1 << l))
                key = (fo.astype(np.int64) << 26) | ((ii >> l) * nl + (jj >> l))
                ku, ki = np.unique(key, return_inverse=True)
                ws = np.bincount(ki, w, len(ku))
                Lk = np.stack([np.bincount(ki, L[:, c] * w, len(ku)) for c in range(3)], 1) / np.maximum(ws, 1e-30)[:, None]
                self.lev.append((ku, Lk.astype(np.float32)))
                if (nl <= 1).all():
                    break
                l += 1
            extra = {}
            for k, (a, b) in enumerate(self.lev):
                extra['lev%d_id' % k] = a; extra['lev%d_L' % k] = b
            np.savez(p, id=self.tex_id, L=self.tex_L, cnt=self.tex_cnt, sat=self.tex_sat, lb=self.tex_lb, var=self.tex_var,
                     nlev=len(self.lev), **extra)
        self.nobs = len(self.tex_id)

    def radiance(self, fid, P):
        """cached radiance at surface points: (L (m,3), state (m,): 0 measured, 1 saturated (lower bound),
        2 from a coarser block of the same face (texel itself unseen), 3 unobserved face)"""
        b1, b2 = self.bary(fid, P)
        t = self.texel_of(fid, b1, b2)
        i = np.minimum(np.searchsorted(self.tex_id, t), self.nobs - 1)
        found = self.tex_id[i] == t
        L = np.where(found[:, None], self.tex_L[i], 0).astype(np.float64)
        st = np.where(~found, 3, np.where(self.tex_cnt[i] > 0, 0, 1))
        miss = np.nonzero(~found)[0]
        if len(miss):
            f = fid[miss]; n = self.tex_n[f]
            loc = t[miss] - self.tex_off[f]; ii, jj = loc // n, loc % n
            for l, (ku, Lk) in enumerate(self.lev, 1):
                if not len(miss):
                    break
                nl = -(-n // (1 << l))
                key = (f.astype(np.int64) << 26) | ((ii >> l) * nl + (jj >> l))
                q = np.minimum(np.searchsorted(ku, key), len(ku) - 1)
                ok = ku[q] == key
                L[miss[ok]] = Lk[q[ok]]; st[miss[ok]] = 2
                keep = ~ok
                miss, f, n, ii, jj = miss[keep], f[keep], n[keep], ii[keep], jj[keep]
        return L, st

    # ---------------------------------------------------------------- receivers (fit samples)
    def receivers(self, views, per_block=8, block=10, seed=1):
        """per view, per block of block x block pixels, per_block random pixels (all pixels, surface or not).
        returns dict of arrays: view, block (global index), fid (-1 = no surface), P, N (facing the camera), obj"""
        rng = np.random.default_rng(seed)
        nbx, nby = self.W // block, self.H // block
        out = {k: [] for k in ('view', 'block', 'fid', 'P', 'N', 'px')}
        for vi, k in enumerate(views):
            by, bx = np.meshgrid(np.arange(nby), np.arange(nbx), indexing='ij')
            yy = by[..., None] * block + rng.integers(0, block, (nby, nbx, per_block))
            xx = bx[..., None] * block + rng.integers(0, block, (nby, nbx, per_block))
            yy, xx = yy.ravel(), xx.ravel()
            fid = np.asarray(self.z['fid'][k])[yy, xx]
            P = np.asarray(self.z['pos'][k])[yy, xx].astype(np.float64)
            N = self.Nf[np.maximum(fid, 0)]
            d = P - self.c2w[k][:3, 3]
            N = np.where(((N * d).sum(-1) > 0)[:, None], -N, N)
            out['view'].append(np.full(len(yy), vi)); out['block'].append(vi * nby * nbx + (yy // block) * nbx + xx // block)
            out['fid'].append(fid); out['P'].append(P); out['N'].append(N); out['px'].append(np.stack([np.full(len(yy), k), yy, xx], 1))
        r = {k: np.concatenate(v) for k, v in out.items()}
        r['obj'] = np.where(r['fid'] >= 0, self.obj[np.maximum(r['fid'], 0)], -1)
        r['nby'], r['nbx'] = nby, nbx
        return r

    # ---------------------------------------------------------------- measured incident light
    def gather(self, P, N, n=64, seed=1, emit_objs=(), chunk=200000):
        """E_meas / pi at points P with normals N (cosine sampling, photo radiance at the hits). Hits on emit_objs
        (objects declared lights) count 0 here (their light is an explicit term). Returns E (m,3), and per point the
        fractions of rays that escaped (world), hit emitters, hit saturated texels, hit unobserved surfaces."""
        rng = np.random.default_rng(seed)
        m = len(P)
        E = np.zeros((m, 3)); fr = np.zeros((m, 4))
        emit = np.zeros(len(self.names), bool); emit[list(emit_objs)] = True
        for s in range(0, m, chunk):
            p, nn = P[s:s + chunk], N[s:s + chunk]
            d = cosine_dirs(nn, n, rng)
            o = np.broadcast_to((p + nn * self.offset(p))[:, None], d.shape)
            rays = np.concatenate([o, d], -1).reshape(-1, 6).astype(np.float32)
            h = self.rc.cast_rays(o3d.core.Tensor(rays))
            t = h['t_hit'].numpy(); pid = h['primitive_ids'].numpy().astype(np.int64)
            hit = np.isfinite(t)
            L = np.zeros((len(t), 3)); st = np.full(len(t), -1)
            hp = rays[hit, :3].astype(np.float64) + rays[hit, 3:].astype(np.float64) * t[hit, None]
            f = pid[hit]
            Lh, sth = self.radiance(f, hp)
            em = emit[self.obj[f]]
            Lh[em] = 0; sth[em] = 4
            L[hit] = Lh; st[hit] = sth
            k = len(p)
            E[s:s + k] = L.reshape(k, n, 3).mean(1)
            st = st.reshape(k, n)
            fr[s:s + k] = np.stack([(st == -1).mean(1), (st == 4).mean(1), (st == 1).mean(1), (st == 3).mean(1)], 1)
        return E, fr

    @staticmethod
    def offset(P):
        """ray-origin offset along the normal: 16 float32 ulps of the point's largest coordinate (the ray caster works
        in float32), so it does not depend on how large the scene is"""
        return 16 * 2.0 ** -23 * np.maximum(np.abs(P).max(-1, keepdims=True), 1.0)

    # ---------------------------------------------------------------- explicit lights (unit, white)
    def occluded(self, O, D, tmax):
        rays = np.concatenate([O, D], -1).astype(np.float32)
        hit = self.rc.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        return hit < tmax

    def direct(self, light, P, N, n=16, seed=1):
        """E / pi at P from one light at unit strength (Blender units: W for point / spot / area, W/m^2 for sun,
        emission strength 1 for an emissive object). light: dict, see lights.py. Returns (m,) (white)."""
        from lights import sample_light
        rng = np.random.default_rng(seed)
        m = len(P)
        E = np.zeros(m)
        for s in range(0, m, 100000):
            p, nn = P[s:s + 100000], N[s:s + 100000]
            k = len(p)
            dirs, dist, contrib = sample_light(self, light, p, nn, n, rng)  # (k,n,3), (k,n), (k,n): E/pi per sample before visibility
            off = self.offset(p)
            o = np.broadcast_to((p + nn * off)[:, None], dirs.shape).reshape(-1, 3)
            # distance from the shifted origin to the sample point (dist is measured from p); the shadow ray stops
            # 1e-4 short of it relative, so the light's own surface at the sample point does not count as a blocker
            dd = dist.reshape(-1) - (dirs.reshape(-1, 3) * np.repeat(nn * off, n, axis=0)).sum(-1)
            live = contrib.reshape(-1) > 0
            vis = np.zeros(k * n, bool)
            if live.any():
                vis[live] = ~self.occluded(o[live], dirs.reshape(-1, 3)[live], dd[live] * (1 - 1e-4))
            E[s:s + k] = (contrib.reshape(-1) * vis).reshape(k, n).mean(1)
        return E
