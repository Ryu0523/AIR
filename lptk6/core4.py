"""lptk4 measurement core, on top of the lptk3 caches of a bare scene (mesh, views, texel grid, radiance cache).

What is new against lptk3 (STEP9_SEMANTIC_DESIGN.md, version 4):
- Irradiance is averaged over each texel's area (every sample starts at its own point inside the texel), so it is
  the same kind of average as the photo radiance cached for that texel; lptk3 used the texel centre only.
- Common random numbers: every texel of one call uses the same sample pattern (directions in its local frame, points
  in its cell, points on a light). Neighbouring texels then see almost the same samples, so the sampling noise of
  their difference (which the neighbour-ratio evidence uses) is far below the noise of each value.
- Cache lookups, sample generation and the light models run on the GPU (torch); rays are cast on the CPU (Embree via
  Open3D). lptk3 spent ~90% of the gather in numpy lookups.
- Per-view observations of every texel (for cross-view evidence and robust fusion), connected parts, neighbour pairs.

Units as in lptk3: photo-linear radiance at exposure 0; irradiance is stored as E / pi (a diffuse surface of albedo
rho shows rho * E / pi); unit lights in Blender units.
"""
import os, sys, math, time, json
import numpy as np
import trans4
import torch
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'lptk3'))
import core as c3  # noqa: E402

DEV = 'cuda'
F32 = torch.float32
RAYS_CPU = os.environ.get('LPTK_RAYS', '') == 'cpu'     # the CPU ray caster instead of the GPU's (for comparisons)
# the lights' direct part: a (receiver, light) pair that no sample can light is not sampled (STEP26 notes 2026-11-20
# item A+; its samples were all 0). LPTK_CULL=0: every pair sampled, as before (for the test that both agree)
DIRECT_CULL = os.environ.get('LPTK_CULL', '1') != '0'
CULL_EPS = 64 * 2.0 ** -23     # float32 resolution at the coordinates' size: the bounds' margin (as offset_t)
# rays per block of the gather and of the lights' direct part (work only: every texel's numbers are its own, keyed by
# texel and sample, so the blocks change no estimate). 8 M until 2026-11-20; the loops over the lights per block then
# took most of the time (STEP26 notes 2026-11-20): 24 M, about 13 GB at the peak of the bake's second pass
CHUNK_RAYS = 24_000_000
_MI = None


def gpu_cap():
    """how much of the card PyTorch may hold from now on: the card's memory minus twice what everything else holds on
    it at this moment (the ray caster's structures and buffers, the desktop; twice: room for those to grow during the
    call). Returns (limit, others) in bytes, or None without a GPU.
    Why (STEP26 section 44 item 19): on Windows the driver moves whatever does not fit on the card to system memory
    without an error, and the call then runs about a hundred times slower; PyTorch, never told that the card is full,
    never gives back the blocks it keeps for reuse, so the blocks of one step (a material chunk) and those of the next
    (the irradiance of every texel) add up. hz_demo2 with 53 lights: the whole-scene material fit held 47 GB on the
    card plus 44 GB in system memory and had not returned after three hours. With the limit, a request beyond it first
    gives the unused blocks back and, if it still does not fit, raises an out-of-memory error that the call returns
    in seconds. The limit changes no estimate; the factor two only says how much room the others get."""
    if not torch.cuda.is_available():
        return None
    free, tot = torch.cuda.mem_get_info()
    others = max((tot - free) - torch.cuda.memory_reserved(), 0)
    cap = max(tot - 2 * others, 1)
    torch.cuda.set_per_process_memory_fraction(min(cap / tot, 1.0))
    return cap, others


def _mi():
    """Mitsuba 3 on the GPU (its OptiX ray caster), set up on first use"""
    global _MI
    if _MI is None:
        import mitsuba as mi
        mi.set_variant('cuda_ad_rgb')
        _MI = mi
    return _MI


def T(a, dt=F32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=DEV)


class _Arrays:
    """the arrays of an .npz, each read once and kept. (np.load reads a member anew at every access; the per-view
    loops over z['pos'][k] read the whole array of all views, some hundred MB, once per view: 132 GB of reads for the
    observations of one scene, most of the minutes the first load with a new glass set took.)"""

    def __init__(self, z):
        self.z, self.c = z, {}

    def __getitem__(self, k):
        if k not in self.c:
            self.c[k] = np.asarray(self.z[k])
        return self.c[k]

    def __contains__(self, k):
        return k in self.z


def frame_t(N):
    """orthonormal tangent frames (t, b) for unit normals N (m,3) on the GPU"""
    a = torch.where((N[:, :1].abs() < 0.9), torch.tensor([[1.0, 0, 0]], device=DEV), torch.tensor([[0, 1.0, 0]], device=DEV))
    t = torch.linalg.cross(N, a); t = t / t.norm(dim=1, keepdim=True)
    return t, torch.linalg.cross(N, t)


def stratified(n, dims, gen):
    """n stratified samples in [0,1)^dims, the first two dims on a jittered k x m grid with k m = n exactly (k the
    largest divisor of n not above sqrt(n)), one sample per cell (shared by all receivers). STEP16: the earlier
    round(sqrt(n)) x ceil(n / k) grid left cells empty when n is not a square (n = 32: the last sixth of the second
    dimension, the azimuth, had 2 samples instead of 5.3), a bias in the same world direction for every texel of a
    flat group. Squares (64, 256) give the same pattern as before."""
    k = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
    m = n // k
    u = torch.rand((n, dims), generator=gen, device=DEV)
    idx = torch.arange(n, device=DEV)
    if dims >= 2:
        u[:, 0] = ((idx % k).float() + u[:, 0]) / k
        u[:, 1] = ((idx // k).float() + u[:, 1]) / m
    return u


_M32 = 0xFFFFFFFF


def _pcg(v):
    """PCG hash of 32-bit values held in int64 tensors (Jarzynski & Olano 2020, Hash functions for GPU rendering)"""
    s = (v * 747796405 + 2891336453) & _M32
    w = (((s >> ((s >> 28) + 4)) ^ s) * 277803737) & _M32
    return ((w >> 22) ^ w) & _M32


def texel_u01(keys_t, n, dims, seed):
    """(k, n, dims) uniform numbers in [0,1) that depend only on (seed, key, sample, dim). STEP17: every texel (key =
    its row) its own random numbers, so its Monte Carlo error is independent of every other texel's (no pattern
    shared by a whole flat group, whose error is the same over the group; no sample groups, no repeated passes),
    and a texel gets the same numbers whatever other texels are in the call (common random numbers across calls
    and across the steps of a fit)."""
    k = _pcg((keys_t.to(torch.int64) & _M32) ^ _pcg(torch.as_tensor(int(seed) & _M32, device=DEV)))[:, None, None]
    i = torch.arange(n, device=DEV, dtype=torch.int64)[None, :, None]
    d = torch.arange(dims, device=DEV, dtype=torch.int64)[None, None, :]
    h = _pcg(_pcg(k ^ i) ^ ((d * 0x9E3779B9) & _M32))
    return (h >> 8).to(torch.float32) * (1.0 / 16777216.0)


def pair_u01(keys_t, idx_t, dims, seed):
    """(m, dims): texel_u01's numbers for given (key, sample index) pairs (the same hash), without making all n
    samples of every key"""
    k = _pcg((keys_t.to(torch.int64) & _M32) ^ _pcg(torch.as_tensor(int(seed) & _M32, device=DEV)))[:, None]
    i = idx_t.to(torch.int64)[:, None]
    d = torch.arange(dims, device=DEV, dtype=torch.int64)[None, :]
    h = _pcg(_pcg(k ^ i) ^ ((d * 0x9E3779B9) & _M32))
    return (h >> 8).to(torch.float32) * (1.0 / 16777216.0)


def texel_strat(keys_t, n, dims, seed):
    """texel_u01 with the first two dims stratified on a k x m grid (k m = n, k the largest divisor of n not above
    sqrt(n)): every texel its own jitter in every cell"""
    u = texel_u01(keys_t, n, dims, seed)
    if dims >= 2:
        k = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
        m = n // k
        idx = torch.arange(n, device=DEV)
        u[..., 0] = ((idx % k).float() + u[..., 0]) / k
        u[..., 1] = ((idx // k).float() + u[..., 1]) / m
    return u


POS_SEED = 0x2545F491     # added to a call's seed for the points inside the texels, so they are independent of the directions

GRID = 'sq1'      # the layout of the texture grid
import pxkeep
OBS = GRID + pxkeep.TAG     # the grid and which pixels count as observations (pxkeep): everything cached per texel but the layout


def grid_frame(V, F):
    """the frame a face's texture grid is laid out in. p, q: the ends of its longest edge, r its third vertex; a point
    of the face with barycentric weights (bp, bq, br) has the grid coordinates x = bq + kappa br (along the longest
    edge, 0 at p, 1 at q) and y = br (its height above that edge, 1 at r), where kappa is the place along the edge
    under r. In these coordinates the face is the triangle (0, 0), (1, 0), (kappa, 1).
    Returns perm (nF, 3) = (p, q, r) as indices 0..2 into the face's vertices, kappa (nF,), the longest edge e (nF,)
    and the height h (nF,) on it."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    E = np.stack([np.linalg.norm(a - b, axis=1), np.linalg.norm(a - c, axis=1), np.linalg.norm(b - c, axis=1)], 1)
    perm = np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0]], np.int8)[E.argmax(1)]
    ar = np.arange(len(F))
    Pp, Pq, Pr = V[F[ar, perm[:, 0]]], V[F[ar, perm[:, 1]]], V[F[ar, perm[:, 2]]]
    e = E.max(1)
    u = (Pq - Pp) / np.maximum(e, 1e-300)[:, None]
    w = Pr - Pp
    cu = (w * u).sum(1)
    h = np.linalg.norm(w - cu[:, None] * u, axis=1)
    return perm, np.clip(cu / np.maximum(e, 1e-300), 0.0, 1.0), e, h


def cell_span(xp, i, j, nu, nv, kap):
    """the part of cell (i, j) of an nu x nv grid that lies on the face (the triangle (0,0), (1,0), (kap,1) of
    grid_frame): the cell's rows up to ytop reach the face. Returns y0, ytop and the function row(y) -> (xa, xb), the
    ends of the cell's row at height y on the face. xp: numpy or torch (the arrays are of that module)."""
    x0, x1, y0, y1 = i / nu, (i + 1) / nu, j / nv, (j + 1) / nv
    big = xp.ones_like(y1) * 4.0                                      # above every height
    # the face is kap y <= x <= 1 - (1 - kap) y: the cell's left side is on it up to (1 - x0) / (1 - kap), its right
    # side up to x1 / kap
    ya = xp.where(kap > 0, x1 / xp.clip(kap, 1e-30, None), big) if xp is np else torch.where(kap > 0, x1 / kap.clamp(min=1e-30), big)
    yb = xp.where(kap < 1, (1 - x0) / xp.clip(1 - kap, 1e-30, None), big) if xp is np else torch.where(kap < 1, (1 - x0) / (1 - kap).clamp(min=1e-30), big)
    ytop = xp.minimum(y1, xp.minimum(ya, yb))
    ytop = xp.maximum(ytop, y0)                                       # a cell that only touches the face: its lower edge

    def row(y):
        return xp.maximum(x0, kap * y), xp.minimum(x1, 1 - (1 - kap) * y)
    return y0, ytop, row


def grid_cells(e, h, s, seen):
    """how many cells a face's grid has along its longest edge and across it: cells of the size s of a photo pixel on
    the face in both directions (a face no pixel landed on: one cell)"""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        nu = np.where(seen, np.ceil(e / s), 1)
        nv = np.where(seen, np.ceil(h / s), 1)
    return np.maximum(1, np.nan_to_num(nu, nan=1.0, posinf=1.0)).astype(np.int64), np.maximum(1, np.nan_to_num(nv, nan=1.0, posinf=1.0)).astype(np.int64)



class Scene4(c3.Scene):
    def __init__(self, scene_dir, verbose=True, glass=(), photos=None):
        """glass: faces of the full (stitched) mesh the agent's glass regions cover (lptk6: the input is one mesh with
        no objects, so clear glass is a set of faces). They are taken out of the geometry for every ray, the photos
        are re-mapped to what lies behind them (prep6), and every cache is kept per glass set. self.base_face: the index
        of every face in the full mesh (faces are only dropped, in order).
        photos: another folder of the same views' photos (STEP19: the renders before denoising) from which the per-view
        observations and the fused photo of every texel are taken; the texel radiance read by rays stays the scene's
        own. Denoised 8-bit photos of a smooth diffuse surface are quantised into the same steps in every view, so the
        steps survive the fusion as rings in the albedo; the noise of the undenoised renders is independent between
        views and dithers them away."""
        t0 = time.time()
        import prep6
        self.glass = sorted(int(f) for f in np.asarray(glass, np.int64).ravel())
        d = prep6.scene_dir_for(scene_dir, self.glass)          # lptk3 caches of this glass set (built if missing)
        self._base_init(scene_dir, d)
        self.d4 = os.path.join(scene_dir, 'lptk4_' + OBS) if not self.glass else os.path.join(scene_dir, 'lptk4_' + OBS, os.path.basename(self.dir))
        os.makedirs(self.d4, exist_ok=True)
        self.photos = photos
        if photos:
            self._px_good = None            # which pixels count depends on the photos' saturated pixels
            self._use_photos(photos)
        self.translucent_obj_t = None     # see set_translucent
        self.gloss = None                 # see set_gloss
        self.Vt, self.Ft, self.Nft = T(self.V), T(self.F, torch.int64), T(self.Nf)
        self.tnu_t, self.tnv_t, self.toff_t = T(self.tex_nu, torch.int64), T(self.tex_nv, torch.int64), T(self.tex_off, torch.int64)
        self.tperm_t, self.tkap_t = T(self.tex_perm.astype(np.int64), torch.int64), T(self.tex_kappa)
        self.to_t, self.tgu_t, self.tgv_t = T(self.tex_o), T(self.tex_gu), T(self.tex_gv)
        self.tid_t = T(self.tex_id, torch.int64)
        self.tL_t = T(self.tex_L)
        self.tcnt_t = T(self.tex_cnt, torch.int32)
        self.lev_t = [(T(a, torch.int64), T(b)) for a, b in self.lev]
        self.obj_t = T(self.obj, torch.int64)
        self.fo = np.searchsorted(self.tex_off, self.tex_id, side='right') - 1     # face of every observed texel
        self.fo_t = T(self.fo, torch.int64)
        loc = self.tex_id - self.tex_off[self.fo]
        self.ti, self.tj = loc // self.tex_nv[self.fo], loc % self.tex_nv[self.fo]
        self.ti_t, self.tj_t = T(self.ti, torch.int64), T(self.tj, torch.int64)
        self.cell_u, self.cell_v = (self.tex_e / self.tex_nu)[self.fo], (self.tex_h / self.tex_nv)[self.fo]   # a cell's two sides (m)
        self.cell = np.maximum(self.cell_u, self.cell_v)      # texel cell size (m): its longer side, wherever a length is meant
        self.cell_area = self.cell_u * self.cell_v            # and its area, wherever a share of a pixel's area is meant
        self.cell_t = T(self.cell)
        self.cb = self._cell_bary()                           # a point of every texel's cell that lies on its face
        self.cb_t = T(self.cb)
        self._side()
        self._parts()
        self._obs()
        self._fused()
        self._pairs()
        self.unknown = 'mean_known'    # unobserved face: the texel's own known surroundings on average (STEP12) or 'zero' (old)
        self._near_levels()
        self._variogram()
        if verbose:
            print('[lptk6] %s: %d faces, %d observed texels, %d view observations, %d neighbour pairs, glass faces %d (%.0fs)'
                  % (os.path.basename(scene_dir.rstrip('/\\')), len(self.F), self.nobs, len(self.obs_row), len(self.pi),
                     len(self.glass), time.time() - t0))

    def _base_init(self, scene_dir, d):
        """lptk3 core.Scene's constructor with the cache folder d given (lptk3 keys its glass sets by object names)"""
        self.sd = scene_dir
        self.dir = d
        m = np.load(os.path.join(d, 'mesh.npz'))
        self.V, self.F = m['V'], m['F']
        self.Nf, self.Af = m['Nf'].astype(np.float64), m['Af']
        self.poly = m['poly'] if 'poly' in m else None
        self.base_face = m['base'] if 'base' in m else np.arange(len(self.F))
        z = _Arrays(np.load(os.path.join(d, 'views.npz')))
        self.vnames = [str(x) for x in z['names']]
        self.c2w, self.f, self.W, self.H = z['c2w'], float(z['K']), int(z['W']), int(z['H'])
        self.z = z
        self.diag = float(np.linalg.norm(self.V.max(0) - self.V.min(0)))
        self.eps = 1e-5 * self.diag
        self.rc = o3d.t.geometry.RaycastingScene()
        self.rc.add_triangles(o3d.core.Tensor(self.V.astype(np.float32)), o3d.core.Tensor(self.F.astype(np.uint32)))
        self._texels()
        self._cache()
        # labels: one region (the default) until the session sets the agent's regions (set_regions)
        self.obj = np.zeros(len(self.F), np.int64)
        self.names = ['default']

    def _use_photos(self, photos):
        """per-view observation intervals from another folder of the same views (code_interval of lptk3 prep);
        photo-dependent lptk4 caches in their own subfolder, photo-independent ones copied"""
        import hashlib, shutil, sys as _sys
        _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lptk3'))
        from prep import code_interval
        import imageio.v3 as iio
        base = self.d4
        self.d4 = os.path.join(base, 'photos_' + hashlib.md5(os.path.abspath(photos).encode()).hexdigest()[:8])
        os.makedirs(self.d4, exist_ok=True)
        for f in ('side.npy', 'pairs_geo.npz', 'near_levels.npz'):
            if os.path.exists(os.path.join(base, f)) and not os.path.exists(os.path.join(self.d4, f)):
                shutil.copy(os.path.join(base, f), os.path.join(self.d4, f))
        need = not (os.path.exists(os.path.join(self.d4, 'obs.npz')) and os.path.exists(os.path.join(self.d4, 'fused.npz')))
        lo, hi, sat = [], [], []
        if need:
            for v in self.vnames:
                img = iio.imread(os.path.join(photos, v + '.png'))[..., :3]
                l_, h_ = code_interval(img)
                lo.append(l_.astype(np.float16)); hi.append(np.minimum(h_, 65000).astype(np.float16)); sat.append((img >= 255).any(-1))
        z0 = self.z

        class _Views:
            def __init__(self, z, extra):
                self.z, self.extra = z, extra

            def __getitem__(self, k):
                return self.extra[k] if k in self.extra else self.z[k]

            def __contains__(self, k):
                return k in self.extra or k in self.z
        self.z = _Views(z0, {'lo': lo, 'hi': hi, 'sat': sat} if need else {})

    # ------------------------------------------------------------------ the texture grid (lptk6, 2026-12-01)
    def _texels(self):
        """the texture grid of every face: nu x nv cells laid out in the face's own plane (grid_frame), squares of the
        size of a photo pixel on the face. The pixel size is lptk3's: the geometric mean, over the pixels that land on
        the face, of dist / f / |cos|; a face no pixel lands on is one cell.
        (lptk3 gave a face n x n cells in barycentric coordinates, n from its longest edge: a cell had the face's own
        shape. On the long thin triangles a room's mesh is full of, a cell was as long as a pixel and ten to two
        hundred times thinner: one cell in ten held a pixel, alone, the others had to be filled, and a cell's
        irradiance was taken over a needle while its photo value came from a square pixel. Classroom floor: cells of
        31 x 2.4 mm and 20 x 0.1 mm under pixels of 13-32 mm; 44-85% of the four scenes' texels were more than four
        times as long as wide. A pixel measures the mean over its footprint: the cell is now a piece of surface of
        that size and nearly that shape, whatever the triangles are.)"""
        p = os.path.join(self.dir, 'texels_%s.npz' % GRID)
        if os.path.exists(p):
            t = np.load(p)
            self.tex_nu, self.tex_nv, self.tex_off, self.texel_f = t['nu'], t['nv'], t['off'], t['texel_f']
            self.tex_perm, self.tex_kappa, self.tex_e, self.tex_h = t['perm'], t['kappa'], t['e'], t['h']
        else:
            fid, dist = self.z['fid'], self.z['dist']
            nF = len(self.F)
            sl = np.zeros(nF); cn = np.zeros(nF)
            for k in range(len(self.vnames)):  # footprint of a pixel on the surface: dist / f / |cos| (as lptk3)
                fk = np.asarray(fid[k]); ok = fk >= 0
                d = self._view_dirs(k)[ok]
                cos = np.abs((d * self.Nf[fk[ok]]).sum(-1))
                fp = np.asarray(dist[k])[ok] / self.f / np.maximum(cos, 1e-3)
                sl += np.bincount(fk[ok], np.log(fp), nF); cn += np.bincount(fk[ok], None, nF)
            self.texel_f = np.where(cn > 0, np.exp(sl / np.maximum(cn, 1)), np.inf)
            self.tex_perm, self.tex_kappa, self.tex_e, self.tex_h = grid_frame(self.V, self.F)
            self.tex_nu, self.tex_nv = grid_cells(self.tex_e, self.tex_h, self.texel_f, cn > 0)
            self.tex_off = np.concatenate([[0], np.cumsum(self.tex_nu * self.tex_nv)])[:-1]
            np.savez(p, nu=self.tex_nu, nv=self.tex_nv, off=self.tex_off, texel_f=self.texel_f, perm=self.tex_perm,
                     kappa=self.tex_kappa, e=self.tex_e, h=self.tex_h)
        self.ntex = int(self.tex_off[-1] + self.tex_nu[-1] * self.tex_nv[-1])
        # the frame's origin and the two vectors that give a point's grid coordinates: x = (P - o) . gu, y = (P - o) . gv
        ar = np.arange(len(self.F)); pm = self.tex_perm.astype(np.int64)
        Pp, Pq, Pr = (self.V[self.F[ar, pm[:, k]]] for k in range(3))
        ue = Pq - Pp
        hv = Pr - Pp - self.tex_kappa[:, None] * ue
        self.tex_o = Pp
        self.tex_gu = ue / np.maximum((ue * ue).sum(1), 1e-300)[:, None]
        self.tex_gv = hv / np.maximum((hv * hv).sum(1), 1e-300)[:, None]

    def grid_xy(self, fid, b1, b2):
        """grid coordinates (x, y) of points on faces fid given by their barycentric weights of the face's second and
        third vertex (bary)"""
        bw = np.stack([1.0 - b1 - b2, b1, b2], 1)
        pm = self.tex_perm[fid].astype(np.int64)
        br = np.take_along_axis(bw, pm[:, 2:3], 1)[:, 0]
        return np.take_along_axis(bw, pm[:, 1:2], 1)[:, 0] + self.tex_kappa[fid] * br, br

    def texel_of(self, fid, b1, b2):
        x, y = self.grid_xy(fid, b1, b2)
        nu, nv = self.tex_nu[fid], self.tex_nv[fid]
        i = np.clip(np.floor(x * nu).astype(np.int64), 0, nu - 1)
        j = np.clip(np.floor(y * nv).astype(np.int64), 0, nv - 1)
        return self.tex_off[fid] + i * nv + j

    def _cell_bary(self):
        """for every observed texel a point of its cell that lies on its face, as barycentric weights of the face's
        three vertices (nobs, 3): the middle of the cell's rows that reach the face, and there the middle of the row's
        part on the face (cell_span)"""
        f = self.fo
        nu, nv, kap = self.tex_nu[f].astype(np.float64), self.tex_nv[f].astype(np.float64), self.tex_kappa[f]
        y0, ytop, row = cell_span(np, self.ti.astype(np.float64), self.tj.astype(np.float64), nu, nv, kap)
        y = 0.5 * (y0 + ytop)
        xa, xb = row(y)
        x = 0.5 * (xa + xb)
        bq = x - kap * y
        w = np.stack([1 - bq - y, bq, y], 1)                          # weights of p, q, r
        out = np.zeros((self.nobs, 3))
        np.put_along_axis(out, self.tex_perm[f].astype(np.int64), w, 1)
        return np.clip(out, 0, 1).astype(np.float32)

    def _px_ok(self, k):
        """the pixels of view k that count as observations of the texel at their centre: those pxkeep passes (on the
        mesh, their support one continuous piece of surface, and all saturated or all unsaturated); and every pixel of a
        face that no such pixel of any view lands on: a face too small or too hidden to be seen any better (a fibre of
        a rug, a thin rod far away) keeps what it has, as before"""
        if getattr(self, '_px_good', None) is None:
            pure = pxkeep.pure(self)
            fid = np.asarray(self.z['fid'])
            good = [(fid[v] >= 0) & pure[v] & pxkeep.same_saturation(np.asarray(self.z['sat'][v])) for v in range(len(self.vnames))]
            has = np.zeros(len(self.F), bool)
            for v in range(len(good)):
                has[fid[v][good[v]]] = True
            self._px_good, self._face_good = good, has
        fid = np.asarray(self.z['fid'][k])
        return (fid >= 0) & (self._px_good[k] | ~self._face_good[np.maximum(fid, 0)])

    def _cells_on_faces(self):
        """every cell of the grid that has a part on its face: its id, its face, and a point of it on the face (the
        point _cell_bary gives an observed texel: the middle of the cell's rows that reach the face, and there the
        middle of the row's part on the face)"""
        nu, nv, kap = self.tex_nu, self.tex_nv, self.tex_kappa
        face = np.repeat(np.arange(len(self.F)), nu * nv)
        loc = np.arange(self.ntex) - self.tex_off[face]
        ci, cj = (loc // nv[face]).astype(np.float64), (loc % nv[face]).astype(np.float64)
        y0, ytop, row = cell_span(np, ci, cj, nu[face].astype(np.float64), nv[face].astype(np.float64), kap[face])
        xa, xb = row(y0)
        ids = np.nonzero((xb > xa) & (ytop > y0) & (self.Af[face] > 0))[0]      # a part with an area: not a degenerate face, not a cell that only touches
        del loc, ci, cj, xa, xb
        fc = face[ids]
        y = 0.5 * (y0 + ytop)[ids]
        xa, xb = (q[ids] for q in row(0.5 * (y0 + ytop)))
        x = 0.5 * (xa + xb)
        pm = self.tex_perm[fc].astype(np.int64)
        Fv = self.F[fc]
        Pp, Pq, Pr = (self.V[np.take_along_axis(Fv, pm[:, k:k + 1], 1)[:, 0]] for k in range(3))
        ue = Pq - Pp
        return ids, fc, Pp + x[:, None] * ue + y[:, None] * (Pr - Pp - kap[fc][:, None] * ue)

    def _gather(self):
        """(ptr, cell, pixel): for view k, cell[ptr[k]:ptr[k + 1]] are the cells that no counting pixel's centre lands
        on in that view and that the pixel pixel[...] (row * W + column) observes there; cached beside the views.
        Why: a pixel measures the mean radiance over its footprint. A cell at least as large as the footprint is
        observed by the pixels that land in it. A cell smaller than the footprint (a face narrower than a pixel: the
        slivers a stitched mesh is cut into where things touch, the small triangles of fine and curved things) has no
        pixel landing in it in most views or in all of them, and when one did it was the only one, from one view, with
        that view's highlight; neighbouring slivers held different views' values (kitchen table top: radial streaks),
        and the cells with nothing were filled at export from the nearest texel. But the pixel that covers such a cell
        does observe it: its footprint mean is the best observation of the cell there is, with the weight its share of
        the pixel's area gives (the same 'cell area / footprint' weight as every observation: small, and next to a
        sharp observation it hardly counts). So, per view, a cell without a landing pixel is observed by the pixel in
        which the cell's own point (_cells_on_faces) lies, if that pixel counts (_px_ok), the ray from the camera
        through the point ends at the point (nothing in front), and the point and the pixel's centre lie on one
        continuous piece of surface (pxkeep._pairs, the test of the pixel's own support). Measured on the kitchen
        (2026-12-01): of the cells seen on faces narrower than one cell (1.07 M) the median had no view, now 17."""
        if getattr(self, '_gather_c', None) is not None:
            return self._gather_c
        p = os.path.join(self.dir, 'gather_%s.npz' % OBS)
        if os.path.exists(p):
            g = np.load(p)
            self._gather_c = (g['ptr'], g['cell'], g['pixel'])
            return self._gather_c
        import open3d as o3d
        t0 = time.time()
        ids, fc, C = self._cells_on_faces()
        stamp = np.full(self.ntex, -1, np.int32)
        F64 = np.asarray(self.F, np.int64); nF = len(F64)
        W, H, f = self.W, self.H, self.f
        cells, pix, ptr = [], [], [0]
        for k in range(len(self.vnames)):
            fid = np.asarray(self.z['fid'][k]); ok = self._px_ok(k)
            Pk = np.asarray(self.z['pos'][k]).astype(np.float64)
            fk = fid[ok]
            b1, b2 = self.bary(fk, Pk[ok])
            stamp[self.texel_of(fk, b1, b2)] = k
            c2w = np.asarray(self.c2w[k], np.float64); o = c2w[:3, 3]
            pc = (C - o) @ c2w[:3, :3]
            with np.errstate(divide='ignore', invalid='ignore'):
                u = pc[:, 0] / -pc[:, 2] * f + W / 2; v = pc[:, 1] / pc[:, 2] * f + H / 2
            j = np.nonzero((pc[:, 2] < 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H))[0]
            col, rw = u[j].astype(np.int64), v[j].astype(np.int64)
            # the pixel counts as _px_ok's do: its support is one piece of surface and all clipped or all unclipped; or
            # the cell's own face is one that no such pixel of any view lands on (a fibre of a rug: it keeps what it has)
            m = (fid[rw, col] >= 0) & (self._px_good[k][rw, col] | ~self._face_good[fc[j]]) & (stamp[ids[j]] != k)
            j, col, rw = j[m], col[m], rw[m]
            cast = lambda uu, vv: pxkeep._cast(self.rc, o3d, c2w, f, W, H, uu, vv, nF)
            ub, vb = u[j] - 0.5, v[j] - 0.5                     # pxkeep's image positions: a pixel's centre is its index
            fb, Pb, lb = cast(ub, vb)
            m = (fb >= 0) & (np.linalg.norm(Pb - C[j], axis=1) <= pxkeep.PLANE * lb)      # the ray ends at the point
            j, col, rw, ub, vb, fb, Pb, lb = (q[m] for q in (j, col, rw, ub, vb, fb, Pb, lb))
            a = [col.astype(np.float64), rw.astype(np.float64), fid[rw, col].astype(np.int64), Pk[rw, col],
                 np.asarray(self.z['dist'][k])[rw, col].astype(np.float64)]
            m = pxkeep._pairs(cast, F64, self.Nf, a, [ub, vb, fb, Pb, lb]) if len(j) else np.zeros(0, bool)
            cells.append(ids[j[m]]); pix.append((rw[m] * W + col[m]).astype(np.int32)); ptr.append(ptr[-1] + int(m.sum()))
        self._gather_c = (np.asarray(ptr, np.int64), np.concatenate(cells), np.concatenate(pix))
        np.savez(p, ptr=self._gather_c[0], cell=self._gather_c[1], pixel=self._gather_c[2])
        if getattr(self, 'verbose', True):
            print('[lptk6] cells without a landing pixel observed by the pixel their point lies in: %d observations (%.0fs)'
                  % (ptr[-1], time.time() - t0), flush=True)
        return self._gather_c

    def _cache(self):
        """lptk3's radiance cache on the grid above: per texel that a pixel observes (one landing in it, or, in a view
        where none does, the one its point lies in: _gather), the mean of its unsaturated pixels; and the coarser
        levels (2 x 2, 4 x 4, ... blocks of the face's grid, up to the whole face) for the cells no pixel observes"""
        p = os.path.join(self.dir, 'cache_%s.npz' % OBS)
        if os.path.exists(p):
            c = np.load(p)
            self.tex_id, self.tex_L, self.tex_cnt, self.tex_sat, self.tex_lb, self.tex_var = (
                c['id'], c['L'], c['cnt'], c['sat'], c['lb'], c['var'])
            self.lev = [(c['lev%d_id' % l], c['lev%d_L' % l]) for l in range(int(c['nlev']))]
        else:
            ids, mids, sats, los = [], [], [], []
            for k in range(len(self.vnames)):
                fid = np.asarray(self.z['fid'][k]); ok = self._px_ok(k)
                Pk = np.asarray(self.z['pos'][k])[ok].astype(np.float64)
                f = fid[ok]
                b1, b2 = self.bary(f, Pk)
                ids.append(self.texel_of(f, b1, b2))
                lo = np.asarray(self.z['lo'][k])[ok].astype(np.float32); hi = np.asarray(self.z['hi'][k])[ok].astype(np.float32)
                mids.append(0.5 * (lo + np.minimum(hi, 1.0))); los.append(lo); sats.append(np.asarray(self.z['sat'][k])[ok])
            gp, gc, gx = self._gather()
            for k in range(len(self.vnames)):                   # and the cells a pixel observes without landing in them
                x = gx[gp[k]:gp[k + 1]]
                if not len(x):
                    continue
                lo = np.asarray(self.z['lo'][k]).reshape(-1, 3)[x].astype(np.float32); hi = np.asarray(self.z['hi'][k]).reshape(-1, 3)[x].astype(np.float32)
                ids.append(gc[gp[k]:gp[k + 1]])
                mids.append(0.5 * (lo + np.minimum(hi, 1.0))); los.append(lo); sats.append(np.asarray(self.z['sat'][k]).reshape(-1)[x])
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
            fo = np.searchsorted(self.tex_off, uid, side='right') - 1
            loc = uid - self.tex_off[fo]; nu, nv = self.tex_nu[fo], self.tex_nv[fo]
            ii, jj = loc // nv, loc % nv
            w = (C + CS).astype(np.float64)
            self.lev, l = [], 1
            while True:
                nul, nvl = -(-nu // (1 << l)), -(-nv // (1 << l))
                assert int((nul * nvl).max()) < (1 << 26), 'a face has too many cells for the level keys'
                key = (fo.astype(np.int64) << 26) | ((ii >> l) * nvl + (jj >> l))
                ku, ki = np.unique(key, return_inverse=True)
                ws = np.bincount(ki, w, len(ku))
                Lk = np.stack([np.bincount(ki, L[:, c] * w, len(ku)) for c in range(3)], 1) / np.maximum(ws, 1e-30)[:, None]
                self.lev.append((ku, Lk.astype(np.float32)))
                if (nul <= 1).all() and (nvl <= 1).all():
                    break
                l += 1
            extra = {}
            for k, (a, b) in enumerate(self.lev):
                extra['lev%d_id' % k] = a; extra['lev%d_L' % k] = b
            np.savez(p, id=self.tex_id, L=self.tex_L, cnt=self.tex_cnt, sat=self.tex_sat, lb=self.tex_lb, var=self.tex_var,
                     nlev=len(self.lev), **extra)
        self.nobs = len(self.tex_id)

    # ------------------------------------------------------------------ which side the photos saw, parts
    def _side(self):
        p = os.path.join(self.d4, 'side.npy')
        if os.path.exists(p):
            self.side = np.load(p)
        else:
            side = np.zeros(self.nobs, np.int8)
            for k in range(len(self.vnames)):
                fid = np.asarray(self.z['fid'][k]); ok = fid >= 0
                P = np.asarray(self.z['pos'][k])[ok].astype(np.float64); f = fid[ok]
                b1, b2 = self.bary(f, P); t = self.texel_of(f, b1, b2)
                i = np.minimum(np.searchsorted(self.tex_id, t), self.nobs - 1)
                good = self.tex_id[i] == t
                sg = np.sign(((self.c2w[k][:3, 3] - P) * self.Nf[f]).sum(-1)).astype(np.int8)
                side[i[good]] = np.where(side[i[good]] == 0, sg[good], side[i[good]])
            gp, gc, gx = self._gather()                         # a texel no pixel landed on: the side its observing pixels saw
            Cr = self.texel_centres()
            for k in range(len(self.vnames)):
                rg = np.searchsorted(self.tex_id, gc[gp[k]:gp[k + 1]])
                sg = np.sign(((self.c2w[k][:3, 3] - Cr[rg]) * self.Nf[self.fo[rg]]).sum(-1)).astype(np.int8)
                side[rg] = np.where(side[rg] == 0, sg, side[rg])
            side[side == 0] = 1
            np.save(p, side); self.side = side
        self.side_t = T(self.side, torch.int8)
        # the texel's normal for shading (the cosine of the incoming light, the highlight model), facing the cameras: the
        # mesh's own shading normal at the texel's point (normals6; until 2026-12-01 the flat triangle's normal). The
        # triangle's normal Nf stays for everything geometric (which side a ray meets, ray offsets, emitting faces)
        import normals6
        Nc = normals6.corner_normals(self.sd, verbose=False)
        Ns = self.Nf[self.fo] if Nc is None else normals6.texel_normals(Nc[self.base_face[self.fo]], self.cb, self.Nf[self.fo])
        self.shading_normals = Nc is not None
        self.Nt_row = T(Ns.astype(np.float32)) * T(self.side.astype(np.float32))[:, None]

    def _parts(self):
        """lptk6: the stitched mesh has no objects and its connected pieces mix many materials, so the units are the
        agent's regions (set_regions). Until then every texel is in the default region 0."""
        self.set_regions(np.zeros(self.nobs, np.int32), ['default'])

    def set_regions(self, reg_row, names, face_region=None, held=()):
        """the agent's regions: reg_row (nobs,) region id of every observed texel (0 = the default region), names (one
        per id). A face takes the region that holds most of its observed texels;
        a face with no observed texel takes the region of the nearest face that has one along the mesh (nearest_seen;
        bedroom: the carpet's pile is 4.9 M faces, 84% unobserved; as the default region they were exported white).
        held: the regions whose facts change how light travels (translucent sheets, mirrors, clear glass). Of the
        faces no photo saw whose nearest photographed face is in such a region, only those join it that make its outline
        (the edges between it and every other face, by length) shortest: a minimum cut between its photographed faces
        and the rest (_joins); the others are in the default region. A hidden fold is joined to its sheet along its
        whole length and to the floor by its tip: it joins; a wall is joined to the curtain where they touch and to the
        other walls along all its edges: it does not. (The
        nearest rule alone gave a bedroom's curtain, photographed on 7 m2, another 78 m2: the window frames and
        recesses, the outside of the walls, the inside of the wardrobe; light then passed through all of them, and
        the frames behind the curtain were exported white.)
        The region plays the parts of lptk4's objects (translucent sheets, emitter surfaces, glass, export) and of its
        connected parts (units sharing the highlight parameters, the face fill, borrowing graphs): obj, names,
        part_row, part_f, npart are set from it. Anything keyed by them (translucent set, emitter rows) is set again by
        the caller."""
        reg_row = np.asarray(reg_row, np.int32)
        assert len(reg_row) == self.nobs
        nr = len(names)
        key = self.fo.astype(np.int64) * nr + reg_row
        u, c = np.unique(key, return_counts=True)
        f_u, r_u = u // nr, u % nr
        o = np.lexsort((-c, f_u))                       # per face, the region with most texels first (ties: lower id)
        f_u, r_u = f_u[o], r_u[o]
        first = np.concatenate([[True], f_u[1:] != f_u[:-1]])
        reg_face = np.zeros(len(self.F), np.int64)
        reg_face[f_u[first]] = r_u[first]
        near = self.nearest_seen()
        un = np.nonzero((near >= 0) & (near != np.arange(len(self.F))))[0]
        lab = reg_face[near[un]]
        for h in held:
            if not (lab == h).any():
                continue
            cand = np.zeros(len(self.F), bool); cand[un[lab == h]] = True
            core = np.zeros(len(self.F), bool); core[f_u[first][r_u[first] == h]] = True      # its photographed faces
            lab = np.where((lab == h) & ~self._joins(cand, core)[un], 0, lab)
        reg_face[un] = lab
        if face_region is not None:                    # given per face (test fixtures)
            reg_face = np.asarray(face_region, np.int64)
        self.reg_row, self.reg_face = reg_row, reg_face
        self.names = list(names)
        self.obj = reg_face
        self.obj_t = T(self.obj, torch.int64)
        self.part_row, self.part_f, self.npart = reg_row.astype(np.int64), reg_face, nr
        self.reg_row_t = T(reg_row, torch.int64)
        self.reg_gen = getattr(self, 'reg_gen', 0) + 1

    def nearest_seen(self):
        """per face the nearest face with an observed texel along the mesh (itself if it has one; -1: none in its
        connected part): multi-source Dijkstra over shared edges weighted by the distance between face centres.
        Cached per geometry (seconds)."""
        if getattr(self, '_near', None) is not None:
            return self._near
        p = os.path.join(self.d4, 'nearest_seen.npy')
        if os.path.exists(p):
            self._near = np.load(p)
            return self._near
        import scipy.sparse as sp
        from scipy.sparse.csgraph import dijkstra
        F = self.F; nF = len(F)
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e.sort(1)
        fi = np.tile(np.arange(nF), 3)
        key = e[:, 0].astype(np.int64) * (int(e.max()) + 1) + e[:, 1]
        o = np.argsort(key, kind='stable'); key, fi = key[o], fi[o]
        same = key[1:] == key[:-1]
        a, b = fi[:-1][same], fi[1:][same]
        C = self.V[F].mean(1)
        A = sp.coo_matrix((np.linalg.norm(C[a] - C[b], axis=1) + 1e-12, (a, b)), shape=(nF, nF)).tocsr()
        src = np.unique(self.fo)
        d, _, s_ = dijkstra(A, directed=False, indices=src, min_only=True, return_predecessors=True)
        near = np.where(np.isfinite(d), s_, -1).astype(np.int64)
        near[src] = src
        np.save(p, near)
        self._near = near
        return near

    def unseen_edges(self):
        """every pair of faces that share an edge, at least one of them with no observed texel, with the edge's length
        (an edge with more than two faces: every pair of them). Cached per geometry (seconds)."""
        if getattr(self, '_uedges', None) is not None:
            return self._uedges
        p = os.path.join(self.d4, 'unseen_edges.npz')
        if os.path.exists(p):
            z = np.load(p)
        else:
            F = self.F; nF = len(F)
            seen = np.zeros(nF, bool); seen[self.fo] = True
            e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e.sort(1)
            fi = np.tile(np.arange(nF, dtype=np.int64), 3)
            key = e[:, 0].astype(np.int64) * (int(e.max()) + 1) + e[:, 1]
            o = np.argsort(key, kind='stable'); key, fi, e = key[o], fi[o], e[o]
            first = np.nonzero(np.r_[True, key[1:] != key[:-1]])[0]
            k = np.diff(np.r_[first, len(key)])                      # the faces of every edge
            A, B, E = [], [], []
            for m in np.unique(k[k > 1]):
                f0 = first[k == m]
                for i in range(m):
                    for j in range(i + 1, m):
                        A.append(fi[f0 + i]); B.append(fi[f0 + j]); E.append(f0)
            a, b, f0 = (np.concatenate(q) if q else np.zeros(0, np.int64) for q in (A, B, E))
            keep = (a != b) & ~(seen[a] & seen[b])
            a, b, f0 = a[keep], b[keep], f0[keep]
            z = {'a': a.astype(np.int32), 'b': b.astype(np.int32),
                 'length': np.linalg.norm(self.V[e[f0, 0]] - self.V[e[f0, 1]], axis=1).astype(np.float32)}
            np.savez(p, **z)
        self._uedges = (z['a'], z['b'], z['length'])
        return self._uedges

    def _joins(self, cand, core):
        """of the unseen faces cand (mask), those that join the photographed faces core (mask): the set with the
        shortest outline, the smallest one of equal sets (minimum cut: core on one side, every face that is neither
        core nor cand on the other, the edges' lengths as capacities)"""
        from scipy.sparse import coo_matrix, csr_matrix
        from scipy.sparse.csgraph import maximum_flow, breadth_first_order
        out = np.zeros(len(cand), bool)
        ci = np.nonzero(cand)[0]
        a, b, w = self.unseen_edges()
        m = cand[a] | cand[b]
        if not len(ci) or not m.any():
            return out
        a, b, w = a[m], b[m], w[m].astype(np.float64)
        idx = np.full(len(cand), -1, np.int64); idx[ci] = np.arange(len(ci))
        n = len(ci); src, snk = n, n + 1
        ia = np.where(cand[a], idx[a], np.where(core[a], src, snk)); ib = np.where(cand[b], idx[b], np.where(core[b], src, snk))
        cap = np.round(w / max(w.sum(), 1e-300) * 1e9).astype(np.int64)      # the flow works in integers: a billionth of all edges
        G = coo_matrix((np.r_[cap, cap], (np.r_[ia, ib], np.r_[ib, ia])), shape=(n + 2, n + 2)).tocsr()
        G.setdiag(0); G.eliminate_zeros()
        G = csr_matrix((G.data.astype(np.int32), G.indices, G.indptr), shape=G.shape)
        R = (G - maximum_flow(G, src, snk).flow).tocsr()                     # what is left of the capacities
        R.data = np.maximum(R.data, 0); R.eliminate_zeros()
        reach = breadth_first_order(R, src, directed=True, return_predecessors=False)
        out[ci[reach[reach < n]]] = True
        return out

    # ------------------------------------------------------------------ per-view observations and robust fusion
    def _obs(self):
        p = os.path.join(self.d4, 'obs.npz')
        if not os.path.exists(p):
            R, Vw, Lm, Nn, Sa, Lb, Fp = [], [], [], [], [], [], []
            sat_any = np.zeros(self.nobs, bool)
            for k in range(len(self.vnames)):
                fid = np.asarray(self.z['fid'][k]); ok = self._px_ok(k)
                # a saturated pixel that does not count as an observation (pxkeep R2: at the border of a clipped patch)
                # still says that its texel reaches the clip level, or lies beside something that does: the texel stays
                # censored (_fused), so its unclipped views are not read as "exactly this bright" (the lamps' evidence)
                so = (fid >= 0) & ~ok & np.asarray(self.z['sat'][k])
                if so.any():
                    fs = fid[so]; bs1, bs2 = self.bary(fs, np.asarray(self.z['pos'][k])[so].astype(np.float64))
                    ts = self.texel_of(fs, bs1, bs2)
                    js = np.minimum(np.searchsorted(self.tex_id, ts), self.nobs - 1)
                    sat_any[js[self.tex_id[js] == ts]] = True
                P = np.asarray(self.z['pos'][k])[ok].astype(np.float64); f = fid[ok]
                b1, b2 = self.bary(f, P); t = self.texel_of(f, b1, b2)
                i = np.minimum(np.searchsorted(self.tex_id, t), self.nobs - 1)
                good = self.tex_id[i] == t
                lo = np.asarray(self.z['lo'][k])[ok].astype(np.float32)[good]
                hi = np.asarray(self.z['hi'][k])[ok].astype(np.float32)[good]
                sat = np.asarray(self.z['sat'][k])[ok][good]
                d = self._view_dirs(k)[ok][good]
                cos = np.abs((d * self.Nf[f[good]]).sum(-1))
                fp = np.asarray(self.z['dist'][k])[ok][good] / self.f / np.maximum(cos, 1e-3)   # pixel footprint (m)
                row = i[good]
                mid = 0.5 * (lo + np.minimum(hi, 1.0))
                u, inv = np.unique(row, return_inverse=True)
                cu = np.bincount(inv[~sat], None, len(u))
                S = np.stack([np.bincount(inv[~sat], mid[~sat, c], len(u)) for c in range(3)], 1)
                cs = np.bincount(inv[sat], None, len(u))
                LB = np.zeros((len(u), 3), np.float32); np.maximum.at(LB, inv[sat], lo[sat])
                FP = np.bincount(inv, fp, len(u)) / np.bincount(inv, None, len(u))
                R.append(u); Vw.append(np.full(len(u), k, np.int16)); Lm.append((S / np.maximum(cu, 1)[:, None]).astype(np.float32))
                Nn.append(cu.astype(np.int16)); Sa.append(cs > 0); Lb.append(LB); Fp.append(FP.astype(np.float32))
                # the cells of this view that a pixel observes without landing in them (_gather): one pixel each
                gp, gc, gx = self._gather()
                x = gx[gp[k]:gp[k + 1]]
                if len(x):
                    rg = np.searchsorted(self.tex_id, gc[gp[k]:gp[k + 1]])
                    assert (self.tex_id[rg] == gc[gp[k]:gp[k + 1]]).all() and not np.isin(rg, u).any()
                    lo = np.asarray(self.z['lo'][k]).reshape(-1, 3)[x].astype(np.float32); hi = np.asarray(self.z['hi'][k]).reshape(-1, 3)[x].astype(np.float32)
                    sat = np.asarray(self.z['sat'][k]).reshape(-1)[x]
                    cos = np.abs((self._view_dirs(k).reshape(-1, 3)[x] * self.Nf[self.fo[rg]]).sum(-1))
                    fp = np.asarray(self.z['dist'][k]).reshape(-1)[x] / self.f / np.maximum(cos, 1e-3)
                    R.append(rg); Vw.append(np.full(len(rg), k, np.int16))
                    Lm.append(np.where(sat[:, None], 0, 0.5 * (lo + np.minimum(hi, 1.0))).astype(np.float32))
                    Nn.append((~sat).astype(np.int16)); Sa.append(sat); Lb.append(np.where(sat[:, None], lo, 0).astype(np.float32)); Fp.append(fp.astype(np.float32))
            R, Vw, Lm, Nn, Sa, Lb, Fp = map(np.concatenate, (R, Vw, Lm, Nn, Sa, Lb, Fp))
            o = np.lexsort((Vw, R))
            np.savez(p, row=R[o].astype(np.int32), view=Vw[o], L=Lm[o], n=Nn[o], sat=Sa[o], lb=Lb[o], fp=Fp[o], sat_any=sat_any)
        z = np.load(p)
        self.obs_row, self.obs_view, self.obs_L, self.obs_n, self.obs_sat, self.obs_lb, self.obs_fp = (
            z['row'], z['view'], z['L'], z['n'], z['sat'], z['lb'], z['fp'])
        self.obs_sat_any = z['sat_any']
        self.row_ptr = np.searchsorted(self.obs_row, np.arange(self.nobs + 1))

    def _fused(self):
        """per texel and channel: a robust (Huber, scale from the spread across views) multi-view mean of the
        unsaturated observations, its noise variance in log units, and the number of views. Highlights and outlier
        views are down-weighted, not cut. A view whose pixel is larger than the texel saw a blur of this texel and
        its neighbours: its weight is the share of the pixel's area that belongs to the texel, (cell / footprint)^2,
        at most 1, so the fused value keeps the sharpness of the closest views (a shadow edge is not smeared by
        distant photos)."""
        p = os.path.join(self.d4, 'fused.npz')
        if os.path.exists(p):
            z = np.load(p); self.fL, self.fvar, self.fnv = z['L'], z['var'], z['nv']
            self.cens, self.cbound = z['cens'], z['cbound']
            return
        r = self.obs_row.astype(np.int64); m = ~self.obs_sat & (self.obs_n > 0)
        r, x = r[m], self.obs_L[m].astype(np.float64)
        wf = np.minimum(1.0, self.cell_area[r] / np.maximum(self.obs_fp[m], 1e-9) ** 2)    # area share of the texel in the pixel
        nt = self.nobs
        cnt = np.bincount(r, None, nt)
        swf = np.bincount(r, wf, nt)
        mu = np.stack([np.bincount(r, wf * x[:, c], nt) for c in range(3)], 1) / np.maximum(swf, 1e-12)[:, None]
        for _ in range(4):
            dev = x - mu[r]
            mad = np.stack([np.bincount(r, wf * np.abs(dev[:, c]), nt) for c in range(3)], 1) / np.maximum(swf, 1e-12)[:, None]
            q = 1.0 / 255 / np.sqrt(12)                       # rounding of one 8-bit code at mid-tones, linear units
            s = np.maximum(1.4826 * mad, q)                   # robust scale per texel
            u = np.abs(dev) / s[r]
            w = wf[:, None] * np.where(u <= 1.345, 1.0, 1.345 / np.maximum(u, 1e-12))   # Huber (standard 95% efficiency)
            sw = np.stack([np.bincount(r, w[:, c], nt) for c in range(3)], 1)
            mu = np.stack([np.bincount(r, w[:, c] * x[:, c], nt) for c in range(3)], 1) / np.maximum(sw, 1e-12)
        dev = x - mu[r]
        var = np.stack([np.bincount(r, wf * dev[:, c] ** 2, nt) for c in range(3)], 1) / np.maximum(swf, 1e-12)[:, None]
        # effective number of views (weights): n_eff = (sum w)^2 / sum w^2
        neff = swf ** 2 / np.maximum(np.bincount(r, wf * wf, nt), 1e-12)
        # noise of the fused value: spread across views / n_eff, at least the rounding of the codes
        qv = (1.0 / 255) ** 2 / 12
        fvar = (np.maximum(var, qv) / np.maximum(neff, 1)[:, None]) / np.maximum(mu, 1e-4) ** 2
        fvar[cnt == 0] = np.inf
        # censored texels: any view saturated. Exposure is the same in every photo, so a matte texel clipped in one view
        # is at the clip level everywhere; the unclipped views of such a texel are the low tail and bias the mean
        # down. Its value is only a lower bound: the largest decoded lower bound of its clipped views (per channel).
        rs = self.obs_row.astype(np.int64)[self.obs_sat]
        cb = np.zeros((nt, 3)); np.maximum.at(cb, rs, self.obs_lb[self.obs_sat].astype(np.float64))
        cens = np.zeros(nt, bool); cens[rs] = True
        cens |= np.asarray(self.obs_sat_any, bool)      # and a texel with a saturated pixel that was not taken as an observation (_obs)
        self.fL, self.fvar, self.fnv = mu.astype(np.float32), fvar.astype(np.float32), cnt.astype(np.int16)
        self.cens, self.cbound = cens, np.maximum(cb, mu).astype(np.float32)
        np.savez(p, L=self.fL, var=self.fvar, nv=self.fnv, cens=self.cens, cbound=self.cbound)

    # ------------------------------------------------------------------ neighbour pairs (same part, adjacent texels)
    def texel_centres(self, rows=None):
        rows = np.arange(self.nobs) if rows is None else rows
        w = self.cb[rows].astype(np.float64)              # a point of the cell that lies on the face (_cell_bary)
        Fv = self.F[self.fo[rows]]
        return w[:, 0:1] * self.V[Fv[:, 0]] + w[:, 1:2] * self.V[Fv[:, 1]] + w[:, 2:3] * self.V[Fv[:, 2]]

    def _pairs(self):
        """adjacent texels (1.6 x the larger cell: the diagonal neighbour of a grid), on any surface: lptk6 has no
        objects, so pairs are geometric and their users keep only pairs within one region (same_region)"""
        p = os.path.join(self.d4, 'pairs_geo.npz')
        if not os.path.exists(p):
            from scipy.spatial import cKDTree
            C = self.texel_centres()
            tree = cKDTree(C)
            d, nb = tree.query(C, k=7, workers=-1)
            i = np.repeat(np.arange(self.nobs), 6); j = nb[:, 1:].ravel(); dd = d[:, 1:].ravel()
            ok = (j < self.nobs) & np.isfinite(dd)
            i, j, dd = i[ok], j[ok], dd[ok]
            ok = dd <= 1.6 * np.maximum(self.cell[i], self.cell[j])
            i, j = i[ok], j[ok]
            a, b = np.minimum(i, j), np.maximum(i, j)
            key = np.unique(a.astype(np.int64) * self.nobs + b)
            np.savez(p, i=(key // self.nobs).astype(np.int32), j=(key % self.nobs).astype(np.int32))
        z = np.load(p)
        self.pi, self.pj = z['i'], z['j']

    def same_region(self, i, j):
        """mask of the pairs (i, j) whose texels are in one region"""
        return self.reg_row[i] == self.reg_row[j]

    # ------------------------------------------------------------------ points inside texels (area sampling)
    def texel_points_t(self, rows_t, uv):
        """rows_t (k,) observed-texel rows, uv (n,2) points in the unit cell shared by all rows, or (k,n,2) each row its
        own -> P (k, n, 3) on the GPU. v picks the height among the cell's rows that reach the face, u the place along
        that row's part on the face (cell_span): a cell at the face's slanted sides is cut by them."""
        f = self.fo_t[rows_t]
        nu, nv, kap = self.tnu_t[f].float()[:, None], self.tnv_t[f].float()[:, None], self.tkap_t[f][:, None]
        i, j = self.ti_t[rows_t].float()[:, None], self.tj_t[rows_t].float()[:, None]
        u, v = (uv[:, 0][None], uv[:, 1][None]) if uv.dim() == 2 else (uv[..., 0], uv[..., 1])
        y0, ytop, row = cell_span(torch, i, j, nu, nv, kap)
        y = y0 + v * (ytop - y0)
        xa, xb = row(y)
        x = xa + u * (xb - xa).clamp(min=0)
        bq = x - kap * y
        w = torch.stack([1 - bq - y, bq, y], -1).clamp(0, 1)                       # weights of p, q, r
        W = torch.zeros_like(w).scatter_(2, self.tperm_t[f][:, None, :].expand(-1, w.shape[1], -1), w)
        Fv = self.Ft[f]
        a, b, c = self.Vt[Fv[:, 0]], self.Vt[Fv[:, 1]], self.Vt[Fv[:, 2]]
        return W[..., 0:1] * a[:, None] + W[..., 1:2] * b[:, None] + W[..., 2:3] * c[:, None]

    @staticmethod
    def offset_t(P):
        return 16 * 2.0 ** -23 * torch.clamp(P.abs().amax(-1, keepdim=True), min=1.0)

    # ------------------------------------------------------------------ step 0: unseen texels of seen faces
    def _near_levels(self):
        """for every coarse block of a face's texel grid that holds observed texels (the same blocks as lptk3's levels),
        the observed texel nearest to the block centre. A lookup that misses its own texel takes this one texel's
        radiance (and its distance) instead of the block's mean: no value stands for a whole block."""
        p = os.path.join(self.d4, 'near_levels.npz')
        if not os.path.exists(p):
            out = {}
            f = self.fo.astype(np.int64); nv = self.tex_nv[self.fo]
            for l in range(1, len(self.lev) + 1):
                nl = -(-nv // (1 << l))
                key = (f << 26) | ((self.ti >> l) * nl + (self.tj >> l))
                ci = ((self.ti >> l) + 0.5) * (1 << l); cj = ((self.tj >> l) + 0.5) * (1 << l)
                dist = ((self.ti + 0.5 - ci) * self.cell_u) ** 2 + ((self.tj + 0.5 - cj) * self.cell_v) ** 2
                o = np.lexsort((dist, key))
                k_sorted = key[o]
                first = np.concatenate([[True], k_sorted[1:] != k_sorted[:-1]])
                ku, rep = k_sorted[first], o[first]
                assert np.array_equal(ku, self.lev[l - 1][0]), 'levels differ from the cache'
                out['rep%d' % l] = rep.astype(np.int32)
            np.savez(p, **out)
        z = np.load(p)
        self.rep_t = [T(z['rep%d' % l], torch.int64) for l in range(1, len(self.lev) + 1)]
        self.C_t = T(self.texel_centres())

    def _variogram(self):
        """how much the photo radiance of two observed texels of the same face differs, as a function of their
        distance: robust spread of |log L_i - log L_j| in distance bins (monotone). It is the uncertainty of taking a
        texel's value for a point at distance d. Measured, no constants."""
        p = os.path.join(self.d4, 'variogram.npz')
        if not os.path.exists(p):
            ok = (~self.cens) & np.isfinite(self.fvar).all(1) & (self.fL > 0).all(1)
            rng = np.random.default_rng(0)
            start = np.searchsorted(self.fo, self.fo, side='left'); end = np.searchsorted(self.fo, self.fo, side='right')
            cand = np.nonzero(ok & (end - start >= 2))[0]
            i = rng.choice(cand, min(len(cand), 3_000_000), replace=False)
            j = start[i] + (rng.random(len(i)) * (end[i] - start[i])).astype(np.int64)
            keep = (j != i) & ok[j]
            i, j = i[keep], j[keep]
            a, b = self.pi, self.pj                                          # adjacent pairs for the short distances
            kk = rng.choice(len(a), min(len(a), 1_000_000), replace=False)
            a, b = a[kk], b[kk]; m2 = ok[a] & ok[b] & (self.fo[a] == self.fo[b])    # same face, as the far pairs
            i = np.concatenate([i, a[m2]]); j = np.concatenate([j, b[m2]])
            C = self.texel_centres()
            d = np.linalg.norm(C[i] - C[j], axis=1)
            dl = np.abs(np.log(self.fL[i].mean(1)) - np.log(self.fL[j].mean(1)))
            g = d > 0
            d, dl = d[g], dl[g]
            edges = np.quantile(np.log(d), np.linspace(0, 1, 25))
            k = np.clip(np.searchsorted(edges, np.log(d)) - 1, 0, len(edges) - 2)
            cen = np.array([np.exp(np.median(np.log(d[k == q]))) for q in range(len(edges) - 1)])
            sp = np.array([1.4826 * np.median(dl[k == q]) for q in range(len(edges) - 1)])
            sp = np.maximum.accumulate(sp)
            np.savez(p, d=cen, s=sp)
        z = np.load(p)
        self.vg_d, self.vg_s = z['d'], z['s']
        self.vg_ld_t, self.vg_s_t = T(np.log(z['d'])), T(z['s'])

    def borrow_sd(self, d):
        """relative uncertainty (log units) of using a texel's radiance at distance d (GPU tensor)"""
        x = torch.log(d.clamp(min=1e-9))
        q = torch.clamp(torch.searchsorted(self.vg_ld_t, x), 1, len(self.vg_ld_t) - 1)
        x0, x1 = self.vg_ld_t[q - 1], self.vg_ld_t[q]
        w = ((x - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0, 1)
        return self.vg_s_t[q - 1] * (1 - w) + self.vg_s_t[q] * w

    # ------------------------------------------------------------------ cache lookup on the GPU
    MIRROR_BOUNCES = 4      # a ray between mirrors is followed this many times, then reads the last mirror as photographed (work bound)

    def texel_id_t(self, fid, P):
        """the texel (global id) of points P on faces fid, with its face's number of cells across (nv: what the
        coarser levels' keys are made with) and its grid indices (GPU)"""
        d = P - self.to_t[fid]              # from the face's frame (single-precision barycentric weights cancel on thin faces)
        x = (d * self.tgu_t[fid]).sum(-1); y = (d * self.tgv_t[fid]).sum(-1)
        nu, nv = self.tnu_t[fid], self.tnv_t[fid]
        ii = torch.minimum(torch.floor(x * nu).long().clamp(min=0), nu - 1)
        jj = torch.minimum(torch.floor(y * nv).long().clamp(min=0), nv - 1)
        return self.toff_t[fid] + ii * nv + jj, nv, ii, jj

    def set_mirrors(self, regions, tint=None):
        """STEP26: the regions the agent said are mirrors (region ids), with their reflectance ((len(regions), 3); 1
        until it is measured, mirror6). A ray that meets a mirror goes on along the reflected direction and reads what
        it meets there, times the reflectance (lookup_t with D): the same kind of statement as clear glass, which is
        taken out of every ray. None / empty: no mirrors."""
        regions = [int(r) for r in (regions or [])]
        if not regions:
            self.mirror_face_t = None; self.mirror_tint_t = None; self.mirror_regions = []
            return
        self.mirror_face_t = T(np.isin(self.reg_face, regions), torch.bool)
        tn = np.ones((len(self.names), 3), np.float32)
        if tint is not None:
            tn[regions] = np.asarray(tint, np.float32).reshape(len(regions), 3)
        self.mirror_tint_t = T(tn)
        self.mirror_regions = regions

    def _reflect(self, fid, P, D):
        """rays that meet a mirror face followed along the reflected direction until they meet something else, leave the
        scene, or have been reflected MIRROR_BOUNCES times: the face and point they end on, their direction there, the
        product of the reflectances of the mirrors met (m,3), and which rays left the scene"""
        fid, P, D = fid.clone(), P.clone(), D.clone()
        m = len(fid)
        mult = torch.ones((m, 3), device=DEV); esc = torch.zeros(m, dtype=torch.bool, device=DEV)
        act = self.mirror_face_t[fid]
        for _ in range(self.MIRROR_BOUNCES):
            idx = act.nonzero().squeeze(1)
            if not len(idx):
                break
            nr = self.Nft[fid[idx]]; d = D[idx]
            dn = (d * nr).sum(-1, keepdim=True)
            dr = d - 2 * dn * nr
            o = P[idx] - torch.sign(dn) * nr * (4 * self.offset_t(P[idx]))      # back on the side the ray came from
            t2, f2 = self.cast_t(o, dr)
            hit = torch.isfinite(t2)
            mult[idx] = mult[idx] * self.mirror_tint_t[self.obj_t[fid[idx]]]
            D[idx] = dr
            P[idx[hit]] = o[hit] + dr[hit] * t2[hit, None]
            fid[idx[hit]] = f2[hit]
            esc[idx[~hit]] = True
            act = torch.zeros_like(act)
            act[idx[hit]] = self.mirror_face_t[f2[hit]]
        return fid, P, D, mult, esc

    def lookup_t(self, fid, P, with_dist=False, raw=False, with_row=False, D=None, with_fid=False):
        """what a ray reads where it meets the geometry (GPU): L (m,3), state (m,):
          -1 (with mirrors) the ray was reflected by a mirror and left the scene (counted with the escaped rays),
          0 measured (the cached photo radiance of the texel),
          1 saturated in every view (the lower bound the photos give),
          2 unseen texel of a seen face (the observed texel nearest to its block centre),
          3 a side no photo saw, with no face fill (unknown),
          4 a texel that shows a lamp itself or a value borrowed from one (0: the explicit light carries it; not with raw),
          5 face fill (needs D): a face no photo saw, or the side of an observed face that no photo saw (the back of a
            curtain seen from the window): the albedo of the model x the irradiance on that side (set_face_fill).
        With D, a ray that meets a mirror (set_mirrors) is followed along its reflection first, and what it reads is
        multiplied by the reflectance of the mirror.
        with_dist: also the distance to the texel whose value was taken (0 for the texel itself, inf otherwise).
        with_row: also the row of that texel (-1 when none). with_fid: also the face the reading was taken on (after
        mirrors)."""
        mult = esc = None
        if D is not None and not raw and getattr(self, 'mirror_face_t', None) is not None:
            fid, P, D, mult, esc = self._reflect(fid, P, D)
        t, n, ii, jj = self.texel_id_t(fid, P)
        q = torch.clamp(torch.searchsorted(self.tid_t, t), max=self.nobs - 1)
        found = self.tid_t[q] == t
        L = torch.where(found[:, None], self.tL_t[q], torch.zeros(1, device=DEV))
        st = torch.where(found, torch.where(self.tcnt_t[q] > 0, 0, 1), 3)
        er = None if raw else getattr(self, 'emit_row_t', None)
        if er is not None:          # texels the agent said show a light source itself: the explicit light carries it
            em_r = found & er[q]
            L = torch.where(em_r[:, None], torch.zeros(1, device=DEV), L); st = torch.where(em_r, 4, st)
        dist = torch.where(found, torch.zeros_like(L[:, 0]), torch.full_like(L[:, 0], float('inf')))
        row = torch.where(found, q, torch.full_like(q, -1))
        miss = (~found).nonzero().squeeze(1)
        for l, (ku, Lk) in enumerate(self.lev_t, 1):
            if len(miss) == 0:
                break
            nl = -(-n[miss] // (1 << l))
            key = (fid[miss] << 26) | ((ii[miss] >> l) * nl + (jj[miss] >> l))
            qq = torch.clamp(torch.searchsorted(ku, key), max=len(ku) - 1)
            ok = ku[qq] == key
            hit_ = miss[ok]
            rep = self.rep_t[l - 1][qq[ok]]
            L[hit_] = self.tL_t[rep]
            dist[hit_] = (P[hit_] - self.C_t[rep]).norm(dim=-1)
            row[hit_] = rep
            st[hit_] = 2
            if er is not None:      # STEP19: borrowed from a lamp patch: the light carries it too
                lr = er[rep]
                L[hit_[lr]] = 0; st[hit_[lr]] = 4
            miss = miss[~ok]
        if D is not None and not raw:
            front = (D * self.Nft[fid]).sum(-1) < 0                         # the ray meets the side the normal points to
            # a side no photo saw: a face with no observed texel, or the side of an observed face that the photos did
            # not see (STEP21 B1: the back of a curtain seen from the window read the photo of its room side). It
            # reads the face fill of that side where the model has one, else it is unknown
            has = (row >= 0) & (st != 4)
            need = has & (front != (self.side_t[row.clamp(min=0)] > 0))
            need[miss] = True
            idx = need.nonzero().squeeze(1)
            if len(idx):
                L[idx] = 0; st[idx] = 3; dist[idx] = float('inf')
                ff = getattr(self, 'face_fill_t', None)
                if ff is not None:
                    fr_, f_ = front[idx], fid[idx]
                    okf = getattr(self, 'face_fill_ok_t', None)
                    ok = torch.where(fr_, okf[0][f_], okf[1][f_]) if okf is not None else torch.ones_like(fr_)
                    L[idx[ok]] = torch.where(fr_[ok][:, None], ff[0][f_[ok]], ff[1][f_[ok]]); st[idx[ok]] = 5
        if mult is not None:
            L = L * mult
            if esc.any():
                L[esc] = 0; st[esc] = -1; row[esc] = -1; dist[esc] = float('inf')
        out = (L, st)
        if with_dist:
            out = out + (dist,)
        if with_row:
            out = out + (row,)
        if with_fid:
            out = out + (fid,)
        return out

    def saturated_blocks(self, exclude=None):
        """lptk6: texels saturated in every view they were seen in (lookup state 1), joined into blocks through
        adjacent pairs of one region (no brightness threshold: code 255 decides). exclude (nobs,) bool: texels left out
        (the agent's lamp patches: the explicit light carries them). Returns (block_row (nobs,) int64, -1: none; nb)."""
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        sat = (self.tex_cnt == 0) & (self.tex_sat > 0)
        if exclude is not None:
            sat = sat & ~np.asarray(exclude, bool)
        if not sat.any():
            return np.full(self.nobs, -1, np.int64), 0
        m = sat[self.pi] & sat[self.pj] & self.same_region(self.pi, self.pj)
        i, j = self.pi[m].astype(np.int64), self.pj[m].astype(np.int64)
        A = sp.coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(self.nobs, self.nobs)).tocsr()
        _, lab = connected_components(A, directed=False)
        _, blk = np.unique(lab[sat], return_inverse=True)
        out = np.full(self.nobs, -1, np.int64); out[np.nonzero(sat)[0]] = blk
        return out, int(blk.max()) + 1

    def set_gloss(self, rows, diffuse, m, b, F0, alpha, lights, world, keep=False):
        """STEP26 section 44 (lptk6's first version, STEP24 section 5; taken out in STEP26 when the rays ran on the CPU):
        the texels a material fit gave a highlight layer. The cached photo radiance of such a texel is the cameras'
        average, highlight toward the cameras included; the cameras mostly look level and into the reflections of the
        windows, so a ceiling above a glossy table read up to twice the light the table sends up. A ray that meets
        such a texel reads its diffuse part plus what its highlight layer reflects toward the ray (gloss_correction).
        rows (k,): fitted texels; diffuse (k,3): their diffuse part; m (k,) metallic, b (k,3) = m x metal colour,
        F0 (k,), alpha (k,): their highlight parameters; lights, world: the model's (the light samples, escaping
        rays). rows None: no such texels (every ray reads the cached radiance). keep: the texels set before that are
        not among rows stay as they were (a material fit of some views only)."""
        if rows is None or not len(rows):
            self.gloss = None
            return
        import mat4
        r = torch.as_tensor(np.asarray(rows), dtype=torch.int64, device=DEV)
        t = lambda a_: torch.as_tensor(np.asarray(a_, np.float32), device=DEV)
        d_, m_, b_, f_, al_ = t(diffuse).reshape(-1, 3), t(m), t(b).reshape(-1, 3), t(F0), t(alpha)
        ok = torch.isfinite(d_).all(1) & (d_ >= 0).all(1) & torch.isfinite(m_) & torch.isfinite(f_) & torch.isfinite(al_) & ((m_ > 0) | (f_ > 0))
        has = torch.zeros(self.nobs, dtype=torch.bool, device=DEV); has[r[ok]] = True
        full = lambda v, w: torch.zeros((self.nobs,) + tuple(v.shape[1:]), device=DEV).index_copy_(0, r[ok], v[ok]) if w else None
        F0r = full(f_, True)
        new = {'has_row': has, 'diffuse': full(d_, True), 'm': full(m_, True), 'b': full(b_, True), 'F0': F0r,
               'alpha': full(al_, True).clamp(min=1e-4)}
        g0 = getattr(self, 'gloss', None)
        if keep and g0 is not None:
            given = torch.zeros(self.nobs, dtype=torch.bool, device=DEV); given[r] = True
            old_ = g0['has_row'] & ~given
            for k_ in new:
                new[k_] = torch.where(old_ if new[k_].dim() == 1 else old_[:, None], g0[k_], new[k_])
        uF, inv = torch.unique(new['F0'], return_inverse=True)
        okp = ~np.asarray(self.cens, bool) & np.isfinite(self.fL).all(1)
        # the scene's mean photo radiance (luminance): the scale a highlight is compared with in gloss_correction's roulette
        lref = float((self.fL[okp].astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])).mean()) if okp.any() else 1.0
        self.gloss = {**new, 'favg': mat4.favg_diel(uF)[inv], 'lref': max(lref, 1e-9),
                      'lights': [dict(L) for L in lights if L['type'] != 'emitter'],
                      'world': torch.as_tensor(np.asarray(world, np.float32), device=DEV)}

    def gloss_correction(self, Hp, Df, rows, st, keys, seed, L0, ray=None):
        """the direction-dependent part of a glossy texel's highlight for rays meeting it (STEP24 section 5; back in
        STEP26 section 44): the reading L0 (the cached photo radiance: the cameras' average, highlight included)
        becomes the texel's diffuse part (the material fit's: the photo minus the fitted highlights) plus the
        highlight toward the ray's origin, from the texel's fitted parameters. Returns that minus L0 (added to the
        reading by the caller). The highlight toward
        the origin is estimated with one ray sampled from the GGX lobe (reading what it meets as any ray does, one
        level) and one sample on one light (chosen by strength), combined by the balance heuristic. Every glossy hit
        gets it: subtracting the cameras' average only on a random share of the hits (weight 1 / share) gave readings
        far below 0 and doubled the irradiance's noise (bedroom: median MC error 0.028 -> 0.043, some E below 0).
        STEP26 section 44 part 9: ray (len(Hp),): each ray's index among its receiving texel's rays: every ray then has
        its own random numbers (without it the numbers are keyed by the receiving texel alone: its rays then share one
        lobe sample and one light sample), made for the selected hits only. And Russian roulette on
        the size of what is corrected: a hit is corrected with probability p = min(1, max(h / lref, R)) and the
        correction divided by p (unbiased): h the texel's highlight toward the cameras (its photo minus its diffuse
        part; what the correction takes away), lref the scene's mean photo radiance, R the reflectance of its highlight
        layer toward the ray (what the correction can add, in units of the radiance it reflects). A texel whose
        highlight matters is corrected at every hit as before; a wall whose fit left F0 = 1e-4 once in a thousand
        (kitchen: 211 s of the bake's second pass went to such hits)."""
        out = torch.zeros((len(Hp), 3), device=DEV)
        g = getattr(self, 'gloss', None)
        if g is None or not len(Hp):
            return out
        sel = (rows >= 0) & ((st == 0) | (st == 2))
        sel = sel & g['has_row'][rows.clamp(min=0)]
        idx = sel.nonzero().squeeze(1)
        if not len(idx):
            return out
        import mat4, lights4
        pw = None
        if ray is not None:
            r = rows[idx]
            mo_ = ((-Df[idx]) * self.Nt_row[r]).sum(-1).clamp(min=1e-4)
            w3 = torch.tensor([0.2126, 0.7152, 0.0722], device=DEV)
            h_ = ((L0[idx] - g['diffuse'][r]).clamp(min=0) @ w3) / g['lref']
            R_ = (1 - g['m'][r]) * mat4.lobe_Fbar(mo_, g['alpha'][r], g['F0'][r]) + g['m'][r]
            p_ = torch.maximum(h_, R_).clamp(min=1e-6, max=1.0)
            live = pair_u01(keys[idx], ray[idx], 1, seed + 0x2B2C)[:, 0] < p_
            idx = idx[live]; pw = (1.0 / p_[live])[:, None]
            if not len(idx):
                return out
        r = rows[idx]
        n = self.Nt_row[r]; wo = -Df[idx]
        y = Hp[idx]
        mo = (wo * n).sum(-1).clamp(min=1e-4)
        m, b, F0, al = g['m'][r], g['b'][r], g['F0'][r], g['alpha'][r]
        a2 = al * al
        n1 = mat4.ior_exact(F0)
        E_, Ea = mat4.lobe_E(mo, al)
        sd = mat4.ms_scale(E_, Ea, g['favg'][r])
        c = torch.where(m[:, None] > 0, (b / m[:, None].clamp(min=1e-6)).clamp(0, 1), torch.ones_like(b))
        sm = mat4.ms_scale(E_[:, None], Ea[:, None], c + (1 - c) / 21)

        def fterm(oh, sub=None):
            """the Fresnel-weighted colour of the highlight (dielectric layer + metal layer) at half-vector cosines oh"""
            m_, sd_, n1_, sm_, b_ = (m, sd, n1, sm, b) if sub is None else (m[sub], sd[sub], n1[sub], sm[sub], b[sub])
            f5 = (1 - oh) ** 5
            return ((1 - m_) * sd_ * mat4.F_diel(oh, n1_))[:, None] + sm_ * (b_ * (1 - f5)[:, None] + (m_ * f5)[:, None])
        tt, bb = frame_t(n)
        uu = texel_u01(keys[idx], 1, 6, seed + 0x2B2B)[:, 0] if ray is None else pair_u01(keys[idx], ray[idx], 6, seed + 0x2B2B)
        # BSDF sample: H from D(alpha), wi the reflection of wo
        ct = torch.sqrt((1 - uu[:, 0]) / (1 + (a2 - 1) * uu[:, 0]).clamp(min=1e-12)).clamp(max=1)
        stn = (1 - ct * ct).clamp(min=0).sqrt(); ph = 2 * math.pi * uu[:, 1]
        H = (stn * ph.cos())[:, None] * tt + (stn * ph.sin())[:, None] * bb + ct[:, None] * n
        oh = (wo * H).sum(-1)
        wi = 2 * oh[:, None] * H - wo
        mi = (wi * n).sum(-1)
        okb = (mi > 0) & (oh > 0)
        pb = mat4.D_ggx(ct, a2) * ct / (4 * oh.clamp(min=1e-9))                 # pdf of wi (solid angle)
        lights = g['lights']
        if lights:
            xs = torch.as_tensor([float(np.mean(L.get('x', [1, 1, 1]))) for L in lights], device=DEV).clamp(min=0)
            q = xs / xs.sum() if float(xs.sum()) > 0 else torch.full_like(xs, 1.0 / len(lights))
            X = torch.as_tensor(np.array([L.get('x', [1, 1, 1]) for L in lights], float), dtype=torch.float32, device=DEV)
        Lb = torch.zeros((len(idx), 3), device=DEV)
        if okb.any():
            ib = okb.nonzero().squeeze(1)
            O = y[ib] + n[ib] * self.offset_t(y[ib])
            W = wi[ib]
            th, pid = self.cast_t(O, W)
            hit = torch.isfinite(th)
            Lr = torch.zeros((len(ib), 3), device=DEV)
            Lr[~hit] = g['world']
            if hit.any():
                Lh, sth = self.lookup_t(pid[hit], O[hit] + W[hit] * th[hit, None], D=W[hit])
                Lr[hit] = Lh
            if lights:
                tg = torch.where(hit, th, torch.full_like(th, float('inf')))
                first, suns, cov = trans4.lights_first(lights, O, W, tg, escaped=~hit)
                Lr = torch.where(cov[:, None], torch.zeros_like(Lr), Lr)
                # a light's term only on the rays that meet it first (elsewhere it was 0 x a finite weight), in the
                # lights' order as before (STEP26 notes 2026-11-20 item B)
                sun_of = dict(suns)
                met = trans4.group_by(first, len(lights))
                pbi = pb[ib]
                for li, L in enumerate(lights):
                    if L['type'] == 'area':
                        sel = met[li]
                        if not len(sel):
                            continue
                        u_ = torch.full((len(sel),), trans4.unit_radiance(L), device=DEV)
                    elif li in sun_of:
                        sel = (sun_of[li] > 0).nonzero().squeeze(1)
                        if not len(sel):
                            continue
                        u_ = sun_of[li][sel]
                    else:
                        continue
                    pl = self._light_pdf(L, O[sel], W[sel])
                    wl = pbi[sel] / (pbi[sel] + q[li] * pl).clamp(min=1e-30)          # balance heuristic vs light sampling
                    Lr[sel] = Lr[sel] + (u_ * wl)[:, None] * X[li]
            G2 = mat4.G2(mo[ib], mi[ib].clamp(min=1e-6), a2[ib])
            Lb[ib] = Lr * fterm(oh[ib], ib) * (G2 * oh[ib] / (mo[ib] * ct[ib].clamp(min=1e-6)))[:, None]
        Ll = torch.zeros((len(idx), 3), device=DEV)
        if lights:
            pick = torch.searchsorted(torch.cumsum(q, 0).contiguous(), uu[:, 2].contiguous()).clamp(max=len(lights) - 1)
            # every picked light's sample at once (STEP26 notes 2026-11-20 item B): the same arithmetic per sample as
            # light by light (lights4.sample_rows, _light_pdf_rows), one occlusion test, the highlight terms for all
            sl = (q[pick] > 0).nonzero().squeeze(1)
            if len(sl):
                li_s = pick[sl]
                P = y[sl]
                w_, dist, contrib = lights4.sample_rows(self, lights, li_s, P[:, None], n[sl], uu[sl, 3:6][:, None])
                w_, dist, contrib = w_[:, 0], dist[:, 0], contrib[:, 0]
                live = contrib > 0
                O = P + n[sl] * self.offset_t(P)
                dd = dist - (w_ * (n[sl] * self.offset_t(P))).sum(-1)
                occ = torch.zeros_like(live)
                occ[live] = self.occluded_t(O[live], w_[live], (dd[live] * (1 - 1e-4)).clamp(min=0))
                v = live & ~occ
                Hl = w_ + wo[sl]; Hl = Hl / Hl.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                nhl = (Hl * n[sl]).sum(-1).clamp(min=0); ohl = (wo[sl] * Hl).sum(-1).clamp(min=1e-6)
                cil = (w_ * n[sl]).sum(-1).clamp(min=1e-6)
                a2l = a2[sl]
                f = mat4.D_ggx(nhl, a2l) * mat4.G2(mo[sl], cil, a2l) / (4 * mo[sl] * cil)
                pl = self._light_pdf_rows(lights, li_s, O, w_)
                pbl = mat4.D_ggx(nhl, a2l) * nhl / (4 * ohl)
                qs = q[li_s]
                wl = torch.where(torch.isfinite(pl), qs * pl / (qs * pl + pbl).clamp(min=1e-30), torch.ones_like(pl))
                val = (f * math.pi * contrib * wl / qs)[:, None] * X[li_s] * fterm(ohl, sl)
                Ll[sl] = torch.where(v[:, None], val, torch.zeros_like(val))
        est = Lb + Ll
        out[idx] = (g['diffuse'][r] + est - L0[idx]) * (1.0 if pw is None else pw)
        return out

    def _light_pdf_rows(self, lights, li, O, w):
        """_light_pdf for rows that each have their own light (li (m,)): each light on its own rows, as before"""
        out = torch.full((len(O),), float('inf'), device=DEV)
        for j, rows in enumerate(trans4.group_by(li, len(lights))):
            if len(rows) and lights[j]['type'] in ('area', 'sun'):
                out[rows] = self._light_pdf(lights[j], O[rows], w[rows])
        return out

    @staticmethod
    def _light_pdf(L, O, w):
        """solid-angle pdf of light sampling (lights4.sample) for directions w from O; inf for point / spot lights"""
        import lights4
        if L['type'] == 'area':
            x, y, z = lights4.frame(L['direction'], L.get('xaxis'))
            c = torch.as_tensor(L['location'], dtype=torch.float32, device=DEV)
            sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
            A = float(sz[0]) * float(sz[1]) * (math.pi / 4 if L.get('shape', 'rect') == 'disk' else 1.0)
            dz = w @ z
            t = ((c - O) @ z) / torch.where(dz.abs() > 1e-9, dz, torch.full_like(dz, -1e-9))
            cosl = (-dz).clamp(min=1e-9)
            return torch.where(t > 0, t * t / (A * cosl), torch.full_like(t, float('inf')))
        if L['type'] == 'sun':
            half = 0.5 * float(L.get('angle', 0.00918))
            return torch.full((len(O),), 1 / (2 * math.pi * (1 - math.cos(half))), device=DEV)
        return torch.full((len(O),), float('inf'), device=DEV)

    def set_emitter_rows(self, rows, lamp_of=None, names=None):
        """texels that show a light source itself (the agent's statement: "this bright patch is the lamp", not light
        reflected by a surface). The measured incident light takes 0 from them (state 4, like a declared emitter
        object), because the explicit light that stands for the lamp already carries that light. None: no such texels.
        lamp_of (len(rows),) with names: which light each texel was marked as (index into names; emit_lamp_t per row,
        -1: none), so that a view of the patch through a translucent sheet can read that light's radiance."""
        if rows is None:
            self.emit_row_t = None; self.emit_lamp_t = None; self.emit_names = []
            return
        m = np.zeros(self.nobs, bool); m[np.asarray(rows)] = True
        self.emit_row_t = T(m, torch.bool)
        lam = np.full(self.nobs, -1, np.int64)
        if lamp_of is not None:
            lam[np.asarray(rows)] = np.asarray(lamp_of, np.int64)
        self.emit_lamp_t = T(lam, torch.int64); self.emit_names = list(names or [])

    def set_face_fill(self, L_front, L_back, rel_sd, ok=None):
        """STEP19 C: radiance of the sides no photo saw, both sides (nF,3) each, with a relative uncertainty (nF,): an
        albedo times the irradiance there (adjust4.Model.face_fill). ok = (front (nF,), back (nF,)) bool: the sides
        that have a value; the others stay unknown (state 3). None: every unseen side stays unknown."""
        if L_front is None:
            self.face_fill_t = None; self.face_fill_sd_t = None; self.face_fill_ok_t = None
            return
        self.face_fill_t = (T(L_front), T(L_back))
        self.face_fill_sd_t = T(rel_sd)
        self.face_fill_ok_t = None if ok is None else (T(ok[0], torch.bool), T(ok[1], torch.bool))

    def reading_sd(self, st, L, dist, fid):
        """uncertainty (m,3) of what lookup_t returned: borrowed values grow with the distance (the variogram), face fill
        values carry their relative uncertainty, the rest 0 (unknown faces: inf)"""
        sd = torch.zeros_like(L)
        b2 = (st == 2) & torch.isfinite(dist)
        if b2.any():
            sd[b2] = L[b2] * self.borrow_sd(dist[b2])[:, None]
        f5 = st == 5
        if f5.any():
            sd[f5] = L[f5] * self.face_fill_sd_t[fid[f5]][:, None]
        sd[st == 3] = float('inf')
        return sd

    # ------------------------------------------------------------------ rays
    # On the GPU (Mitsuba 3 / OptiX; the rays and the results stay torch tensors on the GPU). STEP26: the CPU caster
    # (Embree, 24 threads) did 0.5 (closest hit) / 1.1 (occlusion) x 10^8 rays per second with a copy to the CPU and
    # back per batch; the GPU 11 / 16 x 10^8, with the same hits (hit or miss 100%, the same face 99.95%, distances to
    # 3e-8 m; the rest are coincident faces at the ray's start). LPTK_RAYS=cpu keeps the CPU caster (for comparisons).
    def _gpu_scene(self, faces=None):
        mi = _mi()
        F = self.F if faces is None else self.F[faces]
        mesh = mi.Mesh('m', vertex_count=len(self.V), face_count=len(F), has_vertex_normals=False, has_vertex_texcoords=False)
        p = mi.traverse(mesh)
        p['vertex_positions'] = mi.Float(np.ascontiguousarray(self.V, np.float32).ravel())
        p['faces'] = mi.UInt32(np.ascontiguousarray(F, np.uint32).ravel())
        p.update()
        return mi.load_dict({'type': 'scene', 'm': mesh})

    @staticmethod
    def _gpu_rays(O, D):
        mi = _mi()
        O = O.reshape(-1, 3).float(); D = D.reshape(-1, 3).float()
        return mi.Ray3f(mi.Point3f(mi.Float(O[:, 0].contiguous()), mi.Float(O[:, 1].contiguous()), mi.Float(O[:, 2].contiguous())),
                        mi.Vector3f(mi.Float(D[:, 0].contiguous()), mi.Float(D[:, 1].contiguous()), mi.Float(D[:, 2].contiguous())))

    def cast_t(self, O, D):
        """closest hit of rays O + t D: t (inf: no hit) and the face met (-1: none), flat GPU tensors"""
        if RAYS_CPU:
            rays = torch.cat([O, D], -1).reshape(-1, 6).float().cpu().numpy()
            h = self.rc.cast_rays(o3d.core.Tensor(rays))
            t = T(h['t_hit'].numpy()); pid = T(h['primitive_ids'].numpy().astype(np.int64), torch.int64)
            return t, torch.where(torch.isfinite(t), pid, torch.full_like(pid, -1))
        if O.numel() == 0:
            return torch.zeros(0, device=DEV), torch.zeros(0, dtype=torch.int64, device=DEV)
        if getattr(self, '_gpu', None) is None:
            self._gpu = self._gpu_scene()
        pi = self._gpu.ray_intersect_preliminary(self._gpu_rays(O, D), coherent=False)
        ok = pi.is_valid().torch().bool()
        t = torch.where(ok, pi.t.torch().float(), torch.full((len(ok),), float('inf'), device=DEV))
        return t, torch.where(ok, pi.prim_index.torch().to(torch.int64), torch.full((len(ok),), -1, dtype=torch.int64, device=DEV))

    def _gpu_occluded(self, scene, O, D, tfar):
        mi = _mi()
        ray = self._gpu_rays(O, D)
        ray.maxt = mi.Float(tfar.reshape(-1).float().contiguous())
        return scene.ray_test(ray, coherent=False).torch().bool()

    def occluded_t(self, O, D, tfar):
        """is anything between O and O + tfar * D (D unit)?"""
        if RAYS_CPU:        # the direction scaled by tfar: Open3D measures t in units of the direction's length
            rays = torch.cat([O, D * tfar[..., None]], -1).reshape(-1, 6).float().cpu().numpy()
            occ = self.rc.test_occlusions(o3d.core.Tensor(rays), tnear=0.0, tfar=1.0)
            return T(occ.numpy(), torch.bool)
        if O.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=DEV)
        if getattr(self, '_gpu', None) is None:
            self._gpu = self._gpu_scene()
        return self._gpu_occluded(self._gpu, O, D, tfar)

    # ------------------------------------------------------------------ measured incident light
    def _gather_core(self, k_all, pts, nrm, n, seed, emit_objs, chunk_rays=CHUNK_RAYS, keys=None, world=None):
        """keys (k_all,): what each point's random numbers are tied to (texel rows; default the point index).
        Also sets last_var (k_all,): the Monte Carlo variance of each estimate (grey; with world = RGB radiance of the
        world, escaped rays count it, as the caller adds fr[:, 0] * world). STEP17 2c: adjacent cells of the
        stratified grid are paired (collapsed strata): (1/n^2) sum over pairs of the squared difference. It is
        slightly high where the integrand changes from cell to cell, never low; where the grid has an odd side, the
        formula for independent samples.
        Rays read by lookup_t: photos on the seen sides (through mirrors along the reflection), the face fill on unseen
        sides, the photos' lower bound on texels saturated in every view, 0 on lamps."""
        keys = torch.arange(k_all, device=DEV) if keys is None else torch.as_tensor(keys, device=DEV)
        kk = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
        world_t = None if world is None else torch.as_tensor(world, dtype=torch.float32, device=DEV)
        VAR = torch.zeros(k_all, device=DEV)
        emit = torch.zeros(len(self.names), dtype=torch.bool, device=DEV)
        if len(emit_objs):
            emit[torch.as_tensor(list(emit_objs), device=DEV)] = True
        E = torch.zeros((k_all, 3), device=DEV); fr = torch.zeros((k_all, 4), device=DEV)
        SD = torch.zeros((k_all, 3), device=DEV)
        ETR = torch.zeros((k_all, 3), device=DEV); ECL = torch.zeros((k_all, 3), device=DEV)   # from translucent / clipped hits
        FTR = torch.zeros(k_all, device=DEV)                                                     # share of rays on translucent
        trm_obj = getattr(self, 'translucent_obj_t', None)
        gl = [L_ for L_ in (getattr(self, 'gather_lights', None) or []) if L_['type'] == 'area']
        ctx = getattr(self, 'trans_ctx', None) if trm_obj is not None else None
        self.last_trans_parts = None; self.last_trans_corr = None
        if ctx is not None:
            nlc = ctx['C_unit'].shape[1]; nc = len(self.translucent_objects)
            if ctx.get('collapse') is None:
                self.last_trans_parts = torch.zeros((k_all, nc, 8 + nlc), device=DEV)
            else:
                self.last_trans_corr = torch.zeros((k_all, 3), device=DEV)
        step = max(1, chunk_rays // n)
        for s in range(0, k_all, step):
            e_ = min(k_all, s + step); k = e_ - s
            N = nrm(s, e_); tt, bb = frame_t(N)
            u = texel_strat(keys[s:e_], n, 2, seed)                        # (k, n, 2): every point its own directions
            uv = texel_u01(keys[s:e_], n, 2, seed + POS_SEED)              # and its own points in the texel
            r, ph = u[..., 0].sqrt(), 2 * math.pi * u[..., 1]
            D = ((r * ph.cos())[..., None] * tt[:, None] + (r * ph.sin())[..., None] * bb[:, None]
                 + (1 - u[..., 0]).clamp(min=0).sqrt()[..., None] * N[:, None])
            P = pts(s, e_, uv)
            O = P + N[:, None] * self.offset_t(P)
            th, pid = self.cast_t(O, D)
            hit = torch.isfinite(th)
            L = torch.zeros((k * n, 3), device=DEV); st = torch.full((k * n,), -1, device=DEV, dtype=torch.int64)
            sdr = torch.zeros((k * n, 3), device=DEV)
            trh = torch.zeros(k * n, dtype=torch.bool, device=DEV)
            rowh = None
            if hit.any():
                Of, Df = O.reshape(-1, 3)[hit], D.reshape(-1, 3)[hit]
                Hp = Of + Df * th[hit, None]
                ph_ = pid[hit]
                Lh, sh, dh, rh, fh = self.lookup_t(ph_, Hp, with_dist=True, with_row=True, with_fid=True, D=Df)
                em = emit[self.obj_t[ph_]]
                if getattr(self, 'gloss', None) is not None:      # glossy texels: the highlight toward this ray
                    ri = (torch.arange(k * n, device=DEV) % n)[hit]                            # every ray its own numbers
                    Lh = Lh + self.gloss_correction(Hp, Df, rh, sh, keys[s:e_].repeat_interleave(n)[hit], seed, Lh, ray=ri)
                # a borrowed value: its uncertainty grows with the distance it was borrowed over; face fill: its own
                sd_h = torch.nan_to_num(self.reading_sd(sh, Lh, dh, fh), posinf=0.0)
                Lh[em] = 0; sh[em] = 4
                L[hit] = Lh; st[hit] = sh; sdr[hit] = sd_h
                if trm_obj is not None:
                    trh[hit] = trm_obj[self.obj_t[ph_]] & ~em & (rh >= 0)
                    rowh = torch.full((k * n,), -1, dtype=torch.int64, device=DEV); rowh[hit] = rh
            # STEP19: a ray that meets an explicit light's emitting surface first reads 0 there (state 4): the light
            # carries that light, as for the texels the agent pointed at as a lamp
            if gl:
                tg = torch.where(hit, th, torch.full_like(th, float('inf'))).reshape(-1)
                cov = trans4.lights_first(gl, O.reshape(-1, 3), D.reshape(-1, 3), tg)[2]
                if cov.any():
                    L[cov] = 0; st[cov] = 4; sdr[cov] = 0
                    trh = trh & ~cov
            if ctx is not None and rowh is not None and trh.any():
                self._trans_parts(ctx, k, n, s, O, D, th, pid, trh, rowh, gl)
            ETR[s:e_] = (L * trh[:, None]).reshape(k, n, 3).sum(1) / n
            FTR[s:e_] = trh.reshape(k, n).float().mean(1)
            ECL[s:e_] = (L * (st == 1)[:, None]).reshape(k, n, 3).sum(1) / n
            L = L.reshape(k, n, 3); st = st.reshape(k, n); sdr = sdr.reshape(k, n, 3)
            known = ((st == 0) | (st == 1) | (st == 2) | (st == 5)).float()
            nk = known.sum(1)
            m_known = (L * known[..., None]).sum(1) / nk.clamp(min=1)[:, None]   # mean radiance of the known hits
            n3 = (st == 3).float().sum(1)
            # unobserved faces: taken as the texel's own known surroundings on average, with that much uncertainty
            if self.unknown == 'zero':     # (old behaviour, for comparison) unobserved faces count 0
                E[s:e_] = (L * known[..., None]).sum(1) / n
            else:
                E[s:e_] = ((L * known[..., None]).sum(1) + n3[:, None] * m_known) / n
            sd = (sdr.sum(1) + n3[:, None] * m_known) / n                          # correlated within a texel: summed
            sd[(nk == 0) & (n3 > 0)] = float('inf')    # unobserved faces and nothing known to estimate them from
            # (a texel whose rays all leave the scene or reach declared lamps has no unknown part: sd 0)
            SD[s:e_] = sd
            # each ray's share as the estimate counts it (unobserved faces: the stand-in value; lamps: 0), grey
            c = torch.where((st == 3)[..., None], m_known[:, None, :], L * known[..., None])
            if world_t is not None:
                c = c + (st == -1).float()[..., None] * world_t
            cg = c.mean(-1)
            VAR[s:e_] = ((cg[:, 0::2] - cg[:, 1::2]) ** 2).sum(1) / n ** 2 if kk % 2 == 0 else cg.var(1) / n
            fr[s:e_] = torch.stack([(st == -1).float().mean(1), (st == 4).float().mean(1), (st == 1).float().mean(1),
                                    (st == 3).float().mean(1)], 1)
        self.last_sd = SD
        self.last_trans, self.last_clip, self.last_trans_frac = ETR, ECL, FTR
        self.last_var = VAR
        if self.last_trans_parts is not None:
            self.last_trans_parts /= n
        return E, fr

    def _trans_parts(self, ctx, k, n, s, O, D, th, pid, trh, rowh, gl):
        """STEP19 B: for the rays of this chunk that meet a translucent texel, the parts of tau_s (L_behind(ray) - C(h))
        that are not sampled on the lights: the measured radiance behind (the ray continued through the sheet) minus
        the camera average of the measured radiance, the world likewise, and minus the camera average of each light
        (the light along the ray itself comes from the lights' shadow rays through the sheet, _direct_core). Per texel
        and translucent object, summed over its rays (divided by n at the end), into last_trans_parts (k_all, nc,
        8 + nl): [Am(3), Bm(3), Aw, Bw, B_l]; with ctx['collapse'] = (tau (nc,3), x (nl,3), world) directly the
        correction (k_all, 3) into last_trans_corr."""
        idx = trh.nonzero().squeeze(1)
        row = rowh[idx]
        sl = ctx['slot'][row.clamp(min=0)]
        ok = (row >= 0) & (sl >= 0)
        idx, sl = idx[ok], sl[ok]
        if not len(idx):
            return
        Of, Df = O.reshape(-1, 3)[idx], D.reshape(-1, 3)[idx]
        Hp = Of + Df * th.reshape(-1)[idx, None]
        c = self.trans_idx_t[self.obj_t[pid.reshape(-1)[idx]]]
        O2 = Hp + Df * (4 * self.offset_t(Hp))
        U2, Lm2, var2, esc2, known2 = trans4.behind(self, gl, O2, Df)
        Cm = ctx['Cm'][sl]; Cw = ctx['Cw'][sl]; Cl = ctx['C_unit'][sl]
        Lm2 = torch.where(known2[:, None], Lm2, Cm)                 # unknown behind: the cameras' average stands in
        Aw = torch.where(known2, esc2.float(), Cw)
        tex = s + idx // n                                          # texel index of each ray
        if ctx.get('collapse') is not None:
            tau, X, w = ctx['collapse']
            v = Lm2 - Cm + (Aw - Cw)[:, None] * w
            if Cl.shape[1]:
                v = v - Cl @ X
            self.last_trans_corr.index_add_(0, tex, v * tau[c] / n)
        else:
            nc = self.last_trans_parts.shape[1]
            vals = torch.cat([Lm2, Cm, Aw[:, None], Cw[:, None], Cl], 1)
            flat = self.last_trans_parts.view(-1, vals.shape[1])
            flat.index_add_(0, tex * nc + c, vals)

    def set_translucent(self, objects):
        """objects the agent judges translucent (STEP15 section 2: blinds, curtains, lampshades, frosted glass). They stay
        opaque for every ray: the photos of their room side already hold the light that comes through them, so every
        light path is counted once. They are never light evidence. The gather reports how much of each texel's measured
        light comes from them (last_trans), and from clipped texels, which are lower bounds (last_clip)."""
        objects = list(objects or [])
        self.rc_opq = None; self.trans_ctx = None
        if not objects:
            self.translucent_obj_t = None; self.translucent_objects = []; self.trans_idx_t = None
            return
        m = torch.zeros(len(self.names), dtype=torch.bool, device=DEV)
        m[torch.as_tensor([self.names.index(o) for o in objects], device=DEV)] = True
        self.translucent_obj_t = m
        self.translucent_objects = objects
        ti = torch.full((len(self.names),), -1, dtype=torch.int64, device=DEV)      # object -> translucent index
        ti[torch.as_tensor([self.names.index(o) for o in objects], device=DEV)] = torch.arange(len(objects), device=DEV)
        self.trans_idx_t = ti

    def opaque_scene(self):
        """the geometry without the translucent objects (STEP19: shadow rays through a sheet), built on first use"""
        if getattr(self, 'rc_opq', None) is None:
            keep = ~np.isin(self.obj, [self.names.index(o) for o in self.translucent_objects])
            if RAYS_CPU:
                rc = o3d.t.geometry.RaycastingScene()
                rc.add_triangles(o3d.core.Tensor(self.V.astype(np.float32)), o3d.core.Tensor(self.F[keep].astype(np.uint32)))
            else:
                rc = self._gpu_scene(keep)
            self.rc_opq = rc
        return self.rc_opq

    def occluded_opq_t(self, O, D, tfar):
        if RAYS_CPU:
            rays = torch.cat([O, D * tfar[..., None]], -1).reshape(-1, 6).float().cpu().numpy()
            occ = self.opaque_scene().test_occlusions(o3d.core.Tensor(rays), tnear=0.0, tfar=1.0)
            return T(occ.numpy(), torch.bool)
        if O.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=DEV)
        return self._gpu_occluded(self.opaque_scene(), O, D, tfar)

    def gather_t(self, rows, n=64, seed=1, emit_objs=(), chunk_rays=CHUNK_RAYS, world=None):
        """E_meas / pi averaged over each texel's area (GPU tensor (k,3)), plus per texel the fractions of rays that
        escaped, hit declared emitters, hit saturated texels, hit unobserved faces. Random numbers: every texel its
        own stratified directions and points (texel_strat / texel_u01 keyed by its row), the same in every call.
        world: only for last_var (see _gather_core)."""
        rows_t = torch.as_tensor(rows, device=DEV, dtype=torch.int64)
        return self._gather_core(len(rows_t), lambda a, b, uv: self.texel_points_t(rows_t[a:b], uv),
                                 lambda a, b: self.Nt_row[rows_t[a:b]], n, seed, emit_objs, chunk_rays, keys=rows_t,
                                 world=world)

    def gather_pts(self, P, N, n=16, seed=1, emit_objs=(), chunk_rays=CHUNK_RAYS, keys=None):
        """E_meas / pi at points P (k,3) with normals N (k,3) (GPU tensors); keys: what each point's random numbers
        are tied to (e.g. the texel rows the points stand for; default the point index)"""
        return self._gather_core(len(P), lambda a, b, uv: P[a:b, None].expand(b - a, n, 3),
                                 lambda a, b: N[a:b], n, seed, emit_objs, chunk_rays, keys=keys)

    # ------------------------------------------------------------------ explicit lights (unit strength, white)
    def _texel_ball(self, rows_t):
        """a ball around every texel's cell (k,3), (k,): the centre and the largest distance to its corners. Every point
        texel_points_t gives is a convex combination of the corners (a folded cell: of three of them), so inside"""
        uv = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=DEV)
        Q = self.texel_points_t(rows_t, uv)                                  # (k,4,3)
        C = Q.mean(1)
        return C, (Q - C[:, None]).norm(dim=-1).amax(1)

    def _may_reach(self, L, b):
        """(k,) bool, or None (no test for this kind of light): False only where light L sends nothing to any point of
        the receiver's ball (b['C'], b['R']) before visibility, so every sample there contributes 0 (STEP26 notes
        2026-11-20 item A+). Bounds exact for the ball; margin: float32 resolution at the coordinates' size."""
        import lights4
        t = L['type']
        if t not in ('area', 'point', 'spot') or 'C' not in b:
            return None
        C, R, N = b['C'].double(), b['R'].double(), b['N'].double()
        c = torch.as_tensor(L['location'], dtype=torch.float64, device=DEV)
        big = C.abs().amax(1)
        if t == 'area':
            x, y, z = (q_.double() for q_ in lights4.frame(L['direction'], L.get('xaxis')))
            sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
            hx, hy = 0.5 * float(sz[0]), 0.5 * float(sz[1])
            m = CULL_EPS * torch.clamp(torch.clamp(big, min=float(c.abs().max()) + hx + hy), min=1.0)
            front = (C - c) @ z + R + m > 0                                  # some point of the ball on the emitting side
            nx, ny = N @ x, N @ y
            ext = torch.sqrt((hx * nx) ** 2 + (hy * ny) ** 2) if L.get('shape', 'rect') == 'disk' else hx * nx.abs() + hy * ny.abs()
            facing = ((c - C) * N).sum(1) + ext + R + m > 0                  # some point of the light on its side
            return front & facing
        r = float(L.get('radius', 0.0))
        m = CULL_EPS * torch.clamp(torch.clamp(big, min=float(c.abs().max()) + r), min=1.0)
        ok = ((c - C) * N).sum(1) + r + R + m > 0
        if t == 'spot':
            ax = torch.as_tensor(L['direction'], dtype=torch.float64, device=DEV); ax = ax / ax.norm()
            ca = math.cos(float(L.get('spot_size', math.radians(45))) / 2)
            v = C - c; dv = v.norm(dim=1); rho = R + r + m
            ang = torch.acos(((v @ ax) / dv.clamp(min=1e-300)).clamp(-1.0, 1.0))
            beta = torch.asin((rho / dv.clamp(min=1e-300)).clamp(max=1.0))
            # the largest cosine to the axis of a direction from a point of the light to a point of the ball
            ok = ok & ((dv <= rho) | (torch.cos((ang - beta).clamp(min=0)) > ca - CULL_EPS))
        return ok

    def _direct_core(self, light, k_all, pts, nrm, n, seed, chunk_rays=CHUNK_RAYS, occlusion=True, keys=None, through=False,
                     bnd=None):
        """also sets last_var_direct (k_all,): the Monte Carlo variance of each estimate, from adjacent cells of the
        stratified points on the light (as last_var of the gather).
        through (STEP19 B): also last_through (k_all, nc): the same light reaching the point through exactly one
        translucent object c (its shadow ray meets only that sheet), unit strength, before the sheet's tau_s. A shadow
        ray through two sheets is left out (tau_s squared; rare)."""
        keys = torch.arange(k_all, device=DEV) if keys is None else torch.as_tensor(keys, device=DEV)
        kk = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
        E = torch.zeros(k_all, device=DEV); VAR = torch.zeros(k_all, device=DEV)
        through = through and getattr(self, 'translucent_obj_t', None) is not None and occlusion
        nc = len(self.translucent_objects) if through else 0
        ET = torch.zeros((k_all, nc), device=DEV) if through else None
        step = max(1, chunk_rays // n)
        for s in range(0, k_all, step):
            e_ = min(k_all, s + step)
            b = self._direct_block(s, e_, pts, nrm, n, seed, keys, occlusion, bnd=bnd)
            E[s:e_], VAR[s:e_] = self._direct_light(light, b, n, kk, occlusion, ET, s)
        self.last_var_direct = VAR
        self.last_through = ET
        return E

    def _direct_block(self, s, e_, pts, nrm, n, seed, keys, occlusion, uv=True, bnd=None):
        """what the samples of every light share on the receivers s .. e_: the normals, the stratified numbers for the
        points on the light, the points inside the texels and (occlusion) the shadow rays' offset start. They depend on
        the receiver's key and the seed only, so every light called with the same seed has the same ones (STEP26 notes,
        2026-11-20 item A: made once per block for all lights, direct_lights). uv False: the receivers are fixed points
        (direct_pts), the numbers for points inside a texel are not needed"""
        N = nrm(s, e_)
        ul = texel_strat(keys[s:e_], n, 3, seed)                           # (k,n,3): every point its own light points
        P = pts(s, e_, texel_u01(keys[s:e_], n, 2, seed + POS_SEED) if uv else None)     # (k,n,3) and its own points in the texel
        b = {'N': N, 'ul': ul, 'P': P}
        if occlusion:
            off = N[:, None] * self.offset_t(P)
            b['O'] = P + off; b['off'] = off
        if bnd is not None and DIRECT_CULL:
            b['C'], b['R'] = bnd(s, e_)                                      # the receivers' balls (item A+)
        return b

    def _direct_light(self, light, b, n, kk, occlusion, ET=None, s=0):
        """one light at unit strength on one block of receivers (_direct_block): E / pi (k,) and its Monte Carlo
        variance (k,), from adjacent cells of the stratified points on the light. ET given: the light through exactly
        one translucent sheet into ET's rows s .. (_through). The receivers the light cannot reach (_may_reach) are
        not sampled: their samples were all 0."""
        k = b['P'].shape[0]
        may = self._may_reach(light, b)
        if may is not None:
            sub = may.nonzero().squeeze(1)
            if len(sub) == 0:
                return torch.zeros(k, device=DEV), torch.zeros(k, device=DEV)
            if len(sub) < k:
                bs = {q_: b[q_][sub] for q_ in ('N', 'ul', 'P', 'O', 'off') if q_ in b}
                E = torch.zeros(k, device=DEV); VAR = torch.zeros(k, device=DEV)
                E[sub], VAR[sub] = self._direct_light_on(light, bs, n, kk, occlusion, ET, s, rows=sub)
                return E, VAR
        return self._direct_light_on(light, b, n, kk, occlusion, ET, s)

    def _direct_light_on(self, light, b, n, kk, occlusion, ET=None, s=0, rows=None):
        """_direct_light on all receivers of b; rows: their rows in ET (default 0 .. k-1)"""
        import lights4
        P, N = b['P'], b['N']
        k = P.shape[0]
        E = torch.zeros(k, device=DEV); VAR = torch.zeros(k, device=DEV)
        w, dist, contrib = lights4.sample(self, light, P, N, b['ul'])     # (k,n,3), (k,n), (k,n)
        live = contrib > 0
        if live.any():
            occ = torch.zeros_like(live)
            if occlusion:
                O = b['O']
                dd = dist - (w * b['off']).sum(-1)
                occ[live] = self.occluded_t(O[live], w[live], (dd[live] * (1 - 1e-4)).clamp(min=0))
                if ET is not None:
                    self._through(ET, s, n, O, w, dd, contrib, live & occ, rows=rows)
            v = contrib * (~occ)
            E = v.mean(1)
            VAR = ((v[:, 0::2] - v[:, 1::2]) ** 2).sum(1) / n ** 2 if kk % 2 == 0 else v.var(1) / n
        return E, VAR

    def _direct_lights(self, lights, k_all, pts, nrm, n, seed, take, chunk_rays=CHUNK_RAYS, occlusion=True, keys=None,
                       through=None, uv=True, bnd=None):
        """several lights with the same seed (item A): per block of receivers the shared numbers once, then every light
        on it, in the order given. take(l, s, e_, E, VAR, ET) gets light l's E / pi (e_-s,) and its Monte Carlo variance
        on the receivers s .. e_, and (through[l]) its light through one translucent sheet (e_-s, nc), else None. The
        same numbers and operations as _direct_core light by light (the same blocks), so the same results."""
        keys = torch.arange(k_all, device=DEV) if keys is None else torch.as_tensor(keys, device=DEV)
        kk = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
        has_tr = getattr(self, 'translucent_obj_t', None) is not None and occlusion
        thr = [bool(t) and has_tr for t in (through if through is not None else [False] * len(lights))]
        nc = len(self.translucent_objects) if any(thr) else 0
        step = max(1, chunk_rays // n)
        for s in range(0, k_all, step):
            e_ = min(k_all, s + step)
            b = self._direct_block(s, e_, pts, nrm, n, seed, keys, occlusion, uv=uv, bnd=bnd)
            for l, L in enumerate(lights):
                ET = torch.zeros((e_ - s, nc), device=DEV) if thr[l] else None
                E, VAR = self._direct_light(L, b, n, kk, occlusion, ET, 0)
                take(l, s, e_, E, VAR, ET)
            del b
        self.last_var_direct = None; self.last_through = None       # per light only through take

    def direct_lights_t(self, lights, rows, take, n=32, seed=2, chunk_rays=CHUNK_RAYS, occlusion=True, through=None):
        """direct_t of several lights on the same texel rows and seed, through take (see _direct_lights)"""
        rows_t = torch.as_tensor(rows, device=DEV, dtype=torch.int64)
        return self._direct_lights(lights, len(rows_t), lambda a, b, uv: self.texel_points_t(rows_t[a:b], uv),
                                   lambda a, b: self.Nt_row[rows_t[a:b]], n, seed, take, chunk_rays, occlusion, keys=rows_t,
                                   through=through, bnd=lambda a, b: self._texel_ball(rows_t[a:b]))

    def direct_lights_pts(self, lights, P, N, take, n=8, seed=2, chunk_rays=CHUNK_RAYS, keys=None):
        """direct_pts of several lights at the same points and seed, through take (see _direct_lights)"""
        return self._direct_lights(lights, len(P), lambda a, b, uv: P[a:b, None].expand(b - a, n, 3),
                                   lambda a, b: N[a:b], n, seed, take, chunk_rays, keys=keys, uv=False,
                                   bnd=lambda a, b: (P[a:b], torch.zeros(b - a, device=DEV)))

    def _through(self, ET, s, n, O, w, dd, contrib, cand, rows=None):
        """shadow rays blocked in the full scene: those that only translucent geometry blocks, through exactly one
        sheet, add their contribution to ET (texel, sheet)"""
        if not cand.any():
            return
        ij = cand.nonzero()
        Oc, wc = O[cand], w[cand]
        dc = (dd[cand] * (1 - 1e-4)).clamp(min=0)
        free = ~self.occluded_opq_t(Oc, wc, dc)                  # nothing opaque in the way
        if not free.any():
            return
        Oc, wc, dc, ij, cv = Oc[free], wc[free], dc[free], ij[free], contrib[cand][free]
        t1, p1 = self.cast_t(Oc, wc)
        fin = torch.isfinite(t1) & (t1 < dc)
        c1 = torch.where(fin, self.trans_idx_t[self.obj_t[p1.clamp(min=0)]], torch.full_like(p1, -1))
        H1 = Oc + wc * torch.where(fin, t1, torch.zeros_like(t1))[:, None]
        off = 4 * self.offset_t(H1)[:, 0]
        rem = (dc - t1 - off).clamp(min=0)
        second = self.occluded_t(H1 + wc * off[:, None], wc, rem)
        one = fin & (c1 >= 0) & ~second
        if one.any():
            nc = ET.shape[1]
            r_ = ij[one, 0] if rows is None else rows[ij[one, 0]]
            ET.view(-1).index_add_(0, (s + r_) * nc + c1[one], cv[one] / n)

    def direct_t(self, light, rows, n=32, seed=2, chunk_rays=CHUNK_RAYS, occlusion=True, through=False):
        """E / pi from one light at unit strength, averaged over each texel's area (GPU tensor (k,)). Random numbers:
        every texel its own stratified points on the light and in the cell, the same in every call. occlusion=False:
        as if nothing were in the way (for shadow outlines: visible share = with / without). through: also
        last_through (k, nc), the light through one translucent sheet (STEP19)."""
        rows_t = torch.as_tensor(rows, device=DEV, dtype=torch.int64)
        return self._direct_core(light, len(rows_t), lambda a, b, uv: self.texel_points_t(rows_t[a:b], uv),
                                 lambda a, b: self.Nt_row[rows_t[a:b]], n, seed, chunk_rays, occlusion, keys=rows_t,
                                 through=through, bnd=lambda a, b: self._texel_ball(rows_t[a:b]))

    def direct_pts(self, light, P, N, n=8, seed=2, chunk_rays=CHUNK_RAYS, keys=None):
        """E / pi from one light at unit strength at points P (k,3) with normals N (k,3); keys as in gather_pts"""
        return self._direct_core(light, len(P), lambda a, b, uv: P[a:b, None].expand(b - a, n, 3),
                                 lambda a, b: N[a:b], n, seed, chunk_rays, keys=keys,
                                 bnd=lambda a, b: (P[a:b], torch.zeros(b - a, device=DEV)))
