"""lptk4: light through the surfaces the agent marked translucent (STEP19 sections 二 B and C).

A translucent texel is a thin sheet. What it sends along a ray (its photo is the cameras' version of this):

    L = a E_front / pi  +  tau_d E_back / pi  +  tau_s L_behind(the ray continued through the sheet)

The photo of texel h is a camera average: P(h) = a E_front / pi + tau_d E_back / pi + tau_s C(h), with C(h) the
radiance behind seen along the cameras' view rays continued past h (averaged with the fusion's weights). So for any
ray that meets h:

    L = P(h) - tau_s C(h) + tau_s L_behind(ray)

The first two terms do not depend on the direction. L_behind and C are read by one function (behind()):
  - the first explicit light met before the geometry (area lights from their emitting side; the sun inside its disc
    on rays that leave the scene): that light's radiance;
  - else the surface met (read_hits: measured; a borrowed value with the uncertainty of its distance; texels that
    show a lamp itself and values borrowed from them: 0, the explicit light carries them; faces no photo saw: the
    face fill, an albedo borrowed from the same part times the irradiance there, with its uncertainty);
  - else the world.
In the room's irradiance the explicit lights' part of tau_s L_behind is sampled on the lights (shadow rays through
the sheet, core4 _direct_core through=...), so point and spot lights behind a shade count too; the measured part and
the world come from the rays continued through the sheet (core4 _gather_core with the context of this module).

Used in three places with the same code: the light fit's evidence T (fitlights4), the room's irradiance (core4 /
adjust4 / irr4), the bake's estimate of (a, tau_s, tau_d) (fit_sheet).
"""
import math, time, os
import numpy as np
import torch

DEV = 'cuda'
# STEP26 section 33: a texel behind a sheet is photographed directly only through a gap of the sheet. Where its pixels
# touch sheet pixels in every such photo, part of each pixel is the sheet over it (darker): its reading is too dark, and
# the straight transmission measured against it too high (bedroom curtain: slope 0.544 on those readings, 0.41-0.45
# on the others, GT 0.469; they were half of the measuring views). Such a reading is not a measurement.
CLEAN_BEHIND = os.environ.get('TRANS4_CLEAN', '1') != '0'


def clean_rows(S):
    """(nobs,) bool on the GPU: the texel is shown, in at least one photo, by a pixel none of whose 8 neighbours shows a
    translucent texel. Cached on S for the translucent regions' present texels (about 10 s for 132 views)."""
    tm = getattr(S, 'translucent_obj_t', None)
    if tm is None:
        return torch.ones(S.nobs, dtype=torch.bool, device=DEV)
    ix = tm[S.reg_row_t].nonzero().squeeze(1)
    key = (int(len(ix)), int((ix % 1000003).sum()))
    c = getattr(S, '_clean_rows', None)
    if c is not None and c[0] == key:
        return c[1]
    import viewmap
    from scipy import ndimage as ndi
    tr = tm.cpu().numpy()[np.asarray(S.reg_row)]                  # per texel: in a translucent region
    out = np.zeros(S.nobs, bool)
    st3 = np.ones((3, 3), bool)
    for k in range(len(S.vnames)):
        rm = np.asarray(viewmap.rows_of_view(S, k)); ok = rm >= 0
        cur = ok & tr[np.maximum(rm, 0)]
        sel = ok & ~ndi.binary_dilation(cur, structure=st3) if cur.any() else ok
        out[rm[sel]] = True
    res = torch.as_tensor(out, device=DEV)
    S._clean_rows = (key, res)
    return res


def unit_radiance(L):
    """radiance of a light seen along a ray at unit strength (grey), for lights with a flat surface; None otherwise"""
    if L['type'] == 'area':
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        A = float(sz[0]) * float(sz[1]) * (math.pi / 4 if L.get('shape', 'rect') == 'disk' else 1.0)
        return 1.0 / (math.pi * max(A, 1e-12))
    return None


def lights_in_front(lights, O, D, tgeo, escaped=None):
    """per ray (O + t D, D unit): the unit radiance (grey) of every light met before the geometry at tgeo (inf: none),
    (m, nl); only the first light met counts. Area lights from their emitting side; the sun inside its disc on rays
    that leave the scene (escaped). Also returns covered (m,): a light is met first, so the surface behind and the world
    do not count. (The table from lights_first: one write per ray met, the same values.)"""
    first, suns, covered = lights_first(lights, O, D, tgeo, escaped)
    m = len(O); nl = len(lights)
    U = torch.zeros((m, nl), device=DEV)
    for i, v in suns:
        U[:, i] = v
    hit = (first >= 0).nonzero().squeeze(1)
    if len(hit):
        ur = torch.tensor([unit_radiance(L) if L['type'] == 'area' else 0.0 for L in lights], dtype=torch.float32, device=DEV)
        U[hit, first[hit]] = ur[first[hit]]
    return U, covered


def group_by(keys, nk):
    """per value 0 .. nk-1 of keys (m,) int64 (values -1 .. nk-1): the indices where keys has it, ascending, from one
    stable sort (instead of one pass over all m per value)"""
    if not len(keys):
        e = torch.zeros(0, dtype=torch.int64, device=keys.device)
        return [e] * nk
    order = torch.argsort(keys, stable=True)
    cnt = torch.bincount(keys + 1, minlength=nk + 1).tolist()
    out, a = [], cnt[0]
    for v in range(nk):
        out.append(order[a:a + cnt[v + 1]]); a += cnt[v + 1]
    return out


def lights_first(lights, O, D, tgeo, escaped=None):
    """lights_in_front without its (rays x lights) table (STEP26 notes 2026-11-20 item B): first (m,) the index of
    the area light each ray meets first before tgeo (-1: none), suns [(light index, (m,) its unit radiance on the
    escaped rays inside its disc)], covered (m,). The same tests in the same order as before."""
    import lights4
    m = len(O)
    tb = tgeo.clone()
    first = torch.full((m,), -1, dtype=torch.int64, device=DEV)
    suns = []
    for i, L in enumerate(lights):
        if L['type'] == 'area':
            x, y, z = lights4.frame(L['direction'], L.get('xaxis'))
            c = torch.as_tensor(L['location'], dtype=torch.float32, device=DEV)
            sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
            dz = D @ z
            t = ((c - O) @ z) / torch.where(dz.abs() > 1e-9, dz, torch.full_like(dz, -1e-9))
            p = O + t[:, None] * D - c
            if L.get('shape', 'rect') == 'disk':
                inside = ((p @ x) / (0.5 * float(sz[0]))) ** 2 + ((p @ y) / (0.5 * float(sz[1]))) ** 2 <= 1
            else:
                inside = ((p @ x).abs() <= 0.5 * float(sz[0])) & ((p @ y).abs() <= 0.5 * float(sz[1]))
            ok = (dz < 0) & (t > 0) & (t < tb) & inside
            first = torch.where(ok, torch.full_like(first, i), first)
            tb = torch.where(ok, t, tb)
        elif L['type'] == 'sun' and escaped is not None:
            dl = -torch.as_tensor(L['direction'], dtype=torch.float32, device=DEV); dl = dl / dl.norm()
            half = 0.5 * float(L.get('angle', 0.00918))
            om = 2 * math.pi * (1 - math.cos(half))
            ok = escaped & ((D @ dl) >= math.cos(half)) & torch.isinf(tb)
            suns.append((i, ok.float() / om))            # the sun is behind everything: it never hides an area light
    covered = first >= 0
    for _, v in suns:
        covered = covered | (v > 0)
    return first, suns, covered


def read_hits(S, pid, Hp, D, with_row=False):
    """what rays read where they meet the geometry: radiance (m,3), its variance (m,3), known (m,). Measured texels;
    borrowed values with the uncertainty of the distance they were borrowed over (the measured variogram); texels that
    show a lamp itself and values borrowed from them: 0 (the explicit light carries them); sides no photo saw: the face
    fill with its uncertainty when there is one, else unknown. (lptk6 tried the fill as unknown here, to keep the fill
    out of the sheet fits: stable, but a curtain's reflectance came out 0.35 for GT 0.53; with the fill one level and
    sheets absorbing nothing the fit is stable from any start and gives 0.53, STEP25.)"""
    L, st, dist, row, fid = S.lookup_t(pid, Hp, with_dist=True, with_row=True, with_fid=True, D=D)
    sd = S.reading_sd(st, L, dist, fid)
    known = st != 3
    # STEP26: another translucent texel met behind the sheet (a second fold of a curtain): its photo holds the light
    # that came straight through it toward the cameras, not toward this ray, so it is not a reading of what this ray
    # sees. Unknown (the callers leave such views out, or take the cameras' average behind instead)
    tm = getattr(S, 'translucent_obj_t', None)
    if tm is not None:
        known = known & ~(tm[S.obj_t[fid]] & ((st == 0) | (st == 2)))
    if with_row:                # also the texel whose value was read (-1: none) and the face it was read on
        return L, sd ** 2, known, st, row, fid
    return L, sd ** 2, known, st


def behind(S, lights, O, D, world=None):
    """L_behind along rays O + t D: (U (m, nl) unit radiance of the lights met first, Lm (m,3) measured radiance where
    no light is met first, var (m,3), esc (m,) the ray leaves the scene with no light met, known (m,))."""
    th, pid = S.cast_t(O, D)
    hit = torch.isfinite(th)
    m = len(O)
    Lm = torch.zeros((m, 3), device=DEV); var = torch.zeros((m, 3), device=DEV)
    known = torch.ones(m, dtype=torch.bool, device=DEV)
    if hit.any():
        L_, v_, k_, _ = read_hits(S, pid[hit], O[hit] + D[hit] * th[hit, None], D[hit])
        Lm[hit] = L_; var[hit] = v_; known[hit] = k_
    tgeo = torch.where(hit, th, torch.full_like(th, float('inf')))
    U, covered = lights_in_front(lights, O, D, tgeo, escaped=~hit)
    Lm = torch.where(covered[:, None], torch.zeros_like(Lm), Lm)
    var = torch.where(covered[:, None], torch.zeros_like(var), var)
    esc = (~hit) & ~covered
    known = known | covered
    return U, Lm, var, esc, known


class SheetObs:
    """the camera observations of translucent texel rows and the view rays continued past them (light-independent
    parts cached; the lights' parts recomputed for any light geometry). owner: per row, the index of its sheet (when
    the rows of several sheets are held together).

    What a view ray meets behind the sheet, for the sheet fits (solve_sheets):
      - an explicit light first (front): that light's radiance;
      - meas: a texel some camera saw directly (lookup state 0): its photo, a measurement;
      - cand: nothing the photos measured: a side no photo saw (3, 5), a texel of a seen face that no camera saw
        (2: lookup_t borrows the nearest seen texel of the face for the room's light, but the part of a wall behind a
        curtain is not lit like the part beside it), a texel saturated in every view (1), a texel the agent marked as
        a lamp (4). Its radiance is an unknown, eliminated in the sheet fits; below it is bounded by 0, a saturated
        texel by the bound its photos give (lo). The radiance of a white surface there under the model's light
        (upper) is for the report only: how much of the sheet's light is more than anything behind it that does not
        shine could send. (STEP26 section 20: that bound inside the fit, and special readings of the marked lamp
        patches, made the views of a light set its outline; a view of a light measures its radiance only.)
      - another layer of a sheet (a second fold): left out (its photo holds its own straight light toward the
        cameras, not toward this ray)."""

    def __init__(self, S, rows, max_texels=None, seed=0, owner=None):
        import gloss4
        self.S = S
        G = gloss4.GroupObs(S, rows, max_texels, seed=seed)
        self.G = G
        self.rows = G.rows
        self.rows_t = torch.as_tensor(G.rows, device=DEV)
        self.t = G.t_t
        self.Y = G.I_t; self.sat = G.sat_t
        # the fusion's weight of each view: the share of the pixel's area that belongs to the texel
        a, b = S.row_ptr[G.rows], S.row_ptr[G.rows + 1]
        cnt = b - a
        idx = np.repeat(a, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        keep = (S.obs_n[idx] > 0) | S.obs_sat[idx]
        idx = idx[keep]
        wf = np.minimum(1.0, S.cell_area[S.obs_row[idx]] / np.maximum(S.obs_fp[idx], 1e-9) ** 2)
        self.wf = torch.as_tensor(wf, dtype=torch.float32, device=DEV)
        self.D = -G.o                                            # the view ray, going on past the texel
        Pt = G.P[G.t_t]
        self.O = Pt + self.D * (4 * S.offset_t(Pt))
        th, pid = S.cast_t(self.O, self.D)
        self.hit = torch.isfinite(th)
        self.tgeo = torch.where(self.hit, th, torch.full_like(th, float('inf')))
        m = len(self.D)
        self.Lm = torch.zeros((m, 3), device=DEV); self.var = torch.zeros((m, 3), device=DEV)
        self.known = torch.ones(m, dtype=torch.bool, device=DEV)
        self.pid = torch.where(self.hit, pid, torch.full_like(pid, -1))      # the face each continued ray meets
        self.st = torch.full((m,), -1, dtype=torch.int64, device=DEV)        # its reading's state (core4.lookup_t)
        row_b = torch.full((m,), -1, dtype=torch.int64, device=DEV)          # the texel whose value was read
        fid_b = self.pid.clone()                                             # the face it was read on (after mirrors)
        if self.hit.any():
            h = self.hit
            L_, v_, k_, st_, r_, f_ = read_hits(S, pid[h], self.O[h] + self.D[h] * th[h, None], self.D[h], with_row=True)
            self.Lm[h] = L_; self.var[h] = v_; self.known[h] = k_; self.st[h] = st_; row_b[h] = r_; fid_b[h] = f_
        self.nt = G.nt
        st = self.st
        self.meas = self.hit & (st == 0) & self.known
        self.cand = self.hit & ((st == 1) | ((st == 2) & self.known) | (st == 3) | (st == 4) | (st == 5))
        if CLEAN_BEHIND:
            # a reading whose pixels always touch the sheet is not a measurement: an unmeasured patch (unknown, >= 0)
            mixed = self.meas & ~clean_rows(S)[row_b.clamp(min=0)]
            self.meas = self.meas & ~mixed
            self.cand = self.cand | mixed
            self.mixed = mixed
        # bounds of an unmeasured patch's radiance. Below: 0; a texel saturated in every view: the bound its photos
        # give. Above (upper): the radiance of a white surface at the point the ray meets, for the sides that only
        # reflect (not another sheet layer, which also lets light through; not read through a mirror)
        self.lo = torch.where((st == 1)[:, None], self.Lm, torch.zeros_like(self.Lm))
        bounded = self.cand & ((st == 2) | (st == 3) | (st == 5)) & (fid_b == self.pid)
        tm = getattr(S, 'translucent_obj_t', None)
        if tm is not None:
            bounded = bounded & ~tm[S.obj_t[self.pid.clamp(min=0)]]
        self.ub_i = bounded.nonzero().squeeze(1)
        Hp = self.O[self.ub_i] + self.D[self.ub_i] * th[self.ub_i, None]
        Nf = S.Nft[self.pid[self.ub_i]]
        sg = (self.D[self.ub_i] * Nf).sum(-1, keepdim=True)
        self.ub_N = torch.where(sg > 0, -Nf, Nf)                 # the side the view ray meets
        self.ub_P = Hp + self.ub_N * S.offset_t(Hp)
        self._bp = None; self._bd = {}
        # the patches: the face met, in cells of the size of the sheet texels; the radiance of each is one unknown
        # shared by the rays that meet it, eliminated exactly inside its bounds (solve_sheets)
        self.grp = torch.full((m,), -1, dtype=torch.int64, device=DEV); self.ngrp = 0
        if self.cand.any():
            c = self.cand
            cs = float(np.median(S.cell[G.rows]))
            Hc = self.O[c] + self.D[c] * th[c, None]
            own = torch.as_tensor(np.zeros(len(G.rows), np.int64) if owner is None else np.asarray(owner, np.int64), device=DEV)[self.t[c]]
            key = torch.cat([own[:, None], pid[c][:, None], torch.floor(Hc / cs).to(torch.int64)], 1)
            _, inv = torch.unique(key, dim=0, return_inverse=True)
            self.grp[c] = inv; self.ngrp = int(inv.max()) + 1

    def front(self, lights, key=None):
        """(U (m, nl) the unit radiance of the light each view ray meets first, covered (m,)). It depends on the
        lights' geometry only (not their strengths): kept for the last geometry asked (adjust4.lkey of every light; key:
        that tuple when the caller has it)"""
        import adjust4
        if key is None:
            key = tuple(adjust4.lkey(L) for L in lights)
        c = getattr(self, '_front', None)
        if c is None or c[0] != key:
            c = (key, lights_in_front(lights, self.O, self.D, self.tgeo, escaped=~self.hit))
            self._front = c
        return c[1]

    def behind(self, lights):
        """(U (m, nl), Lm (m,3), var (m,3), esc (m,), known (m,)) for these lights (the readings as the room's light
        takes them: borrowed values and the face fill count as known)"""
        U, covered = self.front(lights)
        Lm = torch.where(covered[:, None], torch.zeros_like(self.Lm), self.Lm)
        var = torch.where(covered[:, None], torch.zeros_like(self.var), self.var)
        esc = (~self.hit) & ~covered
        return U, Lm, var, esc, self.known | covered

    def evidence(self, lights, world, bounds=False, key=None):
        """for the sheet fits: Lb (m,3) the radiance behind where it is known (a light, a measured texel, the world; 0
        elsewhere), known (m,), hid (m,) an unmeasured patch behind, meas (m,) a measured texel behind, lo (m,3) the
        lower bound of the patch's radiance, and with bounds=True (reports) the white-surface bound (upper), else
        None"""
        U, covered = self.front(lights, key=key)
        X_ = torch.as_tensor(np.array([L['x'] for L in lights], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
        w_ = torch.as_tensor(world, dtype=torch.float32, device=DEV)
        esc = (~self.hit) & ~covered
        meas = self.meas & ~covered
        hid = self.cand & ~covered
        left = self.hit & (self.st == -1) & ~covered             # reflected out of the scene by a mirror: the world
        Lb = (U @ X_ if len(lights) else torch.zeros_like(self.Lm)) + torch.where(meas[:, None], self.Lm, torch.zeros_like(self.Lm)) \
            + (esc | left).float()[:, None] * w_
        return Lb, covered | meas | esc | left, hid, meas, self.lo, (self.upper(lights, world) if bounds else None)

    def hidden(self, lights):
        """the observations whose continued view ray meets a patch the photos did not measure, before any explicit light"""
        return self.cand & ~self.front(lights)[1]

    def bound_parts(self, lights, n=16, n_direct=8, seed=41):
        """for the patches with an upper bound (ub_i): the radiance of a white surface at the point the view ray meets,
        on the side it meets, in parts: M (k,3) the light gathered there that has a value (photos, borrowed values, the
        face fill), q (k,) the share of the gather's rays that meet something with no value (a side with no fill, a
        texel saturated in every view, a translucent sheet: it also passes on light from its other side), e (k,) the
        share that leaves the scene, Dl (k, nl) the direct light of every explicit light at unit strength.
        The gather does not depend on the lights and is made once (a ray that crosses a light's surface reads what is
        behind it: a little more than the truth, which a bound may be); the direct parts are kept per light geometry."""
        import adjust4, core4
        S = self.S; k = len(self.ub_i); nl = len(lights)
        if self._bp is None:
            M = torch.zeros((k, 3), device=DEV); q = torch.zeros(k, device=DEV); e = torch.zeros(k, device=DEV)
            tmo = getattr(S, 'translucent_obj_t', None)
            step = max(1, 4_000_000 // n)
            for s in range(0, k, step):
                P, N = self.ub_P[s:s + step], self.ub_N[s:s + step]; kk = len(P)
                u = core4.texel_strat(self.ub_i[s:s + step], n, 2, seed)
                tt, bb = core4.frame_t(N)
                r, ph = u[..., 0].sqrt(), 2 * math.pi * u[..., 1]
                D = ((r * ph.cos())[..., None] * tt[:, None] + (r * ph.sin())[..., None] * bb[:, None]
                     + (1 - u[..., 0]).clamp(min=0).sqrt()[..., None] * N[:, None]).reshape(-1, 3)
                O = P[:, None].expand(kk, n, 3).reshape(-1, 3)
                th, pid = S.cast_t(O, D)
                hit = torch.isfinite(th)
                L = torch.zeros((kk * n, 3), device=DEV); st = torch.full((kk * n,), -1, dtype=torch.int64, device=DEV)
                if hit.any():
                    Lh, sh = S.lookup_t(pid[hit], O[hit] + D[hit] * th[hit, None], D=D[hit])
                    # a sheet seen from the patch also lets light through from its other side (the wall behind a
                    # curtain is lit by the room through it): what it sends this way has no value here
                    if tmo is not None:
                        sh = torch.where(tmo[S.obj_t[pid[hit]]], torch.full_like(sh, 3), sh)
                    L[hit] = Lh; st[hit] = sh
                val = ((st == 0) | (st == 2) | (st == 5)).float()
                M[s:s + step] = (L * val[:, None]).reshape(kk, n, 3).sum(1) / n
                q[s:s + step] = ((st == 1) | (st == 3)).float().reshape(kk, n).mean(1)
                e[s:s + step] = (st == -1).float().reshape(kk, n).mean(1)
            self._bp = (M, q, e)
            self._bd = {}
        M, q, e = self._bp
        Dl = torch.zeros((k, nl), device=DEV)
        if k:
            now_ = {adjust4.lkey(L_) for L_ in lights}
            for i, L_ in enumerate(lights):
                if L_['type'] == 'emitter':
                    continue
                lk = adjust4.lkey(L_)
                if lk not in self._bd:
                    if len(self._bd) > 24:
                        adjust4.make_room(self._bd, 24, now_)
                    self._bd[lk] = S.direct_pts(L_, self.ub_P, self.ub_N, n=n_direct, seed=seed + 2, keys=self.ub_i)
                Dl[:, i] = self._bd[lk]
        return M, q, e, Dl

    def upper(self, lights, world):
        """(m,3) the most the patch behind each view can send: a white surface under the model's light there (the
        gathered light + every light's direct light + the world). Rays of that gather that meet something with no value
        count the radiance of the brightest light with a surface (a surface that reflects is never brighter than the
        brightest thing it sees); with no such light they leave the patch without a bound. inf: no bound (saturated
        texels, lamp patches of lights with no surface, other sheet layers)."""
        import fitlights4
        ub = torch.full((len(self.D), 3), float('inf'), device=DEV)
        if not len(self.ub_i):
            return ub
        M, q, e, Dl = self.bound_parts(lights)
        X_ = torch.as_tensor(np.array([L['x'] for L in lights], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
        v = M + e[:, None] * torch.as_tensor(world, dtype=torch.float32, device=DEV)
        if len(lights):
            v = v + Dl @ X_
        rad = [fitlights4.lamp_radiance(L) for L in lights]
        rad = [np.asarray(r_, float) for r_ in rad if r_ is not None]
        if rad:
            v = v + q[:, None] * torch.as_tensor(np.max(np.stack(rad), 0), dtype=torch.float32, device=DEV)
        else:
            v = torch.where((q > 0)[:, None], torch.full_like(v, float('inf')), v)
        ub[self.ub_i] = v
        return ub

    def camera_average(self, lights):
        """per texel the camera-averaged radiance behind, split as C_unit (nt, nl) per unit light strength, Cm (nt,3)
        measured, Cw (nt,) share leaving the scene (times the world); the unsaturated views with the fusion's weights,
        like the fused photo; views whose ray behind is unknown are left out (the average of the known ones)"""
        U, Lm, var, esc, known = self.behind(lights)
        w = self.wf * ((~self.sat) & known).float()
        sw = torch.zeros(self.nt, device=DEV).index_add_(0, self.t, w).clamp(min=1e-12)
        C_unit = torch.zeros((self.nt, U.shape[1]), device=DEV).index_add_(0, self.t, w[:, None] * U) / sw[:, None]
        Cm = torch.zeros((self.nt, 3), device=DEV).index_add_(0, self.t, w[:, None] * Lm) / sw[:, None]
        Cw = torch.zeros(self.nt, device=DEV).index_add_(0, self.t, w * esc.float()) / sw
        return C_unit, Cm, Cw


def beyond_bound(X, Y, w, key, nkey, hid, grp, ngrp, lo, ub, beta, force_zero=None):
    """for the report: per view (m,) the light of the photo that is more than what is behind the sheet could send if it
    does not shine: the sheets' values held (beta), every unmeasured patch inside [lo, the white-surface bound ub];
    the views of the patches that end at their upper bound keep what is left of their photo (its positive part,
    mean over the channels), where the sheet lets light straight through"""
    _, Xe, Ye, state = solve_sheets(X, Y, w, key, nkey, hid, grp, ngrp, lo=lo, ub=ub, fixed=beta, force_zero=force_zero)
    r = Ye - (Xe * beta[key]).sum(-1)
    up = ((state[grp.clamp(min=0)] == 2) & (beta[key][..., 1] > 0)).any(-1) & hid
    return r.clamp(min=0).mean(1) * up.float()


def zero_terms(model, names):
    """(len(names), 3) bool, or None: which of (a, tau_s, tau_d) each sheet does not have, from the agent's statement
    of what it sees (Model.sheet_mode: 'sheer' = shapes show through, no diffuse transmission; 'diffusing' = it glows
    and shows no shapes, no straight transmission)"""
    md = getattr(model, 'sheet_mode', None) or {}
    fz = np.zeros((len(names), 3), bool)
    for i, nm in enumerate(names):
        if md.get(nm) == 'sheer':
            fz[i, 2] = True
        elif md.get(nm) == 'diffusing':
            fz[i, 1] = True
    return fz if fz.any() else None


def measured_tau(Y, P, use, key, nkey, cl, ncl, rounds=5):
    """the straight transmission of every sheet and channel from the views whose ray behind meets a texel that a photo
    measured (use). There photo = (what the sheet itself sends, the same in every direction) + tau_s x (the photo of
    what is behind), so the slope of the photo against the reading behind is tau_s: photos on both sides, no irradiance
    of the model (the reflectance from the photos needs the model's irradiance on the folds, which itself depends on
    the sheet's values). A robust line y = c + s x per sheet and channel (Huber weights at the residuals' scale).
    The slope's error: the larger of the sandwich over the clusters cl (ncl) and over single views.
    Returns s (nkey,3), se (nkey,3) (inf: no such views, or all with one reading), n (nkey,) views."""
    s = torch.zeros((nkey, 3), device=DEV); se = torch.full((nkey, 3), float('inf'), device=DEV)
    cnt = torch.zeros(nkey, device=DEV).index_add_(0, key, use.float())
    for j in range(nkey):
        sel = use & (key == j)
        if int(sel.sum()) < 3:
            continue
        y, x, c_ = Y[sel].double(), P[sel].double(), cl[sel]
        for ch in range(3):
            yy, xx = y[:, ch], x[:, ch]
            w = torch.ones_like(yy)
            sl = ic = None
            for _ in range(rounds):
                sw = w.sum(); mx = (w * xx).sum() / sw; my = (w * yy).sum() / sw
                vx = (w * (xx - mx) ** 2).sum()
                if float(vx) <= 0:
                    sl = None
                    break
                sl = (w * (xx - mx) * (yy - my)).sum() / vx; ic = my - sl * mx
                r = yy - ic - sl * xx
                sc = 1.4826 * (r - r.median()).abs().median() + 1e-12
                u = (r / sc).abs()
                w = torch.where(u <= 1.345, torch.ones_like(u), 1.345 / u)
            if sl is None:
                continue
            r = yy - ic - sl * xx
            J = torch.stack([torch.ones_like(xx), xx], 1)
            Ai = torch.linalg.pinv((J * w[:, None]).T @ J)
            gi = J * (w * r)[:, None]
            G = torch.zeros((ncl, 2), dtype=torch.float64, device=DEV).index_add_(0, c_, gi)
            v_cl = (Ai @ (G.T @ G) @ Ai)[1, 1]
            v_1 = (Ai @ (gi.T @ gi) @ Ai)[1, 1]
            s[j, ch] = float(sl); se[j, ch] = float(torch.maximum(v_cl, v_1).clamp(min=0).sqrt())
    return s, se, cnt


def held_tau(ts, se, force_zero=None):
    """(nkey,3): the measured straight transmission where the photos determine it (its error below its feasible range
    1: two measured numbers compared), clipped to [0, 1]; nan elsewhere, and for a sheet the agent says is diffusing"""
    out = torch.where(torch.isfinite(se) & (se < 1.0), ts.clamp(0, 1), torch.full_like(ts, float('nan')))
    if force_zero is not None:
        fz = torch.as_tensor(np.asarray(force_zero, bool), device=out.device)
        out = torch.where(fz[:, 1:2], torch.full_like(out, float('nan')), out)
    return out


def _split_held(A, b, t, fz=None):
    """the bounded least squares of solve_sheets with the straight transmission held at t (n,): the reflectance a and
    the diffuse transmission tau_d >= 0 with a + tau_d = 1 - t (a sheet absorbs nothing), one free number, closed form.
    A (n,3,3), b (n,3) numpy over [a, tau_s, tau_d]; fz (n,3) bool: terms the sheet does not have."""
    n = len(A)
    t = np.clip(t, 0, 1); S_ = 1 - t
    c0 = np.stack([np.zeros(n), t, S_], 1)                # a = 0: everything else goes through diffusely
    e = np.array([1.0, 0.0, -1.0])
    Ae = A @ e
    den = Ae @ e
    num = b @ e - np.einsum('ni,ni->n', Ae, c0)
    av = np.where(den > 0, num / np.maximum(den, 1e-300), S_)   # nothing separates the two: no diffuse transmission
    av = np.clip(av, 0, S_)
    if fz is not None:
        av = np.where(fz[:, 2], S_, av)
        av = np.where(fz[:, 0], 0.0, av)
    out = np.zeros((n, 3)); out[:, 0] = av; out[:, 1] = t; out[:, 2] = S_ - av
    return out


def solve_sheets(X, Y, w, key, nkey, hid, grp, ngrp, lo=None, ub=None, on_bound=True, iters=6, fixed=None, force_zero=None,
                 ts_held=None):
    """(a, tau_s, tau_d) of every sheet and channel by the exact bounded least squares (fitlights4._lsq_box; a, tau >=
    0, a + tau_s + tau_d = 1 with on_bound: a sheet absorbs nothing). A sheet with no straight transmission by the
    agent's statement (force_zero[..., 1]: diffusing: lamp shades, blinds, thick cloth) keeps only the energy bound
    a + tau_d <= 1: its photos are its reflection and its glow, with no light seen through it whose strength the
    split would leave open, and such sheets do absorb (kitchen: a blind that is opaque in truth came out as
    reflectance 0.6-0.7 + transmission 0.3-0.4 or as reflectance 1 under the equality, and pulled the sky's strength
    down).
    X (m, 3 channels, 3 terms) = [front E / pi, radiance behind, back E / pi], Y (m, 3) the photos, w (m, 3) weights
    (0: not used), key (m,) the sheet of each observation.
    hid (m,): the ray behind meets a patch the photos did not measure; grp (m,) its patch (SheetObs.grp). The radiance
    of each such patch is an unknown that all its observations share, inside the bounds lo, ub (m,3; the patch's are
    the weighted means of its observations'; default 0 and none): what a surface that does not emit can send
    (SheetObs.lo, upper). Inside its bounds it is eliminated exactly (the observations of a patch enter with their
    weighted patch mean taken off, like the per-texel diffuse value of the highlight fit and the albedo of a uniform
    region in the light fit), so what is behind costs nothing and is not read from the model; only the differences
    between the sheet texels in front of one patch count. A patch that would have to be darker than its lower bound or
    brighter than its upper bound sits at that bound and its observations enter as they are: a view that shows more
    light behind the sheet than a surface there could send keeps its residual (a light is missing, too small or too
    weak there).
    ts_held (nkey,3): the straight transmission where the photos measured it (measured_tau, held_tau), nan elsewhere:
    held, and the other two split what is left (_split_held).
    fixed (nkey, 3, 3): these values instead of the solve (the patches still eliminated at them). force_zero (nkey, 3)
    bool: terms a sheet does not have (zero_terms).
    Returns beta (nkey, 3, 3) [sheet, channel, term], the effective design Xe (m,3,3) and target Ye (m,3) of the last
    solve, and the patches' state (ngrp, 3): 0 eliminated, 1 at the lower bound, 2 at the upper bound."""
    import fitlights4
    Xh = X.clone()
    Xh[hid, :, 1] = 0
    g = grp.clamp(min=0)
    wh = w * hid[:, None].float()
    ng_ = max(ngrp, 1)
    gs = fitlights4.gsum             # the patches' sums in double: their order of addition must not show (see there)
    sw = gs(ng_, g, wh)
    den = sw.clamp(min=1e-30)
    xb = gs(ng_, g, wh[..., None] * Xh) / den[..., None]
    yb = gs(ng_, g, wh * Y) / den
    lob = torch.zeros((ng_, 3), device=DEV)
    if lo is not None:
        lob = gs(ng_, g, wh * lo) / den
    ubb = torch.full((ng_, 3), float('inf'), device=DEV)
    if ub is not None:
        fin = torch.isfinite(ub)
        ubb = gs(ng_, g, wh * torch.where(fin, ub, torch.zeros_like(ub))) / den
        open_ = gs(ng_, g, wh * (~fin).float())
        ubb = torch.where((open_ > 0) | (sw <= 0), torch.full_like(ubb, float('inf')), ubb)
    ubf = torch.where(torch.isfinite(ubb), ubb, torch.zeros_like(ubb))
    gkey = torch.zeros(ng_, dtype=torch.int64, device=DEV)
    gkey[g[hid]] = key[hid]
    state = torch.zeros((ng_, 3), dtype=torch.int64, device=DEV)
    kc = (key[:, None] * 3 + torch.arange(3, device=DEV)[None]).reshape(-1)
    wd = w.double()
    beta = torch.zeros((nkey, 3, 3), device=DEV); Xe, Ye = Xh, Y
    fz = None if force_zero is None else np.repeat(np.asarray(force_zero, bool), 3, 0)
    th = None if ts_held is None else torch.as_tensor(ts_held, dtype=torch.float32).reshape(-1).cpu().numpy().astype(np.float64)
    for _ in range(iters):
        sg = state[g]
        fr = (sg == 0) & hid[:, None]
        at = (sg > 0) & hid[:, None]
        Xe = torch.where(fr[..., None], Xh - xb[g], Xh)
        Xe[..., 1] = torch.where(at, torch.where(sg == 1, lob[g], ubf[g]), Xe[..., 1])
        Ye = torch.where(fr, Y - yb[g], Y)
        Xd = Xe.double()
        A = torch.zeros((nkey * 3, 3, 3), device=DEV, dtype=torch.float64)
        b = torch.zeros((nkey * 3, 3), device=DEV, dtype=torch.float64)
        A.index_add_(0, kc, (wd[..., None, None] * Xd[..., :, None] * Xd[..., None, :]).reshape(-1, 3, 3))
        b.index_add_(0, kc, (wd[..., None] * Xd * Ye.double()[..., None]).reshape(-1, 3))
        if fixed is not None:
            beta = fixed
        else:
            A_, b_ = A.cpu().numpy(), b.cpu().numpy()
            bt = fitlights4._lsq_box(A_, b_, None, on_bound=on_bound, force_zero=fz)
            if on_bound and fz is not None and fz[:, 1].any():          # diffusing sheets: the energy bound only
                dz = fz[:, 1]
                bt[dz] = fitlights4._lsq_box(A_[dz], b_[dz], None, on_bound=False, force_zero=fz[dz])
            if th is not None and on_bound:
                has = np.isfinite(th)
                if has.any():
                    bt[has] = _split_held(A_[has], b_[has], th[has], None if fz is None else fz[has])
            beta = torch.as_tensor(bt, dtype=torch.float32, device=DEV).reshape(nkey, 3, 3)
        ts = beta[gkey][:, :, 1]
        mp = yb - (xb * beta[gkey]).sum(-1)                  # tau_s x the patch's radiance, as its observations ask
        new = torch.zeros_like(state)
        new[mp < ts * lob] = 1
        new[torch.isfinite(ubb) & (mp > ts * ubf)] = 2
        new[sw <= 0] = 0
        if bool((new == state).all()):
            break
        state = new
    return beta, Xe, Ye, state


def context(S, lights):
    """the per-row camera averages of every translucent texel (S.translucent_objects), for the room's irradiance:
    {'slot' (nobs,) index into the arrays or -1, 'obj' (nrows,) translucent index, 'C_unit', 'Cm', 'Cw', 'lights'}"""
    objs = list(getattr(S, 'translucent_objects', []) or [])
    if not objs:
        return None
    ids = [S.names.index(o) for o in objs]
    rows = np.nonzero(np.isin(S.obj[S.fo], ids))[0]
    if not len(rows):
        return None
    so = SheetObs(S, rows)
    C_unit, Cm, Cw = so.camera_average(lights)
    slot = torch.full((S.nobs,), -1, dtype=torch.int64, device=DEV)
    slot[so.rows_t] = torch.arange(len(so.rows), device=DEV)
    return {'slot': slot, 'C_unit': C_unit, 'Cm': Cm, 'Cw': Cw, 'lights': [dict(L) for L in lights], 'n_rows': len(rows)}


def correction(parts, tau, x, world):
    """the translucent part of E / pi from the gather's per-texel parts (k, nc, 8 + nl) = [Am(3), Bm(3), Aw, Bw, B_l]:
    sum_c tau_c (Am_c - Bm_c + (Aw_c - Bw_c) world - sum_l B_cl x_l); tau (nc,3), x (nl,3), world (3,)"""
    Am, Bm, Aw, Bw, Bl = parts[..., 0:3], parts[..., 3:6], parts[..., 6], parts[..., 7], parts[..., 8:]
    w = torch.as_tensor(world, dtype=torch.float32, device=DEV)
    inner = Am - Bm + (Aw - Bw)[..., None] * w
    if Bl.shape[-1]:
        inner = inner - torch.einsum('kcl,lj->kcj', Bl, x)
    return (inner * tau[None]).sum(1)


def _seen_through(so, lights, Y, coef, Ef, Eb, t, sc):
    """STEP19: faces that no photo saw directly but that the cameras saw through the sheet (a window frame behind a
    curtain). Each such view says tau_s L_face = photo - a E_front / pi - tau_d E_back / pi; per face the least-squares
    L_face over its views (weights tau_s^2, the fusion's weights), its error from the sheet's residual scale, and which
    side of the face the views met. Only views whose ray behind met no explicit light first and read an unobserved
    face (state 3, or the face fill, state 5)."""
    S = so.S
    _, covered = so.front(lights)
    use = so.hit & ~covered & ((so.st == 3) | (so.st == 5)) & ~so.sat
    if not use.any() or float(coef[:, 1].max()) <= 0:
        return None
    r = Y - coef[:, 0][None] * Ef[t] - coef[:, 2][None] * Eb[t]
    ts = coef[:, 1][None].expand_as(r)
    f = so.pid[use]
    uf, inv = torch.unique(f, return_inverse=True)
    w = so.wf[use][:, None]
    num = torch.zeros((len(uf), 3), device=DEV).index_add_(0, inv, w * ts[use] * r[use])
    den = torch.zeros((len(uf), 3), device=DEV).index_add_(0, inv, w * ts[use] ** 2)
    n = torch.zeros(len(uf), device=DEV).index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
    front = ((so.D[use] * S.Nft[f]).sum(-1) < 0).float()
    fr = torch.zeros(len(uf), device=DEV).index_add_(0, inv, front) / n
    L = (num / den.clamp(min=1e-12)).clamp(min=0)
    sd = sc[None] / den.clamp(min=1e-12).sqrt()
    return {'faces': uf.cpu().numpy(), 'L': L.cpu().numpy(), 'sd': sd.cpu().numpy(), 'front_share': fr.cpu().numpy(),
            'views': n.cpu().numpy()}


def fit_sheet(model, rows, name='', quiet=False, max_texels=None, n_back=128, seed=3, coef=None):
    """(a, tau_s, tau_d) of one translucent object, per channel, with the lights held: the same evidence and the same
    solve as the light fit's evidence T (measured_tau where the photos measure the straight transmission; solve_sheets:
    what is behind a patch the photos did not measure is an unknown inside its physical bounds, eliminated; a, tau >=
    0, a + tau_s + tau_d = 1; robust weights), with errors clustered over 3D cells. Front irradiance: the model of the
    room (adjust4.Model.E with the translucent correction at the light fit's tau_s); back irradiance: measured on the
    back side plus the explicit lights.
    The reflectance is one value per sheet (STEP26): per texel it is what is left of the photo after the light that
    comes through, and where a light is behind the sheet that light is most of the photo (bedroom: 0.92 of 0.96), so
    a per-texel value there is the error of the transmitted part divided by a small front irradiance: stripes and the
    print of the window, not the cloth.
    coef = {'a', 'tau_s', 'tau_d'}: no solve; the residuals and the faces seen through the sheet at these values."""
    t0 = time.time()
    S = model.S
    so = SheetObs(S, rows, max_texels, seed=seed)
    rows_t = so.rows_t
    lights = model.lights
    X_ = torch.as_tensor(np.array([L['x'] for L in lights], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
    world = torch.as_tensor(model.world, dtype=torch.float32, device=DEV)
    Ef = model.E(rows_t)
    Nb = -so.G.N
    Eb, frb = S.gather_pts(so.G.P, Nb, n=n_back, seed=seed, emit_objs=model.emit_objs(), keys=rows_t)
    Eb = Eb + frb[:, :1] * world
    for i, L in enumerate(lights):
        if L['type'] == 'emitter':
            continue
        Eb = Eb + S.direct_pts(L, so.G.P, Nb, n=32, seed=seed + 1, keys=rows_t)[:, None] * X_[i]
    Lb, known, hid, meas, lo, _ = so.evidence(lights, model.world)
    use = (known | hid) & ~so.sat
    t = so.t
    X = torch.stack([Ef[t], Lb, Eb[t]], -1)                     # (obs, 3 channels, 3 terms)
    Y = so.Y
    m = len(Y)
    key = torch.zeros(m, dtype=torch.int64, device=DEV)
    cl = torch.as_tensor(so.G.cl[so.G.t], device=DEV)
    ncl = int(so.G.cl.max()) + 1
    fz = zero_terms(model, [name])
    ts_m, ts_se, ts_n = measured_tau(Y, Lb, meas & ~so.sat, key, 1, cl, ncl)
    held = held_tau(ts_m, ts_se, fz)
    usef = use.float()[:, None].expand(-1, 3)
    w = usef.clone(); beta = torch.zeros((1, 3, 3), device=DEV); sc_ = torch.ones(3, device=DEV)
    r = torch.zeros_like(Y); Xe = X
    state = torch.zeros((max(so.ngrp, 1), 3), dtype=torch.int64, device=DEV)
    fixed = None if coef is None else torch.as_tensor(np.stack([np.asarray(coef[k_], float) for k_ in ('a', 'tau_s', 'tau_d')], 1),
                                                       dtype=torch.float32, device=DEV)[None]
    for _ in range(6):                                          # robust (Huber), bounded
        beta, Xe, Ye, state = solve_sheets(X, Y, w / sc_[None] ** 2, key, 1, hid, so.grp, so.ngrp, lo=lo, fixed=fixed,
                                           force_zero=fz, ts_held=held)
        r = Ye - (Xe * beta[0][None]).sum(-1)
        for c in range(3):
            rc = r[use, c]
            sc_[c] = 1.4826 * (rc - rc.median()).abs().median() + 1e-9
        u = (r / sc_[None]).abs()
        w = torch.where(u <= 1.345, torch.ones_like(u), 1.345 / u.clamp(min=1e-12)) * usef
    coef = beta[0]                                              # (channel, term)
    out = {'a': coef[:, 0].tolist(), 'tau_s': coef[:, 1].tolist(), 'tau_d': coef[:, 2].tolist(), 'se': [], 'undetermined': []}
    wt = w / sc_[None] ** 2
    for c in range(3):
        Xc = Xe[:, c, :]
        A = (Xc * wt[:, c][:, None]).T @ Xc
        gi = Xc * (wt[:, c] * r[:, c])[:, None]
        Gc = torch.zeros((ncl, 3), device=DEV).index_add_(0, cl, gi)
        Ai = torch.linalg.pinv(A)
        se = torch.sqrt((Ai @ (Gc.T @ Gc) @ Ai).diagonal().clamp(min=0)).tolist()
        if bool(torch.isfinite(held[0, c])):
            se[1] = float(ts_se[0, c])                          # the held straight transmission: the error of its own fit
        out['se'].append(se)
        # the feasible range of each of the three is [0, 1]: an error larger than that range says the photos do not
        # determine it (two measured numbers compared, no threshold)
        out['undetermined'].append([nm for nm, s in zip(('a', 'tau_s', 'tau_d'), se) if not (s < 1.0)])
    refl_tex = np.repeat(np.asarray(out['a'], np.float32)[None], so.nt, 0)
    hu = hid & use
    # for the report: the light in the photos that is more than what is behind could send if it does not shine
    ex = beyond_bound(X, Y, w / sc_[None] ** 2, key, 1, hid, so.grp, so.ngrp, lo, so.upper(lights, model.world), beta, fz)
    res = dict(out, name=name, texels=so.nt, observations=int(use.sum()), usable_share=float(use.float().mean()),
               hidden_share=float(hu.float().sum() / use.float().sum().clamp(min=1)), patches=int(so.ngrp),
               brighter_behind_share=float(ex[use].sum() / Y[use].mean(1).sum().clamp(min=1e-12)),
               tau_s_measured={'value': ts_m[0].tolist(), 'se': ts_se[0].tolist(), 'views': int(ts_n[0]),
                               'held': torch.isfinite(held[0]).tolist()},
               rows=so.rows, reflectance=refl_tex, seconds=time.time() - t0)
    res['seen_through'] = _seen_through(so, lights, Y, coef, Ef, Eb, t, sc_)
    if not quiet:
        tm_ = res['tau_s_measured']
        print('translucent %s (%d texels, %d of %d observations usable, %.0f%% of them with an unmeasured patch behind, %.0fs): reflectance a %s, '
              'straight through %s, diffusely %s; errors %s%s'
              % (name, so.nt, res['observations'], len(Y), 100 * res['hidden_share'], res['seconds'], np.round(out['a'], 3).tolist(),
                 np.round(out['tau_s'], 3).tolist(), np.round(out['tau_d'], 3).tolist(),
                 np.round(np.array(out['se']), 3).tolist(),
                 ('; not determined by the photos: %s' % sorted({u for q in out['undetermined'] for u in q}))
                 if any(out['undetermined']) else ''))
        print('   straight transmission measured on %d views with a photographed surface behind: %s +- %s (%s); %.1f%% of the light in its '
              'photos is more than what is behind could send' % (tm_['views'], np.round(tm_['value'], 3).tolist(), np.round(tm_['se'], 3).tolist(),
              'held' if all(tm_['held']) else ('held in part' if any(tm_['held']) else 'not determined: set with the other two'),
              100 * res['brighter_behind_share']))
    return res
