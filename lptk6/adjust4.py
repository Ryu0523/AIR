"""lptk6 light model (from lptk4 adjust4; the neighbour-ratio fit of STEP9-10 was dropped in STEP11 and is removed).

Model: E(t) / pi = E_meas(t) + sum_k x_k e_k(t) + world * escape(t), per texel t and channel, where E_meas is the
measured incident light (photos at ray hits), e_k the unit pattern of light k (area-averaged, shared samples) and x_k
its RGB strength in photo units. Params: the free parameters of a fit as a vector (fitlights4, imprint4).
"""
import math, time, copy, json, hashlib
import numpy as np
import torch

import core4  # noqa: F401  (Scene4)

DEV = 'cuda'
GEOM = ('location', 'direction', 'size', 'angle', 'spot_size', 'spot_blend', 'radius', 'length', 'axis')


def lkey(L):
    d = {k: v for k, v in L.items() if k not in ('name', 'x', 'se', 'rgb') and not k.startswith('_')}
    return hashlib.md5(json.dumps(d, sort_keys=True, default=float).encode()).hexdigest()


def make_room(cache, cap, keep):
    """room for one more entry in a cache keyed by light. Once it holds more than cap entries, the oldest entry of a
    light that is not in keep (the lights in use now) is dropped: a trial, a removed or moved light, another version's.
    The entries of the lights in use always stay, however many they are: with a plain cap, a scene with more lights
    than the cap traced every light's shadow rays again at every evaluation of a fit (the fit reads all lights in the
    same order, so each read found its entry just dropped: hz_demo2, 51 area lights against caps of 49 and 25, 13 s per
    evaluation instead of a fraction of a second; STEP26 section 44 item 18). cap only says how many results of lights
    no longer in use are kept for reuse; no estimate passes through it."""
    if len(cache) > cap:
        for k in cache:
            if k not in keep:
                cache.pop(k)
                return


def _rot(v, a, b):
    """rotate unit vector v by small angles a, b about two axes perpendicular to it"""
    v = np.asarray(v, float); v = v / np.linalg.norm(v)
    t = np.cross(v, [1.0, 0, 0] if abs(v[0]) < 0.9 else [0, 1.0, 0]); t /= np.linalg.norm(t)
    s = np.cross(v, t)
    g = math.hypot(a, b)
    w = v * math.cos(g) + (t * a + s * b) * (math.sin(g) / max(g, 1e-15))
    return list(w / np.linalg.norm(w))


def _clean(L):
    return {k: copy.deepcopy(v) for k, v in L.items() if not k.startswith('_')}


def _group_median(lab, vals):
    """per label the median of vals (k, C) and the robust spread (1.4826 x the median absolute deviation, pooled over
    the columns; nan below 3 members), all labels at once: (labels (g,), median (g, C), spread (g,), count (g,))"""
    lab = np.asarray(lab); vals = np.asarray(vals, np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    u, inv, n = np.unique(lab, return_inverse=True, return_counts=True)
    st = np.cumsum(n) - n
    lo, hi = st + (n - 1) // 2, st + n // 2

    def med(x):
        out = np.empty((len(u), x.shape[1]))
        for c in range(x.shape[1]):
            xs = x[np.lexsort((x[:, c], inv)), c]
            out[:, c] = 0.5 * (xs[lo] + xs[hi])
        return out
    m = med(vals)
    dev = np.abs(vals - m[inv]).mean(1, keepdims=True) if vals.shape[1] > 1 else np.abs(vals - m[inv])
    sp = 1.4826 * med(dev)[:, 0]
    sp[n < 3] = np.nan
    return u, m, sp, n


class Model:
    """lights: list of dicts (lights4 types) with 'x' = RGB strength; world: RGB radiance of the world."""

    def __init__(self, S, lights, world=None, n_gather=256, n_direct=64, seed=7):
        self.S = S
        self.lights = [dict(L) for L in lights]
        for L in self.lights:
            L.setdefault('x', [1.0, 1.0, 1.0])
        self.world = np.zeros(3) if world is None else np.asarray(world, float)
        self.ng, self.nd, self.seed = n_gather, n_direct, seed
        n = S.nobs
        self.gm = torch.zeros((n, 3), device=DEV); self.gfr = torch.zeros((n, 4), device=DEV)
        self.gsd = torch.zeros((n, 3), device=DEV)       # uncertainty of the measured incident light (borrowed / unknown)
        self.gtr = torch.zeros((n, 3), device=DEV)       # the part of it read on translucent surfaces (STEP15)
        self.gcl = torch.zeros((n, 3), device=DEV)       # the part read on clipped texels (lower bounds)
        self.g_ok = torch.zeros(n, dtype=torch.bool, device=DEV)
        self.e = {}           # light key -> (values (n,), computed mask (n,))
        self.light_cov = None  # STEP17 2b: {'free': [(light, param, k)], 'cov'} from the last fit_lights that set values
        # STEP19: light through translucent sheets. tau_s per translucent object (S.translucent_objects order), set by
        # the light fit's evidence T (or the bake); the gather's per-texel parts of the correction; the lights' units
        # through one sheet; the face fill of faces no photo saw
        self.tau_s = {}       # object name -> tau_s (3,)
        self.sheets = {}      # sheet name -> its fit's {'a', 'tau_s', 'tau_d'} (3,) each: the one result every step uses (STEP26)
        self.sheets_key = None  # what that result was fitted under (lights, regions): stale when it differs
        self.eT = {}          # light key -> (values (n, nc), computed mask (n,)); None values: the light is behind no sheet
        self.tp_slot = torch.full((n,), -1, dtype=torch.int64, device=DEV); self.tp = None
        self._key = None
        self.face_fill_on = True

    def light(self, name):
        return next(L for L in self.lights if L['name'] == name)

    def invalidate(self):
        """drop every cached gather"""
        self.g_ok[:] = False

    def clipped_patches(self, exclude=None, top=5):
        """the patches saturated in every photo that sees them (core4.saturated_blocks; exclude: the lamp patches):
        how bright each is at least (the lower bound the photos give) against what the light of the model there makes
        on a white surface (E / pi). A ratio above 1: no lit surface is that bright under these lights, so the patch
        emits (a lamp, a window, a screen). Measured only: such texels read their lower bound in every ray."""
        S = self.S
        brow, nb = S.saturated_blocks(exclude)
        if nb == 0:
            return {'patches': 0}
        rows = np.nonzero(brow >= 0)[0]
        E0 = self.E(torch.as_tensor(rows, device=DEV)).mean(1).clamp(min=1e-12).cpu().numpy()
        lb = np.asarray(S.tex_L[rows], np.float64).mean(1)
        b = brow[rows]
        n = np.bincount(b, minlength=nb)
        ratio = np.bincount(b, lb, nb) / np.maximum(np.bincount(b, E0, nb), 1e-12)
        emits = ratio > 1
        C = S.texel_centres(rows)
        cen = np.stack([np.bincount(b, C[:, k], nb) for k in range(3)], 1) / np.maximum(n, 1)[:, None]
        order = [int(i) for i in np.argsort(-(n * emits))[:top] if emits[i]]
        return {'patches': int(nb), 'texels': int(len(rows)), 'brighter_than_a_white_surface_could_be': int(emits.sum()),
                'texels_in_those': int(n[emits].sum()),
                'largest_of_those': [{'texels': int(n[i]), 'centre': np.round(cen[i], 3).tolist(),
                                      'at_least_this_many_times_white': round(float(ratio[i]), 2)} for i in order],
                'note': 'a patch saturated in every photo that sees it reads the lower bound the photos give. One that is '
                        'brighter than a white surface could be under your lights emits: mark it as a lamp (mark_lamp) or '
                        'put a light there'}

    def brighter_than_white(self, receivers, exclude=None, reg_row=None, reg_names=None, k=2000, nr=256, seed=3, cell_scale=64, show=12):
        """STEP26 section 44: the model's light at a surface = its explicit lights + the light it reads from the photos
        of the other surfaces. A photographed surface that is brighter than a white surface would be under that light
        sends light no reflectance can account for: it shines itself (a lamp, a screen, a window), it is a sheet that
        lets light through and was not marked, or a light that shines on it is missing or too weak. The model still
        reads that light from the photos, so its irradiance is right, but nothing the export holds can send it.
        Measured where it arrives: from a sample of the receiving texels (receivers: rows; k of them) the rays the
        gather casts (nr each, cosine-weighted); a ray that meets a photographed texel takes that texel's excess
        (photo - E / pi where above 0; clipped texels: the photos' lower bound, so "at least"). Not counted: the lamp
        patches and what the agent says does not reflect diffusely (exclude), and a ray that meets an explicit light
        first. Returns the share of the receivers' light (E, with the explicit lights) that is such excess, by the
        region it comes from, and the places it comes from (cells of cell_scale texels, the light fit's cluster size;
        the fewest cells that hold 90% of it are described, touching ones of one region joined; show of them listed:
        display only, the totals count all)."""
        import trans4
        S = self.S
        rows = np.asarray(receivers)
        if not len(rows):
            return {'share': 0.0, 'places': []}
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(rows, k, replace=False)) if len(rows) > k else np.sort(rows)
        K = len(rows); rt = torch.as_tensor(rows, device=DEV)
        g = torch.Generator(device=DEV); g.manual_seed(seed)
        P = torch.as_tensor(S.texel_centres(rows), dtype=torch.float32, device=DEV); N = S.Nt_row[rt].float()
        a_ = torch.where(N[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=DEV), torch.tensor([0, 1.0, 0], device=DEV))
        tg = torch.linalg.cross(N, a_); tg = tg / tg.norm(dim=1, keepdim=True); bb = torch.linalg.cross(N, tg)
        u = torch.rand((K, nr, 2), device=DEV, generator=g)
        r_, ph = u[..., 0].sqrt(), 2 * math.pi * u[..., 1]
        D = ((r_ * ph.cos())[..., None] * tg[:, None] + (r_ * ph.sin())[..., None] * bb[:, None]
             + (1 - u[..., 0]).clamp(min=0).sqrt()[..., None] * N[:, None]).reshape(-1, 3)
        O = (P + N * S.offset_t(P))[:, None].expand(K, nr, 3).reshape(-1, 3)
        th, pid = S.cast_t(O, D); hit = torch.isfinite(th)
        Hp = O[hit] + D[hit] * th[hit, None]
        _, sh, rh = S.lookup_t(pid[hit], Hp, with_row=True, D=D[hit])
        ok = (rh >= 0) & ((sh == 0) | (sh == 1))
        gl = [q for q in (getattr(S, 'gather_lights', None) or []) if q['type'] == 'area']
        if gl:      # a ray that meets an explicit light's surface first reads 0 there (the light carries it)
            tgeo = torch.where(hit, th, torch.full_like(th, float('inf')))
            ok = ok & ~trans4.lights_first(gl, O, D, tgeo)[2][hit]
        if exclude is not None:
            ok = ok & ~torch.as_tensor(np.asarray(exclude, bool), device=DEV)[rh.clamp(min=0)]
        w3 = torch.tensor([0.2126, 0.7152, 0.0722], device=DEV)
        Erec = float((self.E(rt).clamp(min=0) @ w3).sum())                      # the receivers' light, summed
        # the explicit lights' own share of the receivers' light: what they send there directly and straight through the
        # sheets, and the world
        tt = self.tau_t(None)
        dsum = float((self.gather(rt)[1][:, 0] * float(torch.as_tensor(np.asarray(self.world, float), dtype=torch.float32, device=DEV) @ w3)).sum())
        for Lg in self.lights:
            xg = torch.as_tensor(np.asarray(Lg['x'], float), dtype=torch.float32, device=DEV)
            dsum += float(self.unit(Lg, rt).sum()) * float(xg @ w3)
            eT = self.unitT(Lg, rt) if tt is not None else None
            if eT is not None:
                dsum += float((((eT @ tt) * xg) @ w3).sum())
        expl = dsum / max(Erec, 1e-30)
        out = {'share': 0.0, 'lights_share': expl, 'without_a_source': 0.0, 'receivers': int(K), 'places': []}
        if not bool(ok.any()) or Erec <= 0:
            return out
        ur, inv = torch.unique(rh[ok], return_inverse=True)
        urn = ur.cpu().numpy()
        Eu = self.E(ur).clamp(min=0)
        Lu = torch.as_tensor(np.where(S.cens[urn][:, None], S.cbound[urn], S.fL[urn]), dtype=torch.float32, device=DEV)
        good = torch.isfinite(Lu).all(1) & torch.isfinite(Eu).all(1)
        Xu = torch.where(good, (Lu - Eu).clamp(min=0) @ w3, torch.zeros(len(ur), device=DEV))
        X = Xu[inv].double().cpu().numpy()                                     # per counted ray
        tot = float(X.sum()) / nr                                              # summed over the receivers, E / pi units
        out['share'] = tot / Erec
        # of the light that reaches the receivers first-hand (from a source, not reflected on): the part from such surfaces.
        # The rest of the receivers' light is reflected between surfaces and is fed by these two
        out['without_a_source'] = out['share'] / max(out['share'] + max(expl, 0.0), 1e-30)
        if tot <= 0:
            return out
        hrow = urn[inv.cpu().numpy()]
        Ll = (Lu @ w3)[inv].double().cpu().numpy(); El = (Eu @ w3)[inv].double().cpu().numpy()
        cl = S.cens[hrow]
        out['clipped_share_of_it'] = float((X * cl).sum() / X.sum())
        rr = np.asarray(reg_row)[hrow] if reg_row is not None else np.zeros(len(hrow), np.int64)
        if reg_row is not None:
            by = np.bincount(rr, X, minlength=len(reg_names))
            out['by_region'] = {reg_names[i]: float(by[i] / X.sum()) for i in np.argsort(-by) if by[i] > 0}
        hot = X > 0
        C = Hp[ok].double().cpu().numpy()[hot]; Xh = X[hot]; rrh = rr[hot]
        cs = cell_scale * float(np.median(S.cell[hrow]))
        key, inv2 = np.unique(np.concatenate([np.floor(C / cs).astype(np.int64), rrh[:, None]], 1), axis=0, return_inverse=True)
        inv2 = inv2.ravel()
        fc = np.bincount(inv2, Xh, len(key)); oc = np.argsort(-fc)
        core = np.zeros(len(key), bool); core[oc[:int(np.searchsorted(np.cumsum(fc[oc]), 0.9 * fc.sum())) + 1]] = True
        out['spread_thinly_share'] = float(fc[~core].sum() / X.sum())
        keep = core[inv2]
        key2, inv3 = np.unique(inv2[keep], return_inverse=True)
        keyc = key[key2]; nk = len(keyc)
        idx = {tuple(k_): i for i, k_ in enumerate(keyc.tolist())}
        par = np.arange(nk)

        def root(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for (cx, cy, cz, q_), i in idx.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        j = idx.get((cx + dx, cy + dy, cz + dz, q_))
                        if j is not None and j > i:
                            a2, b2 = root(i), root(j)
                            if a2 != b2:
                                par[b2] = a2
        lab = np.unique(np.array([root(i) for i in range(nk)]), return_inverse=True)[1][inv3]
        npl = int(lab.max()) + 1
        Ck, Xk = C[keep], Xh[keep]
        fx = np.bincount(lab, Xk, npl)
        cen = np.stack([np.bincount(lab, Xk * Ck[:, q_], npl) for q_ in range(3)], 1) / np.maximum(fx, 1e-30)[:, None]
        lo = np.full((npl, 3), np.inf); hi = np.full((npl, 3), -np.inf)
        np.minimum.at(lo, lab, Ck); np.maximum.at(hi, lab, Ck)
        rat = np.bincount(lab, Ll[hot][keep], npl) / np.maximum(np.bincount(lab, El[hot][keep], npl), 1e-30)
        clp = np.bincount(lab, Xk * cl[hot][keep], npl) / np.maximum(fx, 1e-30)
        regp = np.zeros(npl, np.int64); regp[lab] = rrh[keep]
        order = np.argsort(-fx)
        out['places'] = [{'share_of_it': float(fx[i] / X.sum()), 'centre': np.round(cen[i], 3).tolist(),
                          'from': np.round(lo[i], 2).tolist(), 'to': np.round(hi[i], 2).tolist(),
                          'region': reg_names[regp[i]] if reg_names is not None else None,
                          'times_white': float(rat[i]), 'clipped_share': float(clp[i])} for i in order[:show]]
        out['places_in_all'] = npl
        out['listed_share'] = float(fx[order[:show]].sum() / X.sum())
        out['note'] = ('lights_share: the part of the light at the receiving surfaces that your lights send there directly; without_a_source: '
                       'of the light that reaches them first-hand, the part that comes from such too-bright surfaces instead of your lights. '
                       'share: how much of the light your model has at the receiving surfaces comes from surfaces that are brighter '
                       'than a white surface could be under your lights (times_white: how many times, over their too-bright part; at '
                       'least, where clipped). The model reads that light from the photos, but nothing in it sends it, so the exported '
                       'scene lacks it. Each place is one of three: it shines itself (mark_lamp and give it a light), it is part of '
                       'something translucent you did not mark (add it to that region), or a light that shines on it is missing or '
                       'too weak')
        return out

    def sheet_key(self):
        """what the sheets' fitted (a, tau_s, tau_d) depend on: the lights with their strengths, the world, the translucent
        set and its texels, the mirrors and the lamp patches"""
        S = self.S
        er = getattr(S, 'emit_row_t', None)
        # STEP26 section 32: the translucent regions' own texels and the mirrors, not every change of any region
        # (the counter reg_gen): outlining another region after a light fit made the next bake fit the sheets again
        # with the lights held, and that fit splits reflection and diffuse transmission differently
        tm = getattr(S, 'translucent_obj_t', None); rr_ = getattr(S, 'reg_row_t', None)
        if tm is not None and rr_ is not None:
            ix = tm[rr_].nonzero().squeeze(1)
            tsig = [int(len(ix)), int((ix % 1000003).sum())]
        else:
            tsig = [0, 0]
        mf = getattr(S, 'mirror_face_t', None)
        return hashlib.md5(json.dumps([[_clean(L) for L in self.lights], np.asarray(self.world, float).tolist(),
                                       list(getattr(S, 'translucent_objects', []) or []), getattr(self, 'sheet_mode', None) or {},
                                       tsig, 0 if mf is None else int(mf.sum()),
                                       0 if er is None else int(er.sum())], sort_keys=True, default=float).encode()).hexdigest()

    def emit_objs(self):
        return sorted({self.S.names.index(o) for L in self.lights if L['type'] == 'emitter' for o in L.get('objects', [])})

    def geo_key(self):
        """what the measured light depends on besides the photos (STEP19): the lights' geometry (their emitting surfaces
        cover what is behind them; the camera averages behind the translucent sheets) and the translucent set"""
        return hashlib.md5(json.dumps([[L['name'], lkey(L)] for L in self.lights] + [list(getattr(self.S, 'translucent_objects', []) or [])],
                                      default=float).encode()).hexdigest()

    def refresh(self, force=False, fill=False):
        """bring the scene's light-dependent readings up to date with the lights: the area lights that cover what is
        behind them (core4 gather), the camera averages behind translucent sheets (trans4.context); the cached measured
        light is dropped when they change. The face fill (faces no photo saw, a stand-in with a wide uncertainty) is
        computed again whenever the lights' geometry changes, and when asked (fill=True: after a light fit, the bake)."""
        import trans4
        S = self.S
        k = self.geo_key()
        need_fill = False
        if k != self._key or force:
            S.gather_lights = [dict(L) for L in self.lights]
            S.trans_ctx = trans4.context(S, self.lights) if getattr(S, 'translucent_obj_t', None) is not None else None
            self.ctx_names = [L['name'] for L in self.lights]
            self._key = k
            self.invalidate()
            self.tp_slot[:] = -1; self.tp = None
            need_fill = True                    # the face fill is the model's light on unseen sides: with the new lights
        if fill:
            need_fill = True
        if need_fill and self.face_fill_on and not getattr(self, '_in_fill', False):
            self._in_fill = True
            try:
                self.fill_all()
            finally:
                self._in_fill = False

    def fill_all(self, albedo=None):
        """the face fill and the cameras' averages behind the sheets, in a fixed order (STEP26 section 44). The averages
        read what the room's light reads behind a sheet, the face fill included (trans4.SheetObs.behind). They used to
        be computed before the fill of the same refresh: with none right after a load, with the earlier geometry's
        later, so the irradiance depended on the calls before. Now: the averages without a fill while the fill is
        computed, then once more with the fill just computed, so a ray through a sheet and the cameras' average behind
        it read the same values. Used by refresh and by the bake."""
        import trans4
        S = self.S
        has_sheets = getattr(S, 'translucent_obj_t', None) is not None
        if has_sheets:
            S.set_face_fill(None, None, None)
            S.trans_ctx = trans4.context(S, self.lights)
            self.invalidate(); self.tp_slot[:] = -1; self.tp = None
        self.face_fill(albedo=albedo)
        if has_sheets:
            S.trans_ctx = trans4.context(S, self.lights)
        self.invalidate()
        self.tp_slot[:] = -1; self.tp = None

    def face_fill(self, n_gather=8, n_direct=4, per_part=48, seed=29, albedo=None):
        """the sides of faces that no photo saw (STEP19 C; lptk6 also the unseen side of observed faces, e.g. the back
        of a curtain seen from the window): radiance = an albedo x the irradiance on that side at the face centre
        (measured light + the explicit lights + the world), with a relative uncertainty. Computed once per face side,
        shared by every ray that meets it.
        Two steps in a fixed order, no iteration (STEP26): first the unseen sides of the translucent sheets, from the
        lights and the photos alone (every other unseen side unknown); then every other unseen side, which now reads
        the sheets' backs (a window frame behind a curtain is lit by the curtain's back). A fill that fed itself
        through the light fit made the window strength run away (STEP25); the sheet fit no longer reads the fill.
        Albedo: a translucent sheet: the reflectance a of its fit (model.sheets; a sheet with no fit yet has no fill:
        its photo holds the light that comes through, so photo / irradiance is not its reflectance). Every other
        region: albedo = (rows, values (k,3)) of a material fit: per face the median of its own fitted texels, else of
        the nearest face along the mesh that has some (core4.nearest_seen), else of its region; without a fit, or for
        a region without fitted texels: the median of photo / irradiance over per_part sampled texels of the region
        (STEP19). Every albedo is at most 1. albedo None: Model.fill_albedo (the session keeps its last material fit
        there, so the fill of a light fit and of the bake use the same albedo; before, a light fit's fill always took
        the region medians: in a kitchen the sides of the furniture that face the window, which no camera saw, took the
        0.84 of the default region, mostly white wall, and sent the walls a tenth of their light)."""
        S = self.S
        t0 = time.time()
        if albedo is None:              # the last material fit, when the session has one (the light fits' fill too)
            albedo = getattr(self, 'fill_albedo', None)
        S.set_face_fill(None, None, None)
        nF = len(S.F)
        cnt = np.bincount(S.fo, minlength=nF)
        sgn = np.bincount(S.fo, S.side.astype(np.float64), minlength=nF)     # > 0: the photos saw the normal's side
        unseen = cnt == 0
        real = S.Af > 0                        # zero-area faces (the stitching leaves a few): no normal, no ray meets them
        need_f = real & (unseen | (sgn < 0))   # front (normal side) needed: never seen, or seen only from the back
        need_b = real & (unseen | (sgn > 0))
        nr = S.npart
        # region albedo from samples of photo / irradiance (log), with its spread
        valid = ~S.cens & np.isfinite(S.fvar).all(1) & (S.fL > 0).all(1)
        rng = np.random.default_rng(seed)
        idx = np.nonzero(valid)[0]
        idx = idx[rng.permutation(len(idx))]
        part = S.part_row[idx]
        o = np.argsort(part, kind='stable'); idx, part = idx[o], part[o]
        rank = np.arange(len(idx)) - np.searchsorted(part, part)
        pick = np.sort(idx[rank < per_part])
        pa = np.full((nr, 3), np.nan); ps = np.full(nr, np.nan)
        if len(pick):
            self.invalidate()
            E = self.E(torch.as_tensor(pick, device=DEV), tau={}).cpu().numpy()
            la = np.log(np.maximum(S.fL[pick] / np.maximum(E, 1e-9), 1e-6))
            u, med, spr, _ = _group_median(S.part_row[pick], la)
            pa[u] = med; ps[u] = spr
        seen = np.isfinite(pa[:, 0])
        glob = np.median(pa[seen], 0) if seen.any() else np.log(np.full(3, 0.5))
        gsp = 1.4826 * np.median(np.abs(pa[seen] - glob)) if seen.sum() > 1 else 1.0
        pa[~seen] = glob; ps = np.where(np.isfinite(ps), ps, gsp)
        names_ = list(getattr(S, 'names', []))
        sheet_reg = np.zeros(nr, bool); fitted = np.zeros(nr, bool)
        for nm in (getattr(S, 'translucent_objects', None) or []):
            if nm not in names_:
                continue
            i_ = names_.index(nm)
            sheet_reg[i_] = True
            q = self.sheets.get(nm)
            if q is not None:
                top = np.clip(1 - np.asarray(q['tau_s'], float) - np.asarray(q['tau_d'], float), 0, 1)
                pa[i_] = np.log(np.maximum(np.minimum(np.asarray(q['a'], float), top), 1e-6)); fitted[i_] = True
        pa = np.minimum(pa, 0.0)                              # an albedo is at most 1
        alb_f = np.exp(pa)[S.part_f]                          # (nF,3) region albedo
        sd_f = ps[S.part_f]
        if albedo is not None and len(albedo[0]):
            r_, v_ = np.asarray(albedo[0]), np.asarray(albedo[1], float)
            ok = np.isfinite(v_).all(1) & ~sheet_reg[S.part_row[r_]]         # the sheets keep their fitted reflectance
            r_, v_ = r_[ok], np.clip(v_[ok], 0, 1)
            lv = np.log(np.maximum(v_, 1e-6))
            if len(r_):
                u, med, spr, _ = _group_median(S.part_row[r_], lv)           # the region, then the face itself
                M = np.full((nr, 3), np.nan); Sp = np.full(nr, np.nan); M[u] = med; Sp[u] = np.where(np.isfinite(spr), spr, gsp)
                has = np.isfinite(M[S.part_f, 0]) & ~sheet_reg[S.part_f]
                alb_f[has] = np.exp(M[S.part_f][has]); sd_f[has] = Sp[S.part_f][has]
                u, med, spr, _ = _group_median(S.fo[r_], lv)
                Mf = np.full((nF, 3), np.nan); Sf = np.full(nF, np.nan); Mf[u] = med; Sf[u] = np.where(np.isfinite(spr), spr, gsp)
                has = np.isfinite(Mf[:, 0])
                # a face with no fitted texel: the nearest face along the mesh that has some (core4.nearest_seen), not
                # the median of its region (bedroom agent run: a rug outlined in part; its unobserved pile faces took
                # the 0.8 of the default region and were exported 3-4x too bright)
                near = S.nearest_seen()
                nb = ~has & (near >= 0)
                nb[nb] = np.isfinite(Mf[near[nb], 0])
                Mf[nb] = Mf[near[nb]]; Sf[nb] = Sf[near[nb]]; has = (has | nb) & ~sheet_reg[S.part_f]
                alb_f[has] = np.exp(Mf[has]); sd_f[has] = Sf[has]
        w = torch.as_tensor(self.world, dtype=torch.float32, device=DEV)
        sheet_f = sheet_reg[S.part_f]
        s1_f, s1_b = need_f & sheet_f & fitted[S.part_f], need_b & sheet_f & fitted[S.part_f]
        Lf, Lb, rs, Ef_, Eb_ = self._fill_gather(np.nonzero(s1_f)[0], np.nonzero(s1_b)[0], alb_f, sd_f, w, n_gather, n_direct, seed)
        S.set_face_fill(Lf, Lb, rs, ok=(s1_f, s1_b))
        s2_f, s2_b = need_f & ~sheet_f, need_b & ~sheet_f
        L2f, L2b, rs2, E2f, E2b = self._fill_gather(np.nonzero(s2_f)[0], np.nonzero(s2_b)[0], alb_f, sd_f, w, n_gather, n_direct, seed)
        Lf[s2_f] = L2f[s2_f]; Lb[s2_b] = L2b[s2_b]; Ef_[s2_f] = E2f[s2_f]; Eb_[s2_b] = E2b[s2_b]
        rs = np.maximum(rs, rs2)
        ok_f, ok_b = s1_f | s2_f, s1_b | s2_b
        S.set_face_fill(Lf, Lb, rs, ok=(ok_f, ok_b))
        self.face_E = (Ef_, Eb_)                 # irradiance / pi on the filled sides
        self.face_fill_info = {'faces_front': int(ok_f.sum()), 'faces_back': int(ok_b.sum()), 'seconds': time.time() - t0,
                               'sheet_sides': int(s1_f.sum() + s1_b.sum()),
                               'median_rel_sd': float(np.median(rs[ok_f | ok_b])) if (ok_f | ok_b).any() else None,
                               'albedo': 'material fit' if albedo is not None else 'photo / irradiance samples per region'}
        self.invalidate()

    def _fill_gather(self, faces_f, faces_b, alb_f, sd_f, w, n_gather, n_direct, seed):
        """one gather of the face fill on both sides (radiance, relative sd, irradiance)"""
        S = self.S
        nF = len(S.F)
        Lf = np.zeros((nF, 3), np.float32); Lb = np.zeros((nF, 3), np.float32); rs = np.zeros(nF, np.float32)
        Ef_ = np.zeros((nF, 3), np.float32); Eb_ = np.zeros((nF, 3), np.float32)
        for sgn_, faces, Lout, Eout in ((1.0, faces_f, Lf, Ef_), (-1.0, faces_b, Lb, Eb_)):
            if not len(faces):
                continue
            P = (S.V[S.F[faces]].mean(1)).astype(np.float32)
            Pt = torch.as_tensor(P, device=DEV); N_ = torch.as_tensor(S.Nf[faces].astype(np.float32), device=DEV) * sgn_
            Pq = Pt + N_ * S.offset_t(Pt)
            keys = torch.as_tensor(faces, device=DEV)
            Eg, fr = S.gather_pts(Pq, N_, n=n_gather, seed=seed + (0 if sgn_ > 0 else 1), emit_objs=self.emit_objs(), keys=keys)
            var = S.last_var.clone()
            Eq = Eg + fr[:, :1] * w
            if self.lights:            # every light's shared numbers once per block (core4.direct_lights_pts; same sums, same order)
                Xl = [torch.as_tensor(L['x'], dtype=torch.float32, device=DEV) for L in self.lights]

                def take(l, a, b, e_b, var_b, et_b):
                    Eq[a:b] = Eq[a:b] + e_b[:, None] * Xl[l]
                S.direct_lights_pts(self.lights, Pq, N_, take, n=n_direct, seed=seed + 2, keys=keys)
            mc = (var.sqrt() / Eq.mean(1).clamp(min=1e-9)).cpu().numpy()
            A = torch.as_tensor(alb_f[faces], dtype=torch.float32, device=DEV)
            Lout[faces] = (A * Eq).cpu().numpy(); Eout[faces] = Eq.cpu().numpy()
            rs[faces] = np.maximum(rs[faces], np.sqrt(sd_f[faces] ** 2 + mc ** 2))
        return Lf, Lb, rs, Ef_, Eb_

    def gather(self, rows_t):
        self.refresh()
        miss = rows_t[~self.g_ok[rows_t]]
        if len(miss):
            E, fr = self.S.gather_t(miss.cpu().numpy(), n=self.ng, seed=self.seed, emit_objs=self.emit_objs())
            self.gm[miss] = E; self.gfr[miss] = fr; self.gsd[miss] = self.S.last_sd; self.g_ok[miss] = True
            self.gtr[miss] = self.S.last_trans; self.gcl[miss] = self.S.last_clip
            tp = getattr(self.S, 'last_trans_parts', None)
            if tp is not None:
                base = 0 if self.tp is None else len(self.tp)
                self.tp = tp.clone() if self.tp is None else torch.cat([self.tp, tp], 0)
                self.tp_slot[miss] = base + torch.arange(len(miss), device=DEV)
        return self.gm[rows_t], self.gfr[rows_t]

    def tparts(self, rows_t):
        """the gather's per-texel parts of the translucent correction (k, nc, 8 + nl), or None"""
        self.gather(rows_t)
        if self.tp is None:
            return None
        return self.tp[self.tp_slot[rows_t]]

    def tau_t(self, tau=None):
        """tau_s (nc,3) in S.translucent_objects order from {name: (3,)}; None when no sheet has one"""
        tau = self.tau_s if tau is None else tau
        objs = list(getattr(self.S, 'translucent_objects', []) or [])
        if not objs or not tau or getattr(self.S, 'trans_ctx', None) is None:
            return None
        return torch.as_tensor(np.array([np.asarray(tau.get(o, [0.0, 0.0, 0.0]), float) for o in objs]).reshape(-1, 3),
                               dtype=torch.float32, device=DEV)

    def unitT(self, L, rows_t, cache=True):
        """light L at unit strength through exactly one translucent sheet (k, nc) before tau_s (STEP19 B), or None when
        no shadow ray of a probe of the scene's texels passes only through sheets (measured, cached per light)"""
        S = self.S
        if getattr(S, 'translucent_obj_t', None) is None or L['type'] == 'emitter':
            return None
        sfx = json.dumps(list(S.translucent_objects))
        k = lkey(L) + sfx
        if k not in self.eT:
            if len(self.eT) > 24:
                make_room(self.eT, 24, {lkey(L_) + sfx for L_ in self.lights})
            rng = np.random.default_rng(3)
            probe = np.sort(rng.choice(S.nobs, min(S.nobs, 4096), replace=False))
            S.direct_t(L, probe, n=16, seed=self.seed + 5, through=True)
            if float(S.last_through.abs().sum()) == 0:
                self.eT[k] = (None, None)
            else:
                nc = len(S.translucent_objects)
                self.eT[k] = (torch.zeros((S.nobs, nc), device=DEV), torch.zeros(S.nobs, dtype=torch.bool, device=DEV))
        v, ok = self.eT[k]
        if v is None:
            return None
        if not cache:
            S.direct_t(L, rows_t.cpu().numpy(), n=self.nd, seed=self.seed + 1, through=True)
            return S.last_through
        miss = rows_t[~ok[rows_t]]
        if len(miss):
            S.direct_t(L, miss.cpu().numpy(), n=self.nd, seed=self.seed + 1, through=True)
            v[miss] = S.last_through; ok[miss] = True
        return v[rows_t]

    def measured_parts(self, rows_t):
        """(measured light, its part from translucent surfaces, its part from clipped texels) at rows, E / pi"""
        self.gather(rows_t)
        return self.gm[rows_t], self.gtr[rows_t], self.gcl[rows_t]

    def E_sd(self, rows_t):
        """uncertainty of E / pi at rows from the measured incident light (unseen texels borrowed over a distance,
        unobserved faces); the explicit lights' sampling noise is small and not included"""
        self.gather(rows_t)
        return self.gsd[rows_t]

    def unit(self, L, rows_t, cache=True):
        if not cache:
            return self.S.direct_t(L, rows_t.cpu().numpy(), n=self.nd, seed=self.seed + 1)
        k = lkey(L)
        if k not in self.e:
            if len(self.e) > 48:      # keep GPU memory bounded (results of lights no longer in the model)
                make_room(self.e, 48, {lkey(L_) for L_ in self.lights})
            self.e[k] = (torch.zeros(self.S.nobs, device=DEV), torch.zeros(self.S.nobs, dtype=torch.bool, device=DEV))
        v, ok = self.e[k]
        miss = rows_t[~ok[rows_t]]
        if len(miss):
            v[miss] = self.S.direct_t(L, miss.cpu().numpy(), n=self.nd, seed=self.seed + 1); ok[miss] = True
        return v[rows_t]

    def E(self, rows_t, override=None, world=None, tau=None):
        """E / pi (k,3) at rows; override = {light name: (light dict, unit pattern on rows[, units through the sheets])}
        for trial values. tau: {object: tau_s (3,)} of the translucent sheets (default: the model's, from the last
        light fit); with it, a ray that meets a sheet takes what the sheet sends along that ray (STEP19 B, trans4):
        its photo minus tau_s x the cameras' average behind it, plus tau_s x what is behind along the ray (the
        explicit lights through the sheet sampled on the lights)."""
        g, fr = self.gather(rows_t)
        wv = self.world if world is None else world
        E = g + fr[:, :1] * torch.as_tensor(wv, dtype=torch.float32, device=DEV)
        tt = self.tau_t(tau)
        xs = {}
        for L in self.lights:
            eT = None
            if override and L['name'] in override:
                ov = override[L['name']]
                Lo, e = ov[0], ov[1]
                eT = ov[2] if len(ov) > 2 else (self.unitT(Lo, rows_t, cache=False) if tt is not None else None)
            else:
                Lo, e = L, self.unit(L, rows_t)
                if tt is not None:
                    eT = self.unitT(L, rows_t)
            x = torch.as_tensor(Lo['x'], dtype=torch.float32, device=DEV)
            E = E + e[:, None] * x
            if tt is not None and eT is not None:
                E = E + (eT @ tt) * x
            xs[L['name']] = x
        if tt is not None:
            parts = self.tparts(rows_t)
            if parts is not None:
                X = torch.stack([xs.get(nm, torch.zeros(3, device=DEV)) for nm in self.ctx_names]) if self.ctx_names else torch.zeros((0, 3), device=DEV)
                E = E + trans4_correction(parts, tt, X, wv)
        return E

    def prefetch_units(self, lights, rows_t):
        """unit() and unitT() of these lights at rows_t in one pass: core4.direct_lights_t with the samples, seed and
        numbers unit / unitT use (the numbers every light shares made once per block), into the same caches (STEP26
        notes 2026-11-20 item C). Rows a light already has keep their value."""
        S = self.S
        if not len(lights) or not len(rows_t):
            return
        has_T = getattr(S, 'translucent_obj_t', None) is not None
        sfx = json.dumps(list(S.translucent_objects)) if has_T else ''
        ent = []
        for L in lights:
            k = lkey(L)
            if k not in self.e:
                if len(self.e) > 48:
                    make_room(self.e, 48, {lkey(L_) for L_ in self.lights})
                self.e[k] = (torch.zeros(S.nobs, device=DEV), torch.zeros(S.nobs, dtype=torch.bool, device=DEV))
            tT = None
            if has_T and L['type'] != 'emitter':
                self.unitT(L, rows_t[:0])               # its probe and cache entry, as unitT makes them (no rows yet)
                vT, okT = self.eT[k + sfx]
                tT = None if vT is None else (vT, okT)
            ent.append((L, self.e[k], tT))
        miss = torch.zeros(len(rows_t), dtype=torch.bool, device=DEV)
        for L, (v, ok), tT in ent:
            miss |= ~ok[rows_t]
            if tT is not None:
                miss |= ~tT[1][rows_t]
        rr = rows_t[miss]
        if not len(rr):
            return

        def take(l, a, b, E_, VAR_, ET_):
            r_ = rr[a:b]
            v, ok = ent[l][1]
            m_ = ~ok[r_]
            v[r_[m_]] = E_[m_]; ok[r_] = True
            if ET_ is not None:
                vT, okT = ent[l][2]
                mT = ~okT[r_]
                vT[r_[mT]] = ET_[mT]; okT[r_] = True
        S.direct_lights_t([q[0] for q in ent], rr.cpu().numpy(), take, n=self.nd, seed=self.seed + 1,
                          through=[q[2] is not None for q in ent])

    def E_cached(self, rows_t, cache, override, world=None, tau=None):
        """E with every light in override (name: (light, unit pattern on rows, units through the sheets)) and the
        parts that do not depend on the lights' strengths (the gathered light, the sheets' correction parts) read once
        into cache, a dict the caller keeps while the lights' geometry and the rows stay as they are (one light fit,
        fitlights4; STEP26 notes 2026-11-20 item C1). The same sums in the same order as E; the strengths copied to the
        card once (each light's own copy was a wait for the card)."""
        if 'g' not in cache:
            cache['g'], cache['fr'] = self.gather(rows_t)
        g, fr = cache['g'], cache['fr']
        wv = self.world if world is None else world
        E = g + fr[:, :1] * torch.as_tensor(wv, dtype=torch.float32, device=DEV)
        tt = self.tau_t(tau)
        Xa = torch.as_tensor(np.array([override[L['name']][0]['x'] for L in self.lights], float).reshape(-1, 3),
                             dtype=torch.float32, device=DEV)
        xs = {}
        for i, L in enumerate(self.lights):
            ov = override[L['name']]
            e, eT = ov[1], ov[2]
            x = Xa[i]
            E = E + e[:, None] * x
            if tt is not None and eT is not None:
                E = E + (eT @ tt) * x
            xs[L['name']] = x
        if tt is not None:
            if 'parts' not in cache:
                cache['parts'] = self.tparts(rows_t)
            parts = cache['parts']
            if parts is not None:
                X = torch.stack([xs.get(nm, torch.zeros(3, device=DEV)) for nm in self.ctx_names]) if self.ctx_names else torch.zeros((0, 3), device=DEV)
                E = E + trans4_correction(parts, tt, X, wv)
        return E


def domain_error(L, diag=None):
    """a light's values against the domain the light fit works in (the test fit_lights applies to every trial step,
    here with the reason): None, or what is outside. diag: the scene's size (a light's sizes are not larger); None:
    not checked. A light outside it cannot be fitted: every step from it is refused."""
    fin = lambda v: bool(np.all(np.isfinite(np.atleast_1d(np.asarray(v, float)))))
    if 'x' in L and not (fin(L['x']) and np.all(np.asarray(L['x'], float) >= 0)):
        return 'x (the strength) must be finite and not negative: %s' % (L['x'],)
    for q in ('location', 'direction', 'xaxis', 'axis'):
        if q in L and not fin(L[q]):
            return '%s is not finite: %s' % (q, L[q])
    if 'size' in L:
        sz = np.atleast_1d(np.asarray(L['size'], float))
        if not (fin(sz) and np.all(sz > 0) and (diag is None or np.all(sz <= diag))):
            return 'size must be above 0%s: %s' % ('' if diag is None else ' and not larger than the scene (%.3g m)' % diag, L['size'])
    for q in ('radius', 'length'):
        if q in L and not (fin(L[q]) and 0 <= L[q] and (diag is None or L[q] <= diag)):
            return '%s must be 0 or more%s: %s' % (q, '' if diag is None else ' and not larger than the scene (%.3g m)' % diag, L[q])
    for q in ('angle', 'spot_size'):
        if q in L and not (fin(L[q]) and 0 < L[q] <= math.pi):
            return '%s is an angle in radians, above 0 and at most pi (3.14159...): %s' % (q, L[q])
    if 'spot_blend' in L and not (fin(L['spot_blend']) and 0 <= L['spot_blend'] <= 1):
        return 'spot_blend must be between 0 and 1: %s' % (L['spot_blend'],)
    return None


def trans4_correction(parts, tt, X, wv):
    import trans4
    return trans4.correction(parts, tt, X, wv)


# ---------------------------------------------------------------------------- parameters
class Params:
    """free parameters as a vector: [(light name, param)], param in 'x' (RGB strength, log), 'location', 'direction',
    'size' (log, both sides), 'angle' (log), 'spot_size' (log), 'spot_blend' (logit), 'radius' (log), 'length' (log),
    'axis'; ('world', 'x') is the world strength (log)"""

    def __init__(self, model, free, rows_t):
        self.m = model; self.free = free; self.idx = []; self.h = []; self.dist = {}
        C = torch.as_tensor(model.S.texel_centres(rows_t.cpu().numpy()[:: max(1, len(rows_t) // 20000)]), dtype=torch.float32, device=DEV)
        for nm, p in free:
            if nm == 'world':
                self.idx.append((nm, p, 3)); self.h += [0.02] * 3; continue
            L = model.light(nm)
            dist = float((C - torch.as_tensor(L['location'], dtype=torch.float32, device=DEV)).norm(dim=1).median()) if 'location' in L else 1.0
            self.dist[nm] = dist      # typical distance from the light to the region: sets position steps and a start radius
            k = {'x': 3, 'location': 3, 'direction': 2, 'axis': 2, 'size': 2 if L['type'] == 'area' else 1}.get(p, 1)
            self.idx.append((nm, p, k))
            self.h += {'x': [0.02] * 3, 'location': [2e-3 * dist] * 3, 'direction': [2e-3] * 2, 'axis': [2e-3] * 2}.get(p, [0.03] * k)
        self.h = np.array(self.h)
        self.n = len(self.h)

    def apply(self, delta):
        """light dicts (and world) for a parameter change delta (vector), relative to the model's current values"""
        out = {}; world = self.m.world.copy(); o = 0
        for nm, p, k in self.idx:
            d = delta[o:o + k]; o += k
            if nm == 'world':
                world = world * np.exp(d); continue
            L = out[nm] if nm in out else (_clean(self.m.light(nm)) if any(pp in GEOM for n2, pp in self.free if n2 == nm)
                                            else dict(self.m.light(nm)))
            if p == 'x':
                L['x'] = list(np.maximum(np.asarray(L['x'], float), 1e-9) * np.exp(d))
            elif p == 'location':
                L['location'] = list(np.asarray(L['location'], float) + d)
            elif p in ('direction', 'axis'):
                L[p] = _rot(L[p], d[0], d[1])
            elif p == 'size':
                sz = np.asarray(L['size'] if hasattr(L['size'], '__len__') else [L['size'], L['size']], float)
                L['size'] = list(sz * np.exp(d if len(d) == 2 else [d[0], d[0]]))
            elif p == 'spot_blend':
                b = min(max(float(L.get('spot_blend', 0.15)), 1e-4), 1 - 1e-4)
                L['spot_blend'] = 1 / (1 + math.exp(-(math.log(b / (1 - b)) + d[0])))
            else:   # angle, spot_size, radius, length: log
                base = {'angle': 0.00918, 'spot_size': math.radians(45), 'radius': 0.0, 'length': 1.0}[p]
                v0 = float(L.get(p, base))
                if p == 'radius' and v0 <= 0:
                    v0 = 1e-3 * self.dist.get(nm, 1.0)     # a point light freed in radius starts just above zero
                L[p] = v0 * math.exp(d[0])
            out[nm] = L
        return out, world
