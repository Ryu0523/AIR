"""Step 2 of STEP12_WORKFLOW.md: the lights alone, from evidence that holds without any material value.

  A  same-material groups (the agent's statements: "these surfaces are one matte material", plain paint or a
     stationary texture such as wood or cloth). Within a group, log photo - log E is one constant: the albedo. It is
     eliminated (each group's weighted mean is removed), never estimated as a value or used elsewhere. What is left is
     the pattern of the light: shadows, light pools, fall-off. E contains the measured incident light in photo units,
     so the strengths come out absolute.
  C  albedo <= 1: log photo - log E <= 0, one-sided, on the same texels.
  (B, direct views of emitters, is not in yet.)

Weights per texel: noise of the fused photo + uncertainty of E (measured light borrowed over a distance or unknown)
+ the group's texture spread (robust, re-estimated from the group's own residuals at every iteration; strong texture
makes a group weak evidence, never biased). Huber loss (standard constant). A clipped texel is a lower bound.
Glossy, translucent and patterned surfaces (posters, paintings, gradients) are not given to this step.

Every parameter comes with two errors (STEP14 3.1): the noise error (sandwich, clustered over 3D cells) and the spread
over the groups (how far it moves without each group, linearised): the second shows how much the parameter rests on
single "one material" judgements. Which parameters to free is the agent's choice (STEP14 3.2: first strengths,
colours and the sun; the geometry of soft lights is left where the agent put it).
"""
import math, time, copy
import numpy as np
import torch

import adjust4

DEV = 'cuda'


def gsum(n, idx, v):
    """the sums of v's rows by group (n groups, idx the group of each row), accumulated in double precision and returned
    in v's own. A GPU adds the rows in an order that differs from call to call; in single precision that shows in the
    7th digit of every sum, and the Jacobian's differences (two evaluations 4% apart) turn it into derivatives that
    are not there: a strength no evidence sees (hz_demo2: the world, behind a light in the window opening) got a
    curvature of 1e-6 of the largest, counted as seen, and moved by e^70 a step. In double the order shows in the 16th
    digit and is gone after the cast (STEP26 section 44 item 18)."""
    return torch.zeros((n,) + tuple(v.shape[1:]), dtype=torch.float64, device=v.device).index_add_(0, idx, v.double()).to(v.dtype)


def _hr(u):
    a = u.abs()
    return torch.where(a <= 1.345, 0.5 * u * u, 1.345 * a - 0.5 * 1.345 ** 2)


def _hw(u):
    return torch.where(u.abs() <= 1.345, torch.ones_like(u), 1.345 / u.abs().clamp(min=1e-12))


def sample_groups(S, groups, max_per_group=30000, seed=0):
    """groups: {name: rows}. Returns rows, group index per row, names (texels with no usable photo dropped)."""
    rng = np.random.default_rng(seed)
    ok = ((np.isfinite(S.fvar).all(1) & (S.fL > 0).all(1)) | S.cens)
    R, G, names = [], [], []
    for gi, (nm, rows) in enumerate(groups.items()):
        rows = np.asarray(rows); rows = rows[ok[rows]]
        if len(rows) > max_per_group:
            rows = np.sort(rng.choice(rows, max_per_group, replace=False))
        if len(rows) < 50:
            continue
        R.append(rows); G.append(np.full(len(rows), len(names))); names.append(nm)
    return np.concatenate(R), np.concatenate(G), names


def blocked_near(model, L, n=4096, seed=0):
    """share of a light's emitted light (cosine-weighted for area lights) that hits the scene's geometry before it
    has gone 1% and 10% of its typical distance to the evidence texels (STEP14: a light placed inside its fixture is
    partly blocked by the fixture's own geometry; the fit then trades its height, size and strength). Measured only;
    None for the sun, the world and emitters."""
    import lights4
    S = model.S
    if L['type'] not in ('area', 'point', 'spot', 'tube'):
        return None
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = torch.rand((n, 4), generator=g, device=DEV)
    c = torch.as_tensor(L['location'], dtype=torch.float32, device=DEV)
    if L['type'] == 'area':
        x, y, z = lights4.frame(L['direction'], L.get('xaxis'))
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        P = c + (u[:, :1] - 0.5) * float(sz[0]) * x + (u[:, 1:2] - 0.5) * float(sz[1]) * y
        r = torch.sqrt(u[:, 2:3]); ph = 2 * math.pi * u[:, 3:4]
        D = r * torch.cos(ph) * x + r * torch.sin(ph) * y + torch.sqrt((1 - u[:, 2:3]).clamp(min=0)) * z
        O = P + 1e-4 * z
    else:
        ct = 2 * u[:, 2:3] - 1; st = torch.sqrt((1 - ct * ct).clamp(min=0)); ph = 2 * math.pi * u[:, 3:4]
        D = torch.cat([st * torch.cos(ph), st * torch.sin(ph), ct], 1)
        if L['type'] == 'spot':
            ax = torch.as_tensor(L['direction'], dtype=torch.float32, device=DEV); ax = ax / ax.norm()
            D = D[(D @ ax) > math.cos(0.5 * float(L.get('spot_size', math.radians(45))))]
        O = c[None] + 1e-4 * D
    t = S.cast_t(O, D)[0].reshape(-1)
    Cn = torch.as_tensor(S.texel_centres(np.random.default_rng(seed).choice(S.nobs, min(S.nobs, 20000), replace=False)),
                         dtype=torch.float32, device=DEV)
    dist = float((Cn - c).norm(dim=1).median())
    return {'within_1pct': float((t < 0.01 * dist).float().mean()), 'within_10pct': float((t < 0.1 * dist).float().mean()),
            'distance': dist}


GEO_SWEEPS = 4          # sweeps of the direct search over the geometric parameters (work bound)
# the three channels of a strength in one step of the Jacobian (see jac in fit_lights; FIT_JAC3=0: one by one, as before,
# for the test that both give the same numbers)
JAC_BY_STRENGTH = __import__('os').environ.get('FIT_JAC3', '1') != '0'
_c = 254 / 255.0
QV = math.log(1.0 / ((_c + 0.055) / 1.055) ** 2.4) ** 2      # variance (log) of one 8-bit code step at the top: the
                                                             # finest a clipped photo can say about its own bound


def lamp_radiance(L):
    """radiance (RGB, photo units) of a light seen directly, from its strength and size (lights4 conventions); None for
    a light with no surface (point / spot of radius 0, sun, world)"""
    t = L['type']; x = np.asarray(L['x'], float)
    if t == 'area':
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        A = float(sz[0]) * float(sz[1]) * (math.pi / 4 if L.get('shape', 'rect') == 'disk' else 1.0)
        return x / (math.pi * max(A, 1e-12))
    if t == 'tube':
        return x / (math.pi * max(2 * math.pi * float(L['radius']) * float(L['length']), 1e-12))
    if t in ('point', 'spot') and float(L.get('radius', 0.0)) > 0:
        return x / (math.pi * 4 * math.pi * float(L['radius']) ** 2)
    if t == 'emitter':
        return x
    return None


def _area_of(L):
    """emitting area of a light with a surface (for ties of the same radiance); None for lights with no surface"""
    t = L['type']
    if t == 'area':
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        return float(sz[0]) * float(sz[1]) * (math.pi / 4 if L.get('shape', 'rect') == 'disk' else 1.0)
    if t == 'tube':
        return 2 * math.pi * float(L['radius']) * float(L['length'])
    if t in ('point', 'spot') and float(L.get('radius', 0.0)) > 0:
        return 4 * math.pi * float(L['radius']) ** 2
    return None


def _lsq_box(A, b, yy, on_bound=False, force_zero=None):
    """min_beta yy - 2 beta.b + beta' A beta for 3 unknowns with beta >= 0 and sum(beta) <= 1 (exact: every face of the
    feasible set is tried). on_bound: sum(beta) = 1. force_zero (..., 3) bool: unknowns held at 0. A (..., 3, 3),
    b (..., 3) numpy; returns beta (..., 3)"""
    import itertools
    sh = A.shape[:-2]
    A2 = A.reshape(-1, 3, 3); b2 = b.reshape(-1, 3)
    out = np.zeros((len(A2), 3)); best = np.full(len(A2), np.inf)
    fz = None if force_zero is None else np.asarray(force_zero, bool).reshape(-1, 3)
    for zero in itertools.product((False, True), repeat=3):
        for on_sum in ((True,) if on_bound else (False, True)):
            free = [i for i in range(3) if not zero[i]]
            if on_bound and not free:
                continue
            if not free:
                cand = np.zeros((len(A2), 3))
            else:
                k = len(free)
                n = k + (1 if on_sum else 0)
                M = np.zeros((len(A2), n, n)); r = np.zeros((len(A2), n))
                M[:, :k, :k] = A2[:, free][:, :, free] + 1e-12 * np.eye(k)
                r[:, :k] = b2[:, free]
                if on_sum:
                    M[:, :k, k] = 1; M[:, k, :k] = 1; r[:, k] = 1
                try:
                    sol = np.linalg.solve(M, r[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    continue
                cand = np.zeros((len(A2), 3)); cand[:, free] = sol[:, :k]
            ok = (cand >= -1e-9).all(1) & (cand.sum(1) <= 1 + 1e-9)
            if fz is not None:
                ok &= ((cand == 0) | ~fz).all(1)
            f = -2 * (cand * b2).sum(1) + np.einsum('ni,nij,nj->n', cand, A2, cand)
            upd = ok & (f < best)
            out[upd] = np.clip(cand[upd], 0, 1); best[upd] = f[upd]
    return out.reshape(*sh, 3)


def fit_lights(model, free, groups, bounds=True, iters=15, max_per_group=30000, cell_scale=64, quiet=False, apply=True,
               lamp_views=None, translucent=None, ties=None, n_trans=64, compare=None, profile=True,
               max_per_sheet=400_000, compare_detail=False):
    """free: [(light name, param)] as in adjust4.Params. groups: {name: texel rows} (same-material matte groups).
    lamp_views: {light name: texel rows the agent pointed at as that lamp itself} (STEP15 section 4).
    translucent: {object name: texel rows} of the objects the agent marked as letting light through (STEP18 section 一,
    evidence T): their photos are a E_front / pi + tau_s L_behind + tau_d E_back / pi with (a, tau_s, tau_d) of each
    object eliminated (a, tau >= 0, a + tau_s + tau_d = 1), so a light the agent put behind a curtain is seen through
    it. A sheet absorbs nothing (lptk6, STEP25): the photos fix tau x the strength of the light behind and a, not the
    split (the strength times k with the taus over k gives the same photos, the face fill of the sheet's window side
    scaling along), so with a + tau_s + tau_d <= 1 the strength had only a lower bound and the fit drifted on the
    flat valley above it (bedroom: 42-678 by the start and the face fill's lag). Equality takes the least light that
    explains the photos (bedroom GT: 0.531 + 0.469 = 1). ties: {light b: light a}: b's strength follows a's (the same radiance for lights with a surface, else the same
    power): the agent's judgement that two lights are the same kind (two windows onto the same daylight).
    Returns a report: F of each evidence kind before / after, the parameters with errors, the directions the
    evidence does not fix, and for every parameter how much of its precision comes from each evidence kind.
    STEP19 D:
    - 'score_fixed': F of each evidence kind at the start and at the end with the residual scales held at their
      start values and the same observations: comparable between the start and the end of this fit (the reported F
      re-estimates the scales every iteration and is not);
    - compare=[(lights, world), ...]: no fit; F of each evidence kind for each light state on the same evidence with
      the scales of the first state (one ruler for all), returned as rep['compare'];
    - 'constraints': the values set by a bound rather than by the photos (a sheet's a, tau_s, tau_d at 0 or their sum
      at 1; a strength at 0);
    - 'profile': for every free strength, F of each evidence kind with that light's strength scaled by 0.5 .. 2 (the
      other parameters held, every sheet's (a, tau_s, tau_d) solved again at each point): which evidence bounds it
      from which side."""
    S = model.S; t0 = time.time()
    keep = ([dict(L) for L in model.lights], model.world.copy())
    if compare is not None:            # the scales and the evidence of the first state are the ruler for all
        model.lights = [dict(L) for L in compare[0][0]]; model.world = np.asarray(compare[0][1], float)
    ref_lights = {L['name']: dict(L) for L in model.lights}     # where the lights are at the start (view_lights)
    rows, gidx, gnames = sample_groups(S, groups, max_per_group) if groups else (np.zeros(0, np.int64), np.zeros(0, np.int64), [])
    ng = len(gnames)
    rt = torch.as_tensor(rows, device=DEV)
    g_t = torch.as_tensor(gidx, device=DEV)
    cens = torch.as_tensor(S.cens[rows], device=DEV)[:, None]
    Lph = np.where(S.cens[rows][:, None], S.cbound[rows], S.fL[rows])
    ell = torch.log(torch.as_tensor(Lph, dtype=torch.float32, device=DEV).reshape(-1, 3).clamp(min=1e-6))
    pv = torch.as_tensor(np.where(S.cens[rows][:, None], 0, S.fvar[rows]).reshape(-1, 3), dtype=torch.float32, device=DEV)
    if len(rows):
        model.prefetch_units(model.lights, rt)       # every light's unit patterns here in one pass (item C)
        E0 = model.E(rt)
        ev = (model.E_sd(rt) / E0.clamp(min=1e-9)) ** 2                     # relative variance of E (measured light)
        ev = torch.where(torch.isfinite(ev), ev, torch.full_like(ev, 1e6))
    else:
        ev = torch.zeros((0, 3), device=DEV)
    base_v = pv + ev
    # clusters for error bars: 3D cells of cell_scale texels within a group
    def cells_of(rr, gg):
        if not len(rr):
            return np.zeros(0, np.int64)
        C = S.texel_centres(rr)
        cs = cell_scale * float(np.median(S.cell[rr]))
        cell = np.floor(C / cs).astype(np.int64)
        key = gg.astype(np.int64) * 2_000_003 + ((cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791))
        return np.unique(key, return_inverse=True)[1]
    cid = cells_of(rows, gidx)
    cid_t = torch.as_tensor(cid, device=DEV); ncl = int(cid.max()) + 1 if len(cid) else 0
    rP = rt if len(rows) else torch.as_tensor(np.unique(np.concatenate([np.asarray(r) for r in (translucent or {}).values()])), device=DEV)
    P = adjust4.Params(model, free, rP)
    if P.n == 0:
        raise ValueError('fit_lights: nothing is free')
    ties = {b: a for b, a in (ties or {}).items() if b != a}
    geo_free = {nm for nm, p in free if p in adjust4.GEOM}
    trial = {}

    def apply_d(delta):
        """the lights for a parameter change, ties applied (b follows a: the same radiance, or power)"""
        over, world = P.apply(delta)
        for b, a in ties.items():
            La = over.get(a, model.light(a)); Lb = dict(over.get(b, model.light(b)))
            Aa, Ab = _area_of(La), _area_of(Lb)
            f = (Ab / Aa) if (Aa and Ab) else 1.0
            Lb['x'] = list(np.asarray(La['x'], float) * f)
            over[b] = Lb
        return over, world
    # direct views of the lights (STEP15 section 4): texels the agent pointed at as a lamp itself. The model's radiance
    # of that light as seen there (lamp_radiance) against the photo: equal where unclipped, at least the clip value
    # where clipped. Each lamp's patch is one more evidence source in the dependence report. Only used as radiance:
    # the patch's extent never sets the light's position or size.
    bnames, rB_l, jB_l = [], [], []
    rng_b = np.random.default_rng(1)
    for nm, r in (lamp_views or {}).items():
        r = np.asarray(r)
        if not len(r) or not any(L['name'] == nm for L in model.lights) or lamp_radiance(model.light(nm)) is None:
            continue
        r = r[S.cens[r] | (np.isfinite(S.fvar[r]).all(1) & (S.fL[r] > 0).all(1))]
        if len(r) > max_per_group:
            r = np.sort(rng_b.choice(r, max_per_group, replace=False))
        if len(r):
            rB_l.append(r); jB_l.append(np.full(len(r), len(bnames))); bnames.append(nm)
    nB = len(bnames)
    rB = np.concatenate(rB_l) if nB else np.zeros(0, np.int64)
    jB_t = torch.as_tensor(np.concatenate(jB_l) if nB else np.zeros(0, np.int64), device=DEV)
    censB = torch.as_tensor(S.cens[rB], device=DEV)[:, None]
    ellB = torch.log(torch.as_tensor(np.where(S.cens[rB][:, None], S.cbound[rB], S.fL[rB]).reshape(-1, 3),
                                     dtype=torch.float32, device=DEV).clamp(min=1e-6))
    pvB = torch.as_tensor(np.where(S.cens[rB][:, None], 0, S.fvar[rB]).reshape(-1, 3), dtype=torch.float32, device=DEV) + QV

    def logLB(delta, drop=None):
        over, _ = apply_d(delta)
        out = [np.zeros(3) if drop == nm else lamp_radiance(over.get(nm, model.light(nm))) for nm in bnames]
        return torch.as_tensor(np.log(np.maximum(np.array(out).reshape(-1, 3), 1e-9)), dtype=torch.float32, device=DEV)

    # ---- evidence T (STEP18): the photos of translucent objects, with the lights behind them seen through
    tnames = []
    nT = 0
    if translucent:
        import gloss4, lights4
        rng_t = np.random.default_rng(2)
        TR, TO = [], []
        for nm, r in translucent.items():
            r = np.asarray(r)
            r = r[S.cens[r] | (np.isfinite(S.fvar[r]).all(1) & (S.fL[r] > 0).all(1))]
            # every texel of a sheet when only strengths are free (its own photos are its whole evidence, and the
            # patches behind it need several sheet texels each); a sample while a light's geometry moves (work: the
            # light's patterns on the sheet are traced again at every step; the session then fits the strengths once
            # more on all texels)
            cap = max_per_group if geo_free else max_per_sheet
            if len(r) > cap:
                r = np.sort(rng_t.choice(r, cap, replace=False))
            if len(r) < 50:
                continue
            TR.append(r); TO.append(np.full(len(r), len(tnames))); tnames.append(nm)
    nTo = len(tnames)
    if nTo:
        import trans4
        rT = np.concatenate(TR); oT = np.concatenate(TO)
        model.refresh()
        SO = trans4.SheetObs(S, rT, owner=oT)     # its rows are rT (no sampling); readings behind as in the room (STEP19)
        GT_ = SO.G
        rtT = SO.rows_t
        objT_t = torch.as_tensor(oT, device=DEV)                       # per texel
        tT = SO.t                                                      # per observation: texel index
        obj_o = objT_t[tT]
        YT = SO.Y; satT = SO.sat
        # back irradiance: measured (gather on the back side) and per light (shadow rays toward the light)
        Nb = -GT_.N
        Eb_m, frb = S.gather_pts(GT_.P, Nb, n=n_trans * 2, seed=17, emit_objs=model.emit_objs(), keys=rtT)
        Eb_esc = frb[:, 0]
        model.prefetch_units(model.lights, rtT)      # every light's unit patterns on the sheets in one pass (item C)
        # each light's back light on the sheets: kept on the model per light geometry and sheet rows, across fits (the
        # same shadow rays every time); the lights missing made in one pass (core4.direct_lights_pts)
        import hashlib
        ukey = (hashlib.md5(np.ascontiguousarray(rT, np.int64).tobytes()).hexdigest(), n_trans)
        unitB = model.__dict__.setdefault('_unit_back', {})
        if unitB.get('_key') != ukey:
            unitB.clear(); unitB['_key'] = ukey
        miss_B = [L for L in model.lights if L['type'] != 'emitter' and adjust4.lkey(L) not in unitB]
        if miss_B:
            got = {}

            def takeB(l, a, b, e_, v_, et_):
                got.setdefault(l, []).append(e_)
            S.direct_lights_pts(miss_B, GT_.P, Nb, takeB, n=n_trans, seed=19, keys=rtT)
            for l, L in enumerate(miss_B):
                unitB[adjust4.lkey(L)] = torch.cat(got[l]) if got.get(l) else torch.zeros(len(rtT), device=DEV)
            if len(unitB) > 4 * len(model.lights) + 8:          # room: the entries of lights no longer in the model go
                now_ = {adjust4.lkey(L) for L in model.lights}
                for k_ in [k_ for k_ in unitB if k_ != '_key' and k_ not in now_]:
                    unitB.pop(k_)

        def unit_back(L, fresh):
            k = adjust4.lkey(L)
            if fresh or k not in unitB:
                v = S.direct_pts(L, GT_.P, Nb, n=n_trans, seed=19, keys=rtT)
                if fresh:
                    return v
                unitB[k] = v
            return unitB[k]
        cT = cells_of(GT_.rows, oT)
        cidT_t = torch.as_tensor(cT, device=DEV) + ncl + nB
        nclT = int(cT.max()) + 1
        nT = int(len(SO.D))
        cT_o = torch.as_tensor(cT, device=DEV)[tT]                     # per observation, within the sheets
    # tau_s of each sheet used in the front irradiance of the sheets and in the weight of their readings behind: held
    # within an iteration (updated with the scales in tau_of), from the model's last fit at the start
    tauT = {nm: np.asarray(model.tau_s.get(nm, [0.0, 0.0, 0.0]), float) for nm in tnames}

    def view_lights(lts):
        """the lights as the sheets' evidence takes them: where they were when this fit began, with the radiance of
        the trial strengths. A view of a light measures its radiance, and its outline is not fitted to its image (the
        lamp patches likewise count only as radiance), so the sheets' evidence fixes strengths and the sheets' own
        values, never a light's place or size; those move only by the light thrown on the uniform regions.
        The light on the sheets themselves (their front and back irradiance) is held with the views: with the views
        held and that light following the trial geometry, the fit kept the views' light and took the light off the
        folds by moving both windows 0.7 m up (bedroom, STEP26 section 20).
        In a comparison of states every state is taken at the first state's geometry (one ruler): at its own, a state
        whose light covers fewer views has more free unknowns behind the sheet and would score better for covering
        less. A light the start does not have counts where it is."""
        out = []
        for Lc in lts:
            L0 = ref_lights.get(Lc['name'])
            if L0 is None or L0.get('type') != Lc.get('type'):
                out.append(Lc); continue
            A0, A1 = _area_of(L0), _area_of(Lc)
            out.append(dict(L0, x=list(np.asarray(Lc['x'], float) * ((A0 / A1) if (A0 and A1) else 1.0))))
        return out

    def design_T(delta, drop=None):
        """the sheets' design at these parameters: X (obs, 3 channels, 3 terms) = [front E / pi, radiance behind, back
        E / pi]; what is behind every view ray (trans4.SheetObs.evidence): known (a light met first, a texel a photo
        measured, the world), hid (a patch no photo measured: an unknown above its lower bound lo, eliminated by
        trans4.solve_sheets, not read from the model), meas (a measured texel); the key of the lights' geometry as the
        views take it (view_lights)"""
        over, world = apply_d(delta)
        if drop == 'world':
            world = np.zeros(3)
        lts = []
        for L in model.lights:
            Lc = over.get(L['name'], L)
            if drop == L['name']:
                Lc = dict(Lc, x=[0.0, 0.0, 0.0])
            lts.append(Lc)
        ltv = view_lights(lts)
        tr = {}
        for L in ltv:
            tr[L['name']] = (L,) + units_T(L)
        # front irradiance: the room's model (STEP19): a ray from the sheet that meets a sheet takes what that one sends
        # along it (its photo minus tau_s x the cameras' average behind it, plus tau_s x what is behind along the ray)
        Ef = model.E(rtT, tr, world, tau=tauT) if compare is not None else model.E_cached(rtT, cacheT, tr, world, tau=tauT)
        gk = geo_key_T(ltv)
        Lb, known, hid, meas, lo, _ = SO.evidence(ltv, world, key=gk)
        Eb = Eb_m + Eb_esc[:, None] * torch.as_tensor(world, dtype=torch.float32, device=DEV)
        Xv = torch.as_tensor(np.array([L['x'] for L in ltv], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
        for i, L in enumerate(ltv):
            if L['type'] == 'emitter':
                continue
            Eb = Eb + back_of(L)[:, None] * Xv[i]
        X = torch.stack([Ef[tT], Lb, Eb[tT]], -1)                      # (obs, 3 channels, 3 terms)
        return X, known, hid, meas, lo, gk

    # C1 (STEP26 notes 2026-11-20): within this fit the lights' geometry as the sheets' views take it is the start's
    # (view_lights), and the lights whose geometry is not free keep theirs: their unit patterns, their back light on the
    # sheets and the geometry key are read once. Not in a comparison of states (the lights change between states).
    fixA, fixT, fixB, keyT = {}, {}, {}, {}
    cacheA, cacheT = {}, {}

    def units_A(nm, L):
        if compare is not None:
            return model.unit(L, rt), model.unitT(L, rt)
        if nm not in fixA:
            fixA[nm] = (model.unit(L, rt), model.unitT(L, rt))
        return fixA[nm]

    def units_T(L):
        if compare is not None:
            return model.unit(L, rtT), model.unitT(L, rtT)
        nm = L['name']
        if nm not in fixT:
            fixT[nm] = (model.unit(L, rtT), model.unitT(L, rtT))
        return fixT[nm]

    def back_of(L):
        if compare is not None:
            return unit_back(L, False)
        nm = L['name']
        if nm not in fixB:
            fixB[nm] = unit_back(L, False)
        return fixB[nm]

    def geo_key_T(ltv):
        if compare is not None:
            return tuple(adjust4.lkey(L) for L in ltv)
        if 'k' not in keyT:
            keyT['k'] = tuple(adjust4.lkey(L) for L in ltv)
        return keyT['k']

    lastT = {}
    fzT = trans4.zero_terms(model, tnames) if nTo else None     # a sheet the agent says is sheer / diffusing: one transmission only
    tsM = {}

    def held_T(Lb, meas, gk):
        """the straight transmission of every sheet where its photos measure it (trans4.measured_tau: the views with a
        measured texel behind; held where its error is below its range), once per geometry of the lights (the readings
        behind do not depend on the strengths)"""
        if gk not in tsM:
            if len(tsM) > 64:
                tsM.clear()
            ts_m, ts_se, ts_n = trans4.measured_tau(YT, Lb, meas & ~satT, obj_o, nTo, cT_o, nclT)
            tsM[gk] = (trans4.held_tau(ts_m, ts_se, fzT), ts_m, ts_se, ts_n)
        return tsM[gk]

    def resid_T(delta, drop=None):
        """the sheets' residuals with (a, tau_s, tau_d) of every sheet and channel eliminated by the bounded least
        squares (a sheet absorbs nothing, see fit_lights; tau_s held where the photos measure it) and the radiance of
        every unmeasured patch behind a sheet eliminated with them above its lower bound (trans4.solve_sheets)"""
        X, known, hid, meas, lo, gk = design_T(delta, drop)
        kn = known | hid
        use = (kn & ~satT).float()[:, None].expand(-1, 3)
        wT = use * hubT[0] / scaleT[obj_o].clamp(min=1e-12) ** 2
        got = None                     # the same inputs as a solve just made: that solve (item C)
        for m_ in solve_memo:
            if m_[0] == gk and torch.equal(m_[1], X) and torch.equal(m_[2], wT) and torch.equal(m_[3], hid) and torch.equal(m_[4], lo):
                got = m_[5]
                break
        if got is None:
            got = trans4.solve_sheets(X, YT, wT, obj_o, nTo, hid, SO.grp, SO.ngrp, lo=lo, force_zero=fzT,
                                      ts_held=held_T(X[:, :, 1], meas, gk)[0])
            solve_memo.insert(0, (gk, X, wT, hid, lo, got)); del solve_memo[3:]
        beta, Xe, Ye, state = got
        bo = beta[obj_o]
        r = Ye - (Xe * bo).sum(-1)
        r = r * (kn.float()[:, None])
        # a clipped photo: at least this bright; with an unmeasured patch behind it says nothing (the patch has no
        # upper bound)
        r = torch.where(satT[:, None], torch.where(hid[:, None], torch.zeros_like(r), r.clamp(min=0)), r)
        lastT.update(Xe=Xe, w=wT, hid=hid, known=kn, state=state, gk=gk, meas=meas, X=X, lo=lo)
        return r, beta, kn
    solve_memo = []
    scaleT = torch.ones((max(nTo, 1), 3), device=DEV)
    # robust weights of the sheets' observations in their own solve (the standard Huber weights at the residual scale;
    # as trans4.fit_sheet, so the light fit and a sheet fit with the lights held give the same sheet values). Held
    # within an iteration like the scales, updated in tau_of
    hubT = [torch.ones((max(nT, 1), 3), device=DEV)]

    # the physical domain, from the scene geometry (input) and the agent's own proposals: a light stays inside the
    # box of the scene and of where the agent put the lights, its sizes are > 0 and not larger than that box. A step
    # leaving it is rejected like a step that makes the fit worse. Without this a light the evidence does not support
    # (strength driven to 0) loses all information on its position and walks out of the room.
    pts = [S.V] + [np.asarray(L['location'], float)[None] for L in model.lights if 'location' in L]
    lo, hi = np.min([q.min(0) for q in pts], 0), np.max([q.max(0) for q in pts], 0)
    diag = float(np.linalg.norm(hi - lo))

    def feasible(delta):
        over, world = apply_d(delta)
        if not (np.all(np.isfinite(world)) and np.all(world >= 0)):
            return False
        for L in over.values():
            if not np.all(np.isfinite(L['x'])):
                return False
            if 'location' in L:
                q = np.asarray(L['location'], float)
                if not (np.all(np.isfinite(q)) and np.all(q >= lo) and np.all(q <= hi)):
                    return False
            if 'size' in L:
                sz = np.atleast_1d(np.asarray(L['size'], float))
                if not (np.all(np.isfinite(sz)) and np.all(sz > 0) and np.all(sz <= diag)):
                    return False
            for q in ('radius', 'length'):
                if q in L and not (np.isfinite(L[q]) and 0 <= L[q] <= diag):
                    return False
            for q in ('angle', 'spot_size'):
                if q in L and not (np.isfinite(L[q]) and 0 < L[q] <= math.pi):
                    return False
        return True

    def unit_of(L):
        k = adjust4.lkey(L)
        if k not in trial:
            if len(trial) > 64:
                trial.clear()
            trial[k] = (model.unit(L, rt, cache=False), model.unitT(L, rt, cache=False))
        return trial[k]

    def logE(delta, drop=None, tau_room=None):
        """log E / pi at the sampled texels; drop: a light (or 'world') whose strength is set to 0; tau_room: the sheets'
        tau_s (STEP19: from their own photos at the same parameters, evidence T; else the model's)"""
        over, world = apply_d(delta)
        tr = {}
        for L0 in model.lights:
            nm = L0['name']; L = over.get(nm, L0)
            u_, uT_ = unit_of(L) if nm in geo_free else units_A(nm, L)
            tr[nm] = (L, u_, uT_)
        if drop == 'world':
            world = np.zeros(3)
        elif drop is not None:
            tr[drop] = (dict(tr[drop][0], x=[0.0, 0.0, 0.0]),) + tuple(tr[drop][1:])
        E_ = model.E(rt, tr, world, tau=tau_room) if compare is not None else model.E_cached(rt, cacheA, tr, world, tau=tau_room)
        return torch.log(E_.clamp(min=1e-9))

    def tau_room_of(beta):
        out = dict(model.tau_s)
        if beta is not None:
            for j, nm in enumerate(tnames):
                out[nm] = beta[j, :, 1].detach().cpu().numpy()
        return out

    def parts(delta, tau, drop=None):
        """standardised residuals of A (rows,3), C (rows,3), B (the lamps' direct views) and T (translucent objects)"""
        beta_ = None
        if nTo:
            rT_, beta_, _ = resid_T(delta, drop)
            uT = rT_ / scaleT[obj_o]
        else:
            uT = torch.zeros((0, 3), device=DEV)
        if ng:
            d = ell - logE(delta, drop, tau_room_of(beta_))
            vA = base_v + tau[g_t]
            w = (~cens).float() / vA
            sw = gsum(ng, g_t, w)
            m = gsum(ng, g_t, w * d) / sw.clamp(min=1e-12)                                         # each group's log albedo,
            rA = d - m[g_t]                                                                           # eliminated here
            rA = torch.where(cens, rA.clamp(min=0), rA)        # clipped: the photo is at least this bright
            uA = rA / vA.sqrt()
            uC = (d.clamp(min=0) / base_v.clamp(min=1e-8).sqrt()) if bounds else torch.zeros_like(d)
        else:
            uA = uC = rA = torch.zeros((0, 3), device=DEV)
        if nB:
            dB = ellB - logLB(delta, drop)[jB_t]
            uB = torch.where(censB, dB.clamp(min=0), dB) / (pvB + tau[ng + jB_t]).sqrt()   # clipped: not darker than it
        else:
            uB = torch.zeros((0, 3), device=DEV)
        return uA, uC, uB, uT, rA

    def tau_of(delta):
        """each group's (and each lamp patch's) texture spread: robust variance of its residuals beyond the noise; each
        translucent object's residual scale (T)"""
        tau = torch.zeros((ng + nB, 3), device=DEV)
        beta_ = None
        if nTo:
            _, beta_, _ = resid_T(delta)
            for j, nm in enumerate(tnames):          # the sheets' tau_s for the next iteration's front irradiance
                tauT[nm] = beta_[j, :, 1].detach().cpu().numpy()
        if ng:
            d = ell - logE(delta, None, tau_room_of(beta_))
            for g in range(ng):
                sel = (g_t == g) & ~cens[:, 0]
                if sel.sum() < 10:
                    continue
                x = d[sel]
                mad = 1.4826 * (x - x.median(0).values).abs().median(0).values
                tau[g] = (mad ** 2 - base_v[sel].median(0).values).clamp(min=0)
        if nB:
            dB = ellB - logLB(delta)[jB_t]
            for j in range(nB):
                sel = (jB_t == j) & ~censB[:, 0]
                if sel.sum() < 10:
                    continue
                x = dB[sel]
                mad = 1.4826 * (x - x.median(0).values).abs().median(0).values
                tau[ng + j] = (mad ** 2 - pvB[sel].median(0).values).clamp(min=0)
        if nTo:
            scaleT.fill_(1.0)
            r, _, known = resid_T(delta)
            for j in range(nTo):
                sel = (obj_o == j) & known & ~satT
                if sel.sum() < 10:
                    continue
                x = r[sel]
                mad = 1.4826 * (x - x.median(0).values).abs().median(0).values
                scaleT[j] = mad.clamp(min=1e-4 * float(YT[sel].abs().median()) + 1e-9)
            hubT[0] = _hw(resid_T(delta)[0] / scaleT[obj_o])
        return tau

    def F_of(uA, uC, uB, uT):
        return float(_hr(uA).sum() + _hr(uC).sum() + _hr(uB).sum() + _hr(uT).sum())

    delta = np.zeros(P.n)
    if not feasible(delta):
        # every trial step is tested against the domain; from a start outside it none can pass, and the fit would return
        # the start as if it were the optimum (STEP26 section 44: a cone angle a rounding error above pi)
        bad = ['%s: %s' % (L['name'], adjust4.domain_error(L, diag)) for L in model.lights if adjust4.domain_error(L, diag)]
        model.lights, model.world = keep
        raise ValueError('fit_lights: a light is outside what the fit works with, so no step can be taken: %s' % (
            '; '.join(bad) or 'a light lies outside the scene, or the world strength is negative or not finite'))
    tau = tau_of(delta)
    tau_start, scaleT_start, tauT_start = tau.clone(), scaleT.clone(), {k_: v_.copy() for k_, v_ in tauT.items()}
    hub_start = hubT[0].clone()

    def score_now(d):
        """F of each kind at parameters d with the start's scales and weights (one ruler)"""
        sc_keep, tT_keep, hub_keep = scaleT.clone(), {k_: v_.copy() for k_, v_ in tauT.items()}, hubT[0]
        scaleT.copy_(scaleT_start); tauT.update(tauT_start); hubT[0] = hub_start
        a_, c_, b_, t_, _ = parts(d, tau_start)
        scaleT.copy_(sc_keep); tauT.update(tT_keep); hubT[0] = hub_keep
        out_ = {'groups': float(_hr(a_).sum()), 'bounds': float(_hr(c_).sum()), 'lamps': float(_hr(b_).sum()),
                'curtains': float(_hr(t_).sum()), 'total': float(_hr(a_).sum() + _hr(c_).sum() + _hr(b_).sum() + _hr(t_).sum())}
        if compare_detail and nTo:
            # per view of the sheets: its loss and what its ray meets behind (0 a light or the world, 1 a measured
            # texel, 2 an unmeasured patch inside its bounds, 3 one at its lower bound, 4 one at its upper bound,
            # 5 not used); for diagnosis (tests)
            hid_, st_ = lastT['hid'], lastT['state']
            sg_ = st_[SO.grp.clamp(min=0)].max(1).values
            cls = torch.where(hid_, 2 + sg_, torch.where(lastT['meas'], torch.ones_like(sg_), torch.zeros_like(sg_)))
            cls = torch.where(lastT['known'], cls, torch.full_like(cls, 5))
            out_['T'] = {'loss': _hr(t_).sum(1).cpu().numpy(), 'class': cls.cpu().numpy(), 'sat': satT.cpu().numpy(),
                         'P': GT_.P[tT].cpu().numpy(), 'sheet': obj_o.cpu().numpy(), 'photo': YT.mean(1).cpu().numpy()}
        return out_
    if compare is not None:
        out = []
        for lts, wld in compare:
            model.lights = [dict(L) for L in lts]; model.world = np.asarray(wld, float)
            out.append(score_now(np.zeros(P.n)))
        model.lights, model.world = keep
        rep = {'compare': out, 'note': 'F of each evidence kind per state, scales of the first state, same observations'}
        if not quiet:
            for i, q in enumerate(out):
                print('   state %d: groups F %.6g, lamps F %.6g, curtains F %.6g, total %.6g' % (i, q['groups'], q['lamps'], q['curtains'], q['total']))
        return rep
    score_start = score_now(delta)
    uA, uC, uB, uT, _ = parts(delta, tau)
    F0A, F0C, F0B, F0T = float(_hr(uA).sum()), float(_hr(uC).sum()), float(_hr(uB).sum()), float(_hr(uT).sum())
    F = F0A + F0C + F0B + F0T; lam = 1e-3; hist = [F]

    # The three channel parameters of one strength (a light's, the world's). No residual of one channel depends on the
    # strength in another channel: the irradiance adds per channel, each uniform region's albedo is taken off per
    # channel, a lamp's view is its radiance per channel, and each sheet's values and the patches behind it are solved
    # per sheet and channel. So one step of all three channels gives the three columns of the Jacobian at once (each
    # column: the residuals of its own channel), a third of the evaluations, the same matrix (STEP26 section 44 item 18)
    x3 = set()
    if JAC_BY_STRENGTH:
        o_ = 0
        for _, p_, k_ in P.idx:
            if p_ == 'x' and k_ == 3:
                x3.add(o_)
            o_ += k_

    def jac(delta, tau):
        JA = torch.zeros((uA.numel(), P.n), device=DEV); JC = torch.zeros((uC.numel(), P.n), device=DEV)
        JB = torch.zeros((uB.numel(), P.n), device=DEV); JT = torch.zeros((uT.numel(), P.n), device=DEV)
        q = 0
        while q < P.n:
            if q in x3:
                e = np.zeros(P.n); e[q:q + 3] = P.h[q:q + 3]
                a1, c1, b1, t1, _ = parts(delta + e, tau); a0, c0, b0, t0_, _ = parts(delta - e, tau)
                for J_, d1_, d0_ in ((JA, a1, a0), (JC, c1, c0), (JB, b1, b0), (JT, t1, t0_)):
                    if J_.shape[0]:
                        Jv = J_.view(-1, 3, P.n)                        # (row, channel, parameter)
                        for c_ in range(3):
                            Jv[:, c_, q + c_] = (d1_[:, c_] - d0_[:, c_]) / (2 * P.h[q + c_])
                q += 3
                continue
            e = np.zeros(P.n); e[q] = P.h[q]
            a1, c1, b1, t1, _ = parts(delta + e, tau); a0, c0, b0, t0_, _ = parts(delta - e, tau)
            JA[:, q] = ((a1 - a0) / (2 * P.h[q])).reshape(-1); JC[:, q] = ((c1 - c0) / (2 * P.h[q])).reshape(-1)
            JB[:, q] = ((b1 - b0) / (2 * P.h[q])).reshape(-1); JT[:, q] = ((t1 - t0_) / (2 * P.h[q])).reshape(-1)
            q += 1
        return JA, JC, JB, JT

    def lm(delta, F, lam, n):
        """up to n damped Gauss-Newton steps from delta (the Jacobian by central differences)"""
        nonlocal uA, uC, uB, uT
        for it in range(n):
            tau = tau_of(delta)                   # re-estimated each iteration, fixed within the step search
            uA, uC, uB, uT, _ = parts(delta, tau); F = F_of(uA, uC, uB, uT)
            JA, JC, JB, JT = jac(delta, tau)
            J = torch.cat([JA, JC, JB, JT], 0); u = torch.cat([uA.reshape(-1), uC.reshape(-1), uB.reshape(-1), uT.reshape(-1)])
            w = _hw(u)
            A = (J * w[:, None]).T @ J; g = (J * w[:, None]).T @ u
            # a parameter the evidence does not see (no information) is frozen, not allowed to drift: without this a
            # light that stops mattering walks off with an exploding strength. It is reported as undetermined.
            dA = torch.diag(A)
            live = dA > 1e-9 * dA.max().clamp(min=1e-30)
            improved = False
            for _ in range(8):
                Al = A[live][:, live]; gl = g[live]
                st_ = -torch.linalg.solve(Al + lam * torch.diag(torch.diag(Al)), gl)
                step = np.zeros(P.n); step[live.cpu().numpy()] = st_.cpu().numpy()
                if not (np.all(np.isfinite(step)) and feasible(delta + step)):
                    lam *= 10; continue
                a2, c2, b2, t2, _ = parts(delta + step, tau); Fn = F_of(a2, c2, b2, t2)
                if np.isfinite(Fn) and Fn < F:
                    delta, F, lam = delta + step, Fn, lam * 0.3; improved = True; break
                lam *= 10
            hist.append(F)
            if not improved or abs(hist[-2] - F) < 1e-5 * max(hist[-2], 1e-30):
                break
        return delta, F, lam

    geo_q, xq, o_ = [], {}, 0
    for nm, p_, k_ in P.idx:
        if p_ in adjust4.GEOM:
            geo_q += [(o_ + j, nm, p_) for j in range(k_)]
        if p_ == 'x' and nm != 'world':
            xq[nm] = list(range(o_, o_ + k_))
        o_ += k_
    # (with geometry free the strengths settle in a few steps and the geometry is the direct search's below)
    delta, F, lam = lm(delta, F, lam, GEO_SWEEPS if geo_q else iters)
    # The place, size and direction of a light once more with the objective itself. The step above is a linearisation;
    # where the evidence is made of observations that switch (a view through a sheet meets the light or does not), the
    # views just inside the light's edge, well explained now, enter it as if moving the edge either way cost them
    # their fit, and it moves the edge by a few hundredths of the difference step per iteration (bedroom: a window light
    # 0.2 m too high stayed there for 10 iterations while the same evidence scores the right place twice as well).
    # So: along every geometric parameter, the difference step in both directions, doubled while the fit gets better
    # (scales held within a sweep, like within an iteration above); an area light's strength follows its area (its
    # radiance is what the photos see). GEO_SWEEPS bounds the work (the sweeps, and the steps before and after them).
    geo_moves = 0
    if geo_q:
        def F_at(d, tau):
            a_, c_, b_, t_, _ = parts(d, tau)
            return F_of(a_, c_, b_, t_)

        def moved(d, q, nm, p_, stp):
            d2 = d.copy(); d2[q] += stp
            if p_ == 'size' and nm in xq and model.light(nm)['type'] == 'area':
                d2[xq[nm]] += stp
            return d2
        for sweep in range(GEO_SWEEPS):
            tau = tau_of(delta); F = F_at(delta, tau); any_move = False
            for q, nm, p_ in geo_q:
                for sgn in (1.0, -1.0):
                    stp = sgn * P.h[q]; went = False
                    while True:
                        d2 = moved(delta, q, nm, p_, stp)
                        if not feasible(d2):
                            break
                        F2 = F_at(d2, tau)
                        if not (np.isfinite(F2) and F2 < F):
                            break
                        delta, F, went = d2, F2, True; stp *= 2; geo_moves += 1
                    if went:
                        any_move = True
                        break
            hist.append(F)
            if not any_move:
                break
        if geo_moves:                             # the strengths (and the rest) for the new geometry
            delta, F, lam = lm(delta, F, 1e-3, GEO_SWEEPS)
    tau = tau_of(delta)
    uA, uC, uB, uT, rA = parts(delta, tau)
    JA, JC, JB, JT = jac(delta, tau)
    wA, wC, wB, wT = _hw(uA.reshape(-1)), _hw(uC.reshape(-1)), _hw(uB.reshape(-1)), _hw(uT.reshape(-1))
    IA = (JA * wA[:, None]).T @ JA; IC = (JC * wC[:, None]).T @ JC; IB = (JB * wB[:, None]).T @ JB; IT = (JT * wT[:, None]).T @ JT
    A = IA + IC + IB + IT
    gi = torch.cat([JA * (wA * uA.reshape(-1))[:, None], JC * (wC * uC.reshape(-1))[:, None],
                    JB * (wB * uB.reshape(-1))[:, None], JT * (wT * uT.reshape(-1))[:, None]], 0)
    cidB = ncl + jB_t                         # each lamp's patch is one cluster: its texels all measure one number
    cidTo = cidT_t[tT] if nTo else torch.zeros(0, dtype=torch.int64, device=DEV)
    nclT_ = nclT if nTo else 0
    cl = torch.cat([cid_t.repeat_interleave(3), cid_t.repeat_interleave(3), cidB.repeat_interleave(3), cidTo.repeat_interleave(3)])
    Gc = torch.zeros((ncl + nB + nclT_, P.n), device=DEV).index_add_(0, cl, gi)
    Ai = torch.linalg.pinv(A)
    cov = (Ai @ (Gc.T @ Gc) @ Ai).cpu().numpy()
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    ev_, evec = np.linalg.eigh(A.cpu().numpy())
    dA, dC = np.diag(IA.cpu().numpy()), np.diag(IC.cpu().numpy())
    share_A = dA / np.maximum(dA + dC, 1e-30)
    # dependence on each evidence source (each same-material group, each lamp patch, each translucent object): its
    # share of every parameter's precision, and how far the parameter would move without it (one linearised step from
    # the solution, no refit). The spread of these moves over the sources is a second error next to the noise error.
    grow = g_t.repeat_interleave(3); growB = jB_t.repeat_interleave(3)
    growT = obj_o.repeat_interleave(3) if nTo else torch.zeros(0, dtype=torch.int64, device=DEV)
    scA = JA * (wA * uA.reshape(-1))[:, None]; scC = JC * (wC * uC.reshape(-1))[:, None]
    scB = JB * (wB * uB.reshape(-1))[:, None]; scT = JT * (wT * uT.reshape(-1))[:, None]
    A64 = A.double().cpu().numpy(); s64 = (scA.sum(0) + scC.sum(0) + scB.sum(0) + scT.sum(0)).double().cpu().numpy()
    src = list(gnames) + ['lamp ' + nm for nm in bnames] + ['curtain ' + nm for nm in tnames]
    ns = len(src)
    Ag = np.zeros((ns, P.n, P.n)); sg = np.zeros((ns, P.n))
    for q in range(ng):
        m = grow == q
        Ja, Jc = JA[m], JC[m]
        Ag[q] = ((Ja * wA[m][:, None]).T @ Ja + (Jc * wC[m][:, None]).T @ Jc).double().cpu().numpy()
        sg[q] = (scA[m].sum(0) + scC[m].sum(0)).double().cpu().numpy()
    for j in range(nB):
        m = growB == j
        Jb = JB[m]
        Ag[ng + j] = ((Jb * wB[m][:, None]).T @ Jb).double().cpu().numpy()
        sg[ng + j] = scB[m].sum(0).double().cpu().numpy()
    for j in range(nTo):
        m = growT == j
        Jt = JT[m]
        Ag[ng + nB + j] = ((Jt * wT[m][:, None]).T @ Jt).double().cpu().numpy()
        sg[ng + nB + j] = scT[m].sum(0).double().cpu().numpy()
    d_full = -np.linalg.pinv(A64, rcond=1e-12) @ s64
    dg = np.maximum(np.diag(A64), 1e-300)
    share_g = np.diagonal(Ag, axis1=1, axis2=2) / dg                    # (sources, params)
    alone = (np.diagonal(A64[None] - Ag, axis1=1, axis2=2) / dg) <= 1e-6  # only this source sees the parameter
    infl = np.zeros((ns, P.n))
    for q in range(ns):
        infl[q] = -np.linalg.pinv(A64 - Ag[q], rcond=1e-12) @ (s64 - sg[q]) - d_full
    infl[alone] = np.nan
    n_eff = 1.0 / np.maximum((share_g ** 2).sum(0), 1e-300)
    okg = np.isfinite(infl).all(1)
    Gq = max(int(okg.sum()), 1)
    dev = infl[okg] - infl[okg].mean(0) if okg.any() else np.zeros((1, P.n))
    cov_g = (Gq - 1) / Gq * dev.T @ dev                                  # source jackknife covariance
    se_g = np.sqrt(np.maximum(np.diag(cov_g), 0))
    # ---- the strengths once more in their own units (STEP26 section 44). A strength is fitted as a factor (log), and a
    # factor says nothing at 0: a light the evidence cannot see or does not need ends at 1e-9 with an error "x/ 1e260"
    # and a profile that multiplies 0, which reads as "this light is not needed". Here: the derivative of every
    # residual to each free strength itself, by a step that adds a set share of the evidence's light (so it exists at
    # 0), the other parameters held; from it the strength's error in its own units (noise over the clusters, as for
    # the factors) and the largest strength within two such errors. Measured for the report; the fit does not use it.
    lin = {}
    xo_, xw_ = apply_d(delta)
    offs_ = np.cumsum([0] + [k_ for _, _, k_ in P.idx])[:-1]
    xi_ = [(int(o1), nm1) for o1, (nm1, p1, k1) in zip(offs_, P.idx) if p1 == 'x']
    if xi_:
        u0_ = torch.cat([uA.reshape(-1), uC.reshape(-1), uB.reshape(-1), uT.reshape(-1)])
        w0_ = torch.cat([wA, wC, wB, wT])
        tr_ = tau_room_of(resid_T(delta)[1] if nTo else None)
        Esum_ = float(torch.exp(logE(delta, None, tr_)).mean(1).sum()) if ng else 0.0
        tt_ = model.tau_t(tr_) if ng else None
        cols_, okx_ = [], []
        for o1, nm1 in xi_:
            xv = np.maximum(np.asarray(xw_ if nm1 == 'world' else xo_.get(nm1, model.light(nm1))['x'], float), 1e-9)
            add1 = 0.0                         # the light this source adds to the evidence per unit of strength (summed)
            if ng and nm1 == 'world':
                add1 = float(model.gather(rt)[1][:, 0].sum())
            elif ng:
                L1 = xo_.get(nm1, model.light(nm1))
                u1, uT1 = unit_of(L1) if nm1 in geo_free else (model.unit(L1, rt), model.unitT(L1, rt))
                add1 = float(u1.sum()) + (float((uT1 @ tt_).mean(1).sum()) if (uT1 is not None and tt_ is not None) else 0.0)
            # the step: 5% of the evidence's light (any size gives the same derivative where E is linear in the
            # strength; it only has to be far above rounding). No uniform region lit by it: a step of its own size
            h1 = 0.05 * Esum_ / add1 if add1 > 0 and Esum_ > 0 else float(xv.max())
            if o1 in x3:                       # the three channels in one step (see x3 above): each column its own channel
                d1 = np.zeros(P.n); d1[o1:o1 + 3] = np.log((xv + h1) / xv)
                if not feasible(delta + d1):
                    cols_ += [torch.zeros_like(u0_) for _ in range(3)]
                else:
                    a1, c1, b1, t1, _ = parts(delta + d1, tau)
                    du_ = (torch.cat([a1.reshape(-1), c1.reshape(-1), b1.reshape(-1), t1.reshape(-1)]) - u0_) / h1
                    ch_ = torch.arange(len(u0_), device=DEV) % 3            # every part is (rows, 3): the channel of an entry
                    cols_ += [torch.where(ch_ == c_, du_, torch.zeros_like(du_)) for c_ in range(3)]
                okx_.append((nm1, xv, h1))
                continue
            for c_ in range(3):
                d1 = np.zeros(P.n); d1[o1 + c_] = math.log((xv[c_] + h1) / xv[c_])
                if not feasible(delta + d1):
                    cols_.append(torch.zeros_like(u0_)); continue
                a1, c1, b1, t1, _ = parts(delta + d1, tau)
                cols_.append((torch.cat([a1.reshape(-1), c1.reshape(-1), b1.reshape(-1), t1.reshape(-1)]) - u0_) / h1)
            okx_.append((nm1, xv, h1))
        Jl_ = torch.stack(cols_, 1)
        Al_ = ((Jl_ * w0_[:, None]).T @ Jl_).double()
        Gl_ = torch.zeros((ncl + nB + nclT_, Jl_.shape[1]), device=DEV).index_add_(0, cl, Jl_ * (w0_ * u0_)[:, None]).double()
        Ail_ = torch.linalg.pinv(Al_)
        covl_ = (Ail_ @ (Gl_.T @ Gl_) @ Ail_).cpu().numpy()
        dl_ = np.diag(Al_.cpu().numpy())
        seen_ = dl_ > 1e-12 * max(dl_.max(), 1e-300)
        w3_ = np.array([0.2126, 0.7152, 0.0722])
        for i_, (nm1, xv, h1) in enumerate(okx_):
            sl_ = slice(3 * i_, 3 * i_ + 3)
            se1 = np.sqrt(np.maximum(np.diag(covl_)[sl_], 0))
            se1 = np.where(seen_[sl_], se1, np.inf)
            se_lum = float(np.sqrt(max(w3_ @ covl_[sl_, sl_] @ w3_, 0))) if seen_[sl_].all() else float('inf')
            # 0 within two errors (the best determined channel decides: a channel with no evidence has no error bar)
            open_ = bool(np.all(xv[seen_[sl_]] <= 2 * se1[seen_[sl_]])) if seen_[sl_].any() else True
            lin[nm1] = {'value': xv.tolist(), 'se': se1.tolist(), 'upper': (xv + 2 * se1).tolist(), 'step': float(h1),
                        'adds_5pct': bool(add1 > 0 and Esum_ > 0), 'seen': bool(seen_[sl_].any()), 'open': open_, 'offset': int(xi_[i_][0])}
        # a marked lamp patch that is clipped bounds its light from below: the photo there is at least the clip value, so
        # the light's radiance is at least that. The bound is not active at the solution (no residual, no derivative),
        # so the errors above do not see it: F of the lamps' views with the strength at 0 against F at the solution
        s_end_ = score_now(delta)
        for nm1, q1 in lin.items():
            q1['lamp_holds'] = False
            if q1['open'] and q1['seen']:
                d0 = delta.copy(); d0[q1['offset']:q1['offset'] + 3] += np.log(1e-9 / np.asarray(q1['value']))
                if feasible(d0):
                    s0_ = score_now(d0)
                    q1['F_at_0'] = s0_; q1['lamp_holds'] = bool(s0_['lamps'] > s_end_['lamps'] * (1 + 1e-6) + 1e-9)
            # told from none or not: by the regions and sheets alone, and with its own marked patch
            q1['undecided'] = bool(q1['open'] and not q1['lamp_holds'])
    # F change and its z over clusters
    a_s, c_s, b_s, t_s, _ = parts(np.zeros(P.n), tau)

    def by_cluster(a, b, t):
        D = torch.zeros(ncl + nB + nclT_, device=DEV)
        if ng:
            D.index_add_(0, cid_t, a)
        if nB:
            D.index_add_(0, cidB, b)
        if nTo:
            D.index_add_(0, cidTo, t)
        return D.cpu().numpy()
    Dc = by_cluster((_hr(a_s) - _hr(uA)).sum(1) + (_hr(c_s) - _hr(uC)).sum(1), (_hr(b_s) - _hr(uB)).sum(1), (_hr(t_s) - _hr(uT)).sum(1))
    z = float(Dc.sum() / max(math.sqrt(len(Dc)) * Dc.std(), 1e-30)) if len(Dc) > 1 else float('nan')
    Fg0 = torch.zeros(max(ng, 1), device=DEV).index_add_(0, g_t, _hr(a_s).sum(1) + _hr(c_s).sum(1)).cpu().numpy()
    Fg1 = torch.zeros(max(ng, 1), device=DEV).index_add_(0, g_t, _hr(uA).sum(1) + _hr(uC).sum(1)).cpu().numpy()
    FB0 = torch.zeros(max(nB, 1), device=DEV).index_add_(0, jB_t, _hr(b_s).sum(1)).cpu().numpy()
    FB1 = torch.zeros(max(nB, 1), device=DEV).index_add_(0, jB_t, _hr(uB).sum(1)).cpu().numpy()
    over, world = apply_d(delta)
    F0A, F0C, F0B, F0T = float(_hr(a_s).sum()), float(_hr(c_s).sum()), float(_hr(b_s).sum()), float(_hr(t_s).sum())
    # how much of the measured light at the evidence is read on translucent surfaces, and on clipped texels (lower
    # bounds, so possibly too little) (STEP15): measured, for the agent
    beta_fin = resid_T(delta)[1] if nTo else None
    tau_fin = tau_room_of(beta_fin)
    if ng:
        E_fin = torch.exp(logE(delta, None, tau_fin))
        gm_, gtr_, gcl_ = model.measured_parts(rt)
        # shares of the summed light (a mean of per-texel ratios is ruled by the few texels with almost no light)
        den_ = float(E_fin.sum().clamp(min=1e-9))
        msh = float(gm_.sum()) / den_; tsh = float(gtr_.sum()) / den_; csh = float(gcl_.sum()) / den_
    else:
        E_fin = None; msh = tsh = csh = float('nan')
    lv_rep = {}
    for j, nm in enumerate(bnames):
        sel = (jB_t == j).cpu().numpy()
        lr = lamp_radiance(over.get(nm, model.light(nm)))
        lv_rep[nm] = {'texels': int(sel.sum()), 'clipped_share': float(S.cens[rB[sel]].mean()),
                      'photo_median': np.median(np.where(S.cens[rB[sel]][:, None], S.cbound[rB[sel]], S.fL[rB[sel]]), 0).tolist(),
                      'model_radiance': lr.tolist(), 'F': (float(FB0[j]), float(FB1[j]))}
    # what the photos show at every area light's own surface, next to its radiance (lamps4.surface_views): measured
    # for the report, not part of the fit
    import lamps4
    sv_rep = {}
    for L_ in model.lights:
        Lc_ = over.get(L_['name'], L_)
        q_ = lamps4.surface_views(S, Lc_)
        if q_ is not None:
            sv_rep[L_['name']] = dict(q_, radiance=lamp_radiance(Lc_).tolist())
    # what the photos show behind every area light's face (lamps4.behind_face): an area light is an opaque shining
    # surface in the model and in the export, so the surfaces the photos saw through its face are hidden by it.
    # Measured for the report (user, 2026-11-19, on window frames hidden by a light put in front of them: "我的意思是
    # 改工具，而不是手动调场景"), not part of the fit; not for the inner fits that only pass numbers on (quiet)
    bf_rep = {}
    if not quiet:
        for L_ in model.lights:
            Lc_ = over.get(L_['name'], L_)
            q_ = lamps4.behind_face(S, Lc_)
            if q_ is not None:
                bf_rep[L_['name']] = dict(q_, radiance=lamp_radiance(Lc_).tolist())
    cur_rep = {}
    if nTo:
        rT_0, beta_0, _ = resid_T(np.zeros(P.n))
        rT_end, beta_end, known_end = resid_T(delta)
        # errors of (a, tau_s, tau_d): the inverse of the weighted normal equations of the solve (residuals in units of
        # each sheet's scale; the unmeasured patches behind eliminated); larger than the feasible range [0, 1]: the
        # photos do not determine it (two measured numbers compared)
        Xe, we, hid_end = lastT['Xe'], lastT['w'], lastT['hid']
        held_e, tsm_e, tse_e, tsn_e = tsM[lastT['gk']]
        # for the report, not part of the fit: the light in the sheets' photos that is more than what is behind could
        # send if it does not shine (a white surface there under the fitted lights; trans4.beyond_bound)
        lts_end = [over.get(L['name'], L) for L in model.lights]
        ex_end = trans4.beyond_bound(lastT['X'], YT, we, obj_o, nTo, hid_end, SO.grp, SO.ngrp, lastT['lo'],
                                     SO.upper(lts_end, world), beta_end, fzT) * (known_end & ~satT).float()
        # a sheet the agent calls sheer or diffusing: the same solve once without that statement, for the report
        # (measured, the statement is kept: like a region's facts in the material fit)
        alt_T = None
        if fzT is not None and fzT.any():
            X_a, kn_a, hid_a, _, lo_a, _ = design_T(delta)
            kn_a = kn_a | hid_a
            w_a = (kn_a & ~satT).float()[:, None].expand(-1, 3) * hubT[0] / scaleT[obj_o].clamp(min=1e-12) ** 2
            b_a, Xe_a, Ye_a, _ = trans4.solve_sheets(X_a, YT, w_a, obj_o, nTo, hid_a, SO.grp, SO.ngrp, lo=lo_a, force_zero=None,
                                                     ts_held=trans4.held_tau(tsm_e, tse_e, None))
            u_a = (Ye_a - (Xe_a * b_a[obj_o]).sum(-1)) * kn_a.float()[:, None] * (~satT).float()[:, None] / scaleT[obj_o]
            alt_T = (b_a, _hr(u_a).sum(1))
        Ae = torch.zeros((nTo * 3, 3, 3), device=DEV, dtype=torch.float64)
        keye = obj_o[:, None] * 3 + torch.arange(3, device=DEV)[None]
        Ae.index_add_(0, keye.reshape(-1), (we.double()[..., None, None] * Xe.double()[..., :, None] * Xe.double()[..., None, :]).reshape(-1, 3, 3))
        se_T = np.sqrt(np.maximum(np.diagonal(np.linalg.pinv(Ae.cpu().numpy()), axis1=1, axis2=2), 0)).reshape(nTo, 3, 3)
        for j, nm in enumerate(tnames):
            sel = (obj_o == j)
            used = sel & known_end & ~satT
            for c_ in range(3):          # a held straight transmission: the error of its own fit
                if bool(torch.isfinite(held_e[j, c_])):
                    se_T[j, c_, 1] = float(tse_e[j, c_])
            und = sorted({lab for c_ in range(3) for i_, lab in enumerate(('a', 'tau_s', 'tau_d')) if not (se_T[j, c_, i_] < 1.0)})
            cur_rep[nm] = {'reflectance_a': beta_end[j, :, 0].tolist(), 'tau_s': beta_end[j, :, 1].tolist(), 'tau_d': beta_end[j, :, 2].tolist(),
                           'diffusing': bool(fzT is not None and fzT[j, 1]),
                           'without_your_statement': None if alt_T is None or not fzT[j].any() else {
                               'reflectance_a': alt_T[0][j, :, 0].tolist(), 'tau_s': alt_T[0][j, :, 1].tolist(), 'tau_d': alt_T[0][j, :, 2].tolist(),
                               'F': float(alt_T[1][sel].sum()), 'F_with_it': float((_hr(uT[sel]) * (~satT[sel]).float()[:, None]).sum())},
                           'se': se_T[j].tolist(), 'undetermined': und,
                           'a_plus_tau_at_bound': bool((beta_end[j].sum(-1) > 1 - 1e-4).any()),
                           'observations': int(sel.sum()), 'used': int(used.sum()), 'texels': int((objT_t == j).sum()),
                           'unmeasured_behind_share': float((hid_end & used).float().sum() / used.float().sum().clamp(min=1)),
                           # the share of the light in the sheet's photos that is more than what is behind could send
                           'brighter_behind_share': float(ex_end[used].sum() / YT[used].mean(1).sum().clamp(min=1e-12)),
                           'tau_s_measured': {'value': tsm_e[j].tolist(), 'se': tse_e[j].tolist(), 'views': int(tsn_e[j]),
                                              'held': torch.isfinite(held_e[j]).tolist()},
                           'F': (float(_hr(t_s[sel]).sum()), float(_hr(uT[sel]).sum()))}
    rep = {'F_groups_start': F0A, 'F_bounds_start': F0C, 'F_groups_end': float(_hr(uA).sum()), 'F_bounds_end': float(_hr(uC).sum()),
           'F_lamps_start': F0B, 'F_lamps_end': float(_hr(uB).sum()), 'F_curtains_start': F0T, 'F_curtains_end': float(_hr(uT).sum()),
           'lamp_views': lv_rep, 'surface_views': sv_rep, 'behind_face': bf_rep, 'curtains': cur_rep, 'ties': dict(ties),
           'measured_share': msh, 'translucent_share': tsh, 'clipped_share': csh,
           'z': z, 'iterations': len(hist) - 1, 'geometry_moves': int(geo_moves), 'groups': gnames, 'texels': int(len(rows)), 'clusters': ncl,
           'texture_spread': {nm: float(tau[i].mean().sqrt()) for i, nm in enumerate(gnames)}, 'params': [],
           'F_per_group': {nm: (float(Fg0[i]), float(Fg1[i])) for i, nm in enumerate(gnames)},
           'lights': {nm: adjust4._clean(L) for nm, L in over.items()}, 'world': np.asarray(world).tolist(),
           'seconds': time.time() - t0}
    o = 0
    for nm, p, k in P.idx:
        sl = slice(o, o + k)
        mag = np.nansum(np.abs(infl[:, sl]) / P.h[sl], 1) + np.where(alone[:, sl].any(1), np.inf, 0)
        top = [int(i) for i in np.argsort(-mag)[:3] if mag[i] > 0]
        rep['params'].append({'light': nm, 'param': p, 'value': world.tolist() if nm == 'world' else over[nm].get(p),
                              'delta': delta[sl].tolist(), 'se_delta': se[sl].tolist(), 'se_groups': se_g[sl].tolist(),
                              'linear': lin.get(nm) if p == 'x' else None,
                              'groups_carrying': n_eff[sl].tolist(), 'from_groups': share_A[sl].tolist(),
                              'only_group': [src[i] for i in range(ns) if alone[i, sl].any()],
                              'top_groups': [{'group': src[i], 'share': share_g[i, sl].tolist(),
                                              'shift_without': infl[i, sl].tolist()} for i in top]})
        o += k
    rep['undetermined'] = [evec[:, i].tolist() for i in range(P.n) if ev_[i] < 1e-6 * max(ev_.max(), 1e-30)]
    dA_ = np.diag(A.cpu().numpy())
    rep['no_information'] = [i for i in range(P.n) if dA_[i] <= 1e-9 * max(dA_.max(), 1e-30)]
    labels = []
    for nm, p, k in P.idx:
        labels += ['%s.%s' % (nm, p) + ('[%d]' % j if k > 1 else '') for j in range(k)]
    rep['no_information_labels'] = [labels[i] for i in rep['no_information']]

    def weakest(cv):
        w_, v_ = np.linalg.eigh(cv / np.outer(P.h, P.h))
        out = []
        for i in np.argsort(w_)[::-1][:2]:
            vec = v_[:, i]
            top = np.argsort(-np.abs(vec))[:3]
            out.append({'se_in_steps': float(np.sqrt(max(w_[i], 0))), 'combination': {labels[t]: round(float(vec[t]), 3) for t in top}})
        return out
    rep['weakest'] = weakest(cov)                # by the noise error
    rep['weakest_groups'] = weakest(cov_g)       # by the spread over the sources
    # STEP17: the full covariances (noise, over the sources) in the parameters' own units, with the parameter index, so
    # the bake can carry the lights' errors into the albedo's error budget
    rep['free_index'] = [list(t) for t in P.idx]
    rep['cov'] = cov.tolist(); rep['cov_groups'] = cov_g.tolist()
    # support of each light by the evidence: its share of the light at the evidence texels and how much worse the fit
    # gets without it, with z over the clusters. Measured; the agent decides.
    sup = []
    for nm in [L['name'] for L in model.lights] + ['world']:
        a_d, c_d, b_d, t_d, _ = parts(delta, tau, drop=nm)
        Dd = by_cluster((_hr(a_d) - _hr(uA)).sum(1) + (_hr(c_d) - _hr(uC)).sum(1), (_hr(b_d) - _hr(uB)).sum(1), (_hr(t_d) - _hr(uT)).sum(1))
        share = float(1 - torch.exp(logE(delta, nm, tau_fin)).sum() / E_fin.sum().clamp(min=1e-9)) if ng else float('nan')
        sup.append({'light': nm, 'share': share, 'dF_remove': float(Dd.sum()),
                    'z_remove': float(Dd.sum() / max(math.sqrt(len(Dd)) * Dd.std(), 1e-30)) if len(Dd) > 1 else float('nan'),
                    'blocked_near': None if nm == 'world' else blocked_near(model, over.get(nm, model.light(nm)))})
    rep['support'] = sup
    rep['score_fixed'] = {'start': score_start, 'end': score_now(delta)}
    cons = []
    for nm, q in cur_rep.items():
        for c_ in range(3):
            v_ = [q['reflectance_a'][c_], q['tau_s'][c_], q['tau_d'][c_]]
            for lab, val in zip(('a', 'tau_s', 'tau_d'), v_):
                if val <= 1e-6:
                    cons.append('%s %s[%s] = 0' % (nm, lab, 'rgb'[c_]))
    for nm, L in over.items():
        if 'x' in L and np.max(L['x']) <= 1e-9:
            cons.append('%s strength 0' % nm)
    rep['constraints'] = cons
    prof = {}
    if profile:
        fac = np.exp(np.linspace(math.log(0.5), math.log(2.0), 7))      # display points only, not used by the fit
        o_ = 0
        for nm, p_, k_ in P.idx:
            if p_ == 'x' and nm != 'world' and lin.get(nm, {}).get('undecided') and lin[nm]['seen']:
                rows_ = []                 # 0 is within the error: the profile from 0, grey, in steps of what the light
                for f_ in (0.0, 1.0, 2.0, 4.0):      # adds to the evidence (display points only, not used by the fit)
                    xs_ = f_ * lin[nm]['step'] * np.ones(3)
                    d_ = delta.copy(); d_[o_:o_ + k_] += np.log(np.maximum(xs_, 1e-9) / np.asarray(lin[nm]['value']))
                    q_ = score_now(d_) if feasible(d_) else None
                    rows_.append({'strength': xs_.tolist(), 'adds': (0.05 * f_) if lin[nm]['adds_5pct'] else None, **(q_ or {})})
                prof[nm] = rows_
            elif p_ == 'x' and nm != 'world':
                rows_ = []
                for f_ in fac:
                    d_ = delta.copy(); d_[o_:o_ + k_] += math.log(f_)
                    q_ = score_now(d_) if feasible(d_) else None
                    rows_.append({'factor': float(f_), **(q_ or {})})
                prof[nm] = rows_
            o_ += k_
    rep['profile'] = prof
    for nm, L in over.items():
        i = next(k for k, M in enumerate(model.lights) if M['name'] == nm)
        model.lights[i] = L
    model.world = world
    if not apply:
        model.lights, model.world = keep
    else:   # STEP17 2b: the errors of the values just set (both kinds added), for the bake's error budget
        model.light_cov = {'free': [tuple(t) for t in P.idx], 'cov': cov + cov_g}
        # STEP19: the sheets' tau_s from their own photos, for the room's irradiance from now on
        model.tau_s = {k_: np.asarray(v_, float).tolist() for k_, v_ in tau_fin.items()}
        # lptk6: each sheet's (a, tau_s, tau_d) of this fit: the face fill of its unseen side uses its reflectance a
        model.sheets = {nm: {'a': q['reflectance_a'], 'tau_s': q['tau_s'], 'tau_d': q['tau_d'], 'se': q['se'],
                             'undetermined': q['undetermined']} for nm, q in cur_rep.items()} if nTo else {}
        model.sheets_key = model.sheet_key()
    rep['tau_s'] = {k_: np.asarray(v_, float).tolist() for k_, v_ in tau_fin.items()}
    if not quiet:
        print('fit_lights: groups F %.4g -> %.4g, bounds F %.4g -> %.4g, lamps seen F %.4g -> %.4g, curtains F %.4g -> %.4g (z %.1f), %d it, '
              '%d texels in %d groups, %d clusters, %.0fs'
              % (F0A, rep['F_groups_end'], F0C, rep['F_bounds_end'], F0B, rep['F_lamps_end'], F0T, rep['F_curtains_end'], z,
                 rep['iterations'], len(rows), ng, ncl, rep['seconds']))
        if ng:
            print('   measured light at the evidence: %.0f%% of E; read on translucent surfaces %.1f%%, on clipped texels (lower bounds) %.1f%%'
                  % (100 * rep['measured_share'], 100 * rep['translucent_share'], 100 * rep['clipped_share']))
        for nm, q in lv_rep.items():
            print('   lamp %-14s seen on %d texels (%.0f%% clipped): photo %s, model radiance %s, F %.4g -> %.4g'
                  % (nm, q['texels'], 100 * q['clipped_share'], np.round(q['photo_median'], 3).tolist(),
                     np.round(q['model_radiance'], 3).tolist(), *q['F']))
        for nm, q in sv_rep.items():
            if q['points']:
                print('   light %-14s its own surface is seen at %d points of the photos: %.0f%% clipped; where not clipped the photos show %s, '
                      'its radiance is %s' % (nm, q['points'], 100 * q['clipped_share'],
                                              None if q['photo_median'] is None else np.round(q['photo_median'], 3).tolist(),
                                              np.round(q['radiance'], 3).tolist()))
        for nm, q in bf_rep.items():
            for ln in lamps4.behind_face_text(nm, q):
                print(ln)
        for nm, q in cur_rep.items():
            print('   curtain %-12s %d texels, %d of %d observations usable: reflectance %s, straight through %s, diffusely %s%s; F %.4g -> %.4g'
                  % (nm, q['texels'], q['used'], q['observations'], np.round(q['reflectance_a'], 3).tolist(), np.round(q['tau_s'], 3).tolist(),
                     np.round(q['tau_d'], 3).tolist(), ' (a + tau_d <= 1: a diffusing sheet may absorb)' if q['diffusing']
                     else ' (a + tau_s + tau_d = 1: a sheet absorbs nothing)', *q['F']))
            print('      errors (a, tau_s, tau_d) per channel %s%s; %.0f%% of the views have a patch behind that no photo measured '
                  '(an unknown inside what a surface there could send, not read from the model)' % (np.round(np.array(q['se']), 3).tolist(),
                  ('; not determined by the photos: %s' % q['undetermined']) if q['undetermined'] else '', 100 * q['unmeasured_behind_share']))
            tm_ = q['tau_s_measured']
            print('      straight transmission measured on %d views with a photographed surface behind: %s +- %s (%s); %.1f%% of the light in '
                  'its photos is more than what is behind could send if it does not shine (a light behind it is missing, too small or too weak)'
                  % (tm_['views'], np.round(tm_['value'], 3).tolist(), np.round(tm_['se'], 3).tolist(),
                     'held' if all(tm_['held']) else ('held in part' if any(tm_['held']) else 'not determined: set with the other two'),
                     100 * q['brighter_behind_share']))
            if q.get('without_your_statement'):
                w_ = q['without_your_statement']
                print('      without your statement (%s) the photos give reflectance %s, straight through %s, diffusely %s: F %.4g against %.4g with it '
                      '(the statement is kept)' % ('diffusing' if q['diffusing'] else 'sheer', np.round(w_['reflectance_a'], 3).tolist(),
                                                   np.round(w_['tau_s'], 3).tolist(), np.round(w_['tau_d'], 3).tolist(), w_['F'], w_['F_with_it']))
        if rep['no_information_labels']:
            print('   no information on: %s (frozen; the evidence does not see them)' % rep['no_information_labels'])
        for wk in rep['weakest']:
            print('   weakest (noise): %s (error %.1f steps)' % (wk['combination'], wk['se_in_steps']))
        for wk in rep['weakest_groups']:
            print('   weakest (sources): %s (error %.1f steps)' % (wk['combination'], wk['se_in_steps']))
        sf = rep['score_fixed']
        print('   F with the start\'s scales (comparable): groups %.6g -> %.6g, lamps %.6g -> %.6g, curtains %.6g -> %.6g, total %.6g -> %.6g'
              % (sf['start']['groups'], sf['end']['groups'], sf['start']['lamps'], sf['end']['lamps'], sf['start']['curtains'],
                 sf['end']['curtains'], sf['start']['total'], sf['end']['total']))
        if rep['constraints']:
            print('   set by a bound, not by the photos: %s' % '; '.join(rep['constraints']))
        for nm, rows_ in rep['profile'].items():
            print('   profile of %s strength (others held; F with the start\'s scales):' % nm)
            for r_ in rows_:
                if 'total' in r_:
                    print('      %s: groups %.6g  lamps %.6g  curtains %.6g  total %.6g' % (
                        ('x%.2f' % r_['factor']) if 'factor' in r_ else ('at strength %.4g (grey)%s' % (
                            r_['strength'][0], '' if r_.get('adds') is None else ', adding %.0f%% to the light at the uniform regions' % (100 * r_['adds']))),
                        r_['groups'], r_['lamps'], r_['curtains'], r_['total']))
        for q in rep['support']:
            bn = q['blocked_near']
            print('   support %-14s share %6.2f%%%s  removing it: F %+.4g (z %.1f)%s' % (q['light'], 100 * q['share'],
                  ' (negative: behind a translucent sheet this light reaches the evidence less than the sheet\'s photo suggests)' if q['share'] < 0 else '',
                  q['dF_remove'], q['z_remove'],
                  '' if bn is None else '; its light blocked right next to it: %.0f%% within 1%%, %.0f%% within 10%% of its distance %.2f'
                  % (100 * bn['within_1pct'], 100 * bn['within_10pct'], bn['distance'])))
        for q in rep['params']:
            ln_ = q.get('linear') if q['param'] == 'x' else None
            if ln_ is not None and not ln_['seen']:
                print('   %-14s x          %s  its light reaches none of the evidence: the evidence says nothing about its strength '
                      '(the value is where it started or stopped, not a measurement)' % (q['light'], np.round(q['value'], 4).tolist()))
            elif ln_ is not None and ln_['undecided']:
                print('   %-14s x          %s  the evidence does not tell this light from none: its error in its own units is +- %s per '
                      'channel (inf: no evidence in that channel), so 0 and strengths up to about %s fit alike. The value is where the '
                      'fit stopped, not a measurement, and "not needed" does not follow: the photos cannot say. See its profile; '
                      'carried by ~%s sources' % (
                          q['light'], np.round(q['value'], 4).tolist(), ['%.3g' % v_ for v_ in ln_['se']], ['%.3g' % v_ for v_ in ln_['upper']],
                          np.round(q['groups_carrying'], 1).tolist()))
            elif ln_ is not None and ln_['open']:
                print('   %-14s x          %s  (change x%s; the uniform regions and sheets alone do not tell it from none (in its own '
                      'units +- %s); its marked patch holds it: clipped there, the photo is a lower bound for its radiance, and without '
                      'the light the lamps\' F is %.4g against %.4g; carried by ~%s sources)' % (
                          q['light'], np.round(q['value'], 4).tolist(), np.round(np.exp(q['delta']), 3).tolist(), ['%.3g' % v_ for v_ in ln_['se']],
                          ln_['F_at_0']['lamps'], sf['end']['lamps'], np.round(q['groups_carrying'], 1).tolist()))
            elif q['param'] == 'x':      # strengths are fitted in log: their changes and errors are factors
                print('   %-14s %-10s %s  (change x%s; error: noise x/%s, over sources x/%s; carried by ~%s sources)' % (
                    q['light'], q['param'], np.round(q['value'], 4).tolist() if q['value'] is not None else '',
                    np.round(np.exp(q['delta']), 3).tolist(), np.round(np.exp(q['se_delta']), 3).tolist(),
                    np.round(np.exp(q['se_groups']), 3).tolist(), np.round(q['groups_carrying'], 1).tolist())
                    + ('' if ln_ is None else ' (in its own units +- %s)' % ['%.3g' % v_ for v_ in ln_['se']]))
            else:
                print('   %-14s %-10s %s  (change %s; error: noise +- %s, over sources +- %s, in the fit\'s units; carried by ~%s sources)' % (
                    q['light'], q['param'], np.round(q['value'], 4).tolist() if q['value'] is not None else '',
                    np.round(q['delta'], 4).tolist(), np.round(q['se_delta'], 4).tolist(), np.round(q['se_groups'], 4).tolist(),
                    np.round(q['groups_carrying'], 1).tolist()))
            if q['only_group']:
                print('      only one source sees part of it: %s' % q['only_group'])
            for t in q['top_groups'][:2]:
                print('      %-28s share %s, without it %s' % (t['group'][:28], np.round(t['share'], 2).tolist(),
                                                              np.round(t['shift_without'], 4).tolist()))
    return rep
