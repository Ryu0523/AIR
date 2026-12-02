"""lptk6 material fit (STEP24 sections 六, 十二-十四; STEP25). STEP19 mat4's two stages, changed as decided:
- one continuous model for every unit: per texel a diffuse value a >= 0; per unit (an agent region) a dielectric layer
  of normal reflectance F0 in [0, F0_MAX] and a metal layer of weight m in [0, mmax] with colour b = m c, 0 <= b <= m
  (mat4's "metal + diffuse" model alone; no choice between models, no BIC);
- no F0 prior, no lower bound on a metal's colour, no shrinkage (the regions have no hierarchy);
- stage 1: 32 rays per observation from the log-uniform proposal; roughness by a scan and a golden section, at each
  roughness the lower of two starts (both layers at their F0; the dielectric layer alone with its strength in closed
  form), F0 again at the final roughness; stage 2 (units with a highlight layer): 128 rays from the same log-uniform
  proposal for the roughness searched again around stage 1's (32 rays leave it low; a proposal centred on one roughness
  pulls the search toward it), then 128 rays half centred on the roughness found for F0 and the layers (STEP24 section
  十二: 64 rays left F0 ~10% low);
- the agent's facts as tendencies (mat5, 11-07): among the solutions the photos cannot tell from the best (loss rise
  within the 95% threshold of one parameter, calibrated per unit with texels as clusters), the one furthest toward the
  fact: metal = True / False -> m toward 1 / 0; finish 'matte' -> F0 toward 0; 'polished' -> roughness toward the
  resolution bound; glass -> F0 = F0_GLASS and the roughness toward the bound. The bound if allowed, else regula falsi
  to the edge and a contradiction in the report. Metal facts are tendencies only (their contradiction check, which
  compared models with different numbers of per-texel values, is not used: STEP22_TESTPLAN, three checks C).
Outputs per unit roughness, F0, m, metal colour, the facts' report; per texel the diffuse value and albedo, and the
highlight of each observation.
"""
import math, time, os
import numpy as np
import torch

import mat4
from mat4 import (DEV, F0_MAX, ALPHA_SCAN, GOLDEN_F0_STEPS, trace, integrals, node_integrals, f0_nodes, f0_weights,
                  lobe_E, lobe_Fbar, ms_scale, favg_diel, _reduce_f0, _unit_variance, _seg_median, _obs, _unit_chunks)

N1, N2, N_LIGHT = 32, 128, 32      # rays per observation in the two stages, light samples per texel (work / noise)
N2_FIT = int(os.environ.get('MAT6_N2_FIT', 512))   # rays per observation where stage 2 fits a unit's shared highlight parameters: the noise of
                                   # the model highlight makes the fitted strength too low by its reliability (STEP26 section
                                   # 32: x 0.78 / 0.94 / 0.99 at 32 / 128 / 512 rays), so the rays go to the observations and
                                   # the sample is made smaller by the same factor: the same number of rays (work / noise)
CHI2_1_95 = 3.841458820694124      # 95% quantile of chi^2 with 1 dof (confidence level chosen by the user, 11-06)
QH = 0.5 * CHI2_1_95               # the same in loss units (half the squared standardised residuals)
N_SECANT = 8                       # regula falsi steps toward a fact's edge at most (work bound)
FIT_CAP = 60_000                   # texels of one unit used to fit its shared highlight parameters (work / memory bound:
                                   # the parameters are a handful of numbers; every other texel gets its diffuse value at them)
STAGE2_SCAN = 5                    # stage 2's roughness scan: points over +-2 steps (STEP21; work)
STAGE2_STEP = math.log(1e3) / (ALPHA_SCAN - 1)   # one step of stage 1's grid over [1e-3, 1] in log alpha (STEP21's scan step)
F0_GLASS = 0.04                    # common glass (IOR 1.5): physical data, the glass fact's F0
PB = (torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float64), 1e6)   # m, b nearly free (numerical, as mat4 _MB_PRIOR)


def _mb_solve(N, r, yy, sc2, mmax, m_fix=None):
    """theta = (m, b_rgb) at a fixed F0: mat4._mb_exact (exact bounded least squares, 0 <= m <= mmax, 0 <= b <= m), or
    with m held at m_fix (nu,) each b its unconstrained value clipped to [0, m]. Returns theta (nu,4), loss (nu,)."""
    if m_fix is None:
        th, loss, _ = mat4._mb_exact(N, r, yy, sc2, mmax)
        return th, loss
    pm = PB[0].to(DEV); pv = PB[1]
    s2 = sc2.double()
    A = N.double() / s2[:, None, None] + torch.eye(4, dtype=torch.float64, device=DEV) / pv
    c = r.double() / s2[:, None] + pm / pv
    m = torch.minimum(m_fix.double().clamp(min=0), mmax.double().clamp(0, 1))
    Acc = torch.stack([A[:, 1, 1], A[:, 2, 2], A[:, 3, 3]], 1); Acm = A[:, 1:, 0]; bc = c[:, 1:]
    b = ((bc - Acm * m[:, None]) / Acc).clamp(min=0)
    b = torch.minimum(b, m[:, None])
    th = torch.cat([m[:, None], b], 1)
    q = (yy.double() - 2 * (th * r.double()).sum(1) + torch.einsum('uj,ujk,uk->u', th, N.double(), th)) / s2
    loss = 0.5 * q + 0.5 * (((th - pm) ** 2) / pv).sum(1)
    return th.float(), loss.float()


def fit_units(model, rows, units, stage, facts=None, la_c=None, F0_start=None, n_env=N1, n_light=N_LIGHT, emit_x=None,
              seed=31, E=None):
    """the texels of whole units (rows sorted by unit). stage 1: log-uniform proposal, roughness search; stage 2: rays
    from the log-uniform proposal (128), the roughness searched again around la_c, then rays half centred on the
    roughness found for F0 and the layers. facts: {unit id: facts dict}.
    Facts: metal = True / False holds m at mmax / 0 through the whole fit (mat5); at the end m free is compared at the
    same roughness, and if the photos fit clearly better (loss rise above the calibrated 95% threshold) m moves from
    the fact toward the photos' best until the rise is within it (a contradiction is reported). glass holds F0 at
    F0_GLASS. Then finish 'matte' moves F0 toward 0, 'polished' / glass the roughness toward the resolution bound,
    each within the calibrated threshold. Returns a dict of per-unit and per-observation results."""
    S = model.S
    t0 = time.time()
    G = _obs(S, rows)
    nt = G.nt; t_ = G.t_t
    uu, uinv = np.unique(units, return_inverse=True)
    nu = len(uu)
    unit_t = torch.as_tensor(uinv, device=DEV)
    uo = unit_t[t_]
    valid = ~G.sat_t
    vw = valid.float() * G.wf_t
    I = G.I_t
    mo = G.cos_o
    F0c = mat4.f0_prior()[0]                 # reference F0 of the integrals' precompute only (no prior)
    nd = f0_nodes(); J = len(nd['F0'])
    la_unit0 = torch.full((nu,), math.log(0.25), device=DEV) if la_c is None else la_c
    a_c = la_unit0.exp()[unit_t]
    a0 = torch.full((nt,), 1e-3, device=DEV)
    beta = 0.0                               # stage 1, and stage 2's first pass: the log-uniform proposal
    a1 = None
    if stage == 2:
        # stage 2's search pass: the log-uniform proposal over exactly the range searched (stage 1's roughness +-2 of
        # its grid steps): every roughness in it gets about the same Monte Carlo noise (a fair comparison), denser
        # than the whole [1e-3, 1] (less noise); the resolution bound and 1 limit it
        lo_s = (la_unit0 - 2 * STAGE2_STEP).clamp(min=math.log(1e-3)); hi_s = (la_unit0 + 2 * STAGE2_STEP).clamp(max=0.0)
        a0 = lo_s.exp()[unit_t]; a1 = hi_s.exp()[unit_t]
    R = trace(model, G, a_c, beta, a0, n_env, n_light, seed + 7 * stage, emit_x=emit_x, a1=a1)
    res_u = _seg_median(R['res_hit'], uo, nu).nan_to_num(0.0)
    res_u = torch.maximum(res_u, torch.full_like(res_u, 1.0 / float(S.f)))
    lo_u = torch.log((0.5 * res_u).clamp(1e-3, 0.5))           # the roughness the photos can resolve, as mat4
    st = {'sc2': torch.ones(nu, device=DEV), 'w': vw[:, None].expand(-1, 3).clone(), 'c': torch.full((nu, 3), 0.9, device=DEV)}
    Eg = None if E is None else torch.as_tensor(E, dtype=torch.float32, device=DEV).clamp(min=1e-9)     # (nt,3)
    nobs_u = torch.zeros(nu, device=DEV).index_add_(0, uo, 3 * (vw > 0).float())
    one = torch.ones(nu, device=DEV)
    zero = torch.zeros(nu, device=DEV)
    nan = torch.full((nu,), float('nan'), device=DEV)
    facts = facts or {}
    fu = [facts.get(int(u), {}) or {} for u in uu]
    tgt = torch.tensor([0.0 if f.get('metal') is False else (1.0 if f.get('metal') is True else float('nan')) for f in fu], device=DEV)
    held = torch.isfinite(tgt)
    glass = torch.tensor([bool(f.get('glass')) for f in fu], device=DEV)
    nodiff = held & (tgt > 0)

    def parts_at(F0u, la_u, Sdn=None, S01=None, ex=None):
        alo = la_u.exp()[uo]
        F0o = F0u[uo]
        if ex is not None:
            Sd, S0, S1 = ex
        elif Sdn is None:
            Sd, S0, S1, _ = integrals(G, R, alo, F0o)
        else:
            Sd = torch.einsum('ocj,oj->oc', Sdn, f0_weights(F0u)[uo]); S0, S1 = S01
        E_, Ea = lobe_E(mo, alo)
        sd_ = ms_scale(E_, Ea, favg_diel(F0u)[uo])
        sm_ = ms_scale(E_[:, None], Ea[:, None], (st['c'] + (1 - st['c']) / 21)[uo])
        Wd = 1 - lobe_Fbar(mo, alo, F0o)
        # STEP26: a region the agent says is metal has no diffuse layer: with W_d = 0 the per-texel diffuse value drops
        # out of the reduction (_reduce_f0 then eliminates nothing), so the photos must be explained by the metal layer
        # alone and its colour is fitted against the whole photo, not against what a free diffuse value leaves over
        Wd = torch.where(nodiff[uo], torch.zeros_like(Wd), Wd)
        return Sd, S0, S1, Wd, sd_, sm_, alo

    def solve(F0u, la_u, Sdn=None, S01=None, ex=None, m_fix=None, hold=True, full=False):
        """the layers at the units' F0 and roughness. m is held at m_fix where it is finite, else (hold) at the metal
        facts' targets, else free (exact bounded solve). mmax: the diffuse a metal leaves, (1 - m) E >= a in every
        channel for the bulk (median) of the unit's texels (as mat4, per channel)."""
        P = parts_at(F0u, la_u, Sdn, S01, ex)
        Sd, S0, S1, Wd, sd_, sm_, alo = P
        Hd = sd_[:, None] * Sd
        N, r, yy, proj = _reduce_f0(G, unit_t, nu, I, st['w'], Wd, Hd, S0, S1, sm_)
        mmax = one
        th, loss = _mb_solve(N, r, yy, st['sc2'], one)
        if Eg is not None:
            Xb, yb = proj[0], proj[1]
            tht = th[unit_t]
            a_m = (yb - Xb[..., 0] * tht[:, :1] - Xb[..., 1] * tht[:, 1:]).clamp(min=0)
            mmax = (1 - _seg_median((a_m / Eg).amax(1), unit_t, nu)).clamp(0, 1).nan_to_num(1.0)
            over = th[:, 0] > mmax + 1e-6
            if over.any():
                thc, lossc = _mb_solve(N, r, yy, st['sc2'], mmax)
                th = torch.where(over[:, None], thc, th); loss = torch.where(over, lossc, loss)
        mf = m_fix if m_fix is not None else (torch.where(held, tgt, nan) if hold else nan)
        fx = torch.isfinite(mf)
        if fx.any():
            thf, lossf = _mb_solve(N, r, yy, st['sc2'], mmax, m_fix=torch.where(fx, mf, zero))
            th = torch.where(fx[:, None], thf, th); loss = torch.where(fx, lossf, loss)
        out = {'th': th, 'loss': loss, 'mmax': mmax}
        if full:
            out.update({'proj': proj, 'parts': P})
        return out

    def texel_loss(o):
        """each texel's share of its unit's loss at o's theta (nt,): the weighted squared residuals / sc2 / 2"""
        Xb, yb, Xr, yr, lev = o['proj']
        tho = o['th'][uo]
        rr = yr - Xr[..., 0] * tho[:, :1] - Xr[..., 1] * tho[:, 1:]
        q = (st['w'] * rr * rr).sum(1) / st['sc2'][uo]
        return 0.5 * torch.zeros(nt, device=DEV, dtype=torch.float64).index_add_(0, t_, q.double())

    cl_t = torch.as_tensor(G.cl, device=DEV)                 # 3D cells of 64 texel cells within a region (STEP19 clusters)
    ncl = int(G.cl.max()) + 1 if len(G.cl) else 0
    cl_unit = torch.zeros(ncl, dtype=torch.int64, device=DEV).index_copy_(0, cl_t, unit_t)

    def calib(lt_b, pts):
        """clustered calibration k = J / H per unit along one direction (Chandler & Bate 2007; mat5 _calib took texels as
        clusters): per texel the loss change at two offsets e1, e2 (pts = [(e (nu,), lt (nt,)), (e, lt)]) gives its
        slope g_t and curvature h_t, summed over 3D cells (gloss4 clusters, STEP19's error bars); H = sum h,
        J = sum over cells (g_c - mean g)^2 n / (n - 1). Calibrated independent noise gives 1. 11-08 bedroom floor:
        with texels as clusters, a residual pattern shared by neighbouring texels (the model's own small errors over a
        surface) made a 3% difference in the residuals count as a loss rise of 1,700 against an allowed 7, so every
        fact was 'contradicted'; cells count such a pattern once per cell."""
        (e1, l1), (e2, l2) = pts
        d1, d2 = l1 - lt_b, l2 - lt_b
        E1, E2 = e1.double()[unit_t], e2.double()[unit_t]
        det = E1 * E2 * (E2 - E1) / 2
        ok = det.abs() > 1e-30
        detc = torch.where(ok, det, torch.ones_like(det))
        g = torch.where(ok, (d1 * E2 * E2 - d2 * E1 * E1) / (2 * detc), torch.zeros_like(d1))
        h = torch.where(ok, (E1 * d2 - E2 * d1) / detc, torch.zeros_like(d1))
        gc = torch.zeros(ncl, device=DEV, dtype=torch.float64).index_add_(0, cl_t, g)
        hc = torch.zeros(ncl, device=DEV, dtype=torch.float64).index_add_(0, cl_t, h)
        n = torch.zeros(nu, device=DEV, dtype=torch.float64).index_add_(0, cl_unit, torch.ones_like(gc))
        H = torch.zeros_like(n).index_add_(0, cl_unit, hc)
        gm = torch.zeros_like(n).index_add_(0, cl_unit, gc) / n.clamp(min=1)
        Jv = torch.zeros_like(n).index_add_(0, cl_unit, (gc - gm[cl_unit]) ** 2) * n / (n - 1).clamp(min=1)
        k = torch.where((H > 0) & (n >= 2), Jv / H.clamp(min=1e-300), torch.full_like(H, float('nan')))
        return k.float()

    def thr_of(k):
        return QH * torch.where(torch.isfinite(k), k, torch.ones_like(k)).clamp(min=1e-3)

    def profile_F0(la_u, Sdn, S01, m_fix=None, hold=True):
        """per unit the F0 of the lowest loss: the nodes scanned (exact there), then a golden section in sqrt(F0)
        between the best node's neighbours (as mat4); glass units keep F0_GLASS. Returns F0 (nu,), loss (nu,), node
        losses (nu, J)"""
        sn = nd['s']
        Ln = torch.zeros((nu, J), device=DEV)
        for j in range(J):
            Ln[:, j] = solve(torch.full((nu,), float(nd['F0'][j]), device=DEV), la_u, Sdn, S01, m_fix=m_fix, hold=hold)['loss']
        jb = Ln.argmin(1)
        fbest = Ln.min(1).values; sbest = sn[jb]
        lo = sn[(jb - 1).clamp(min=0)]; hi = sn[(jb + 1).clamp(max=J - 1)]
        f = lambda s_: solve(s_ * s_, la_u, Sdn, S01, m_fix=m_fix, hold=hold)['loss']
        gr = (math.sqrt(5) - 1) / 2
        xa = hi - gr * (hi - lo); xb = lo + gr * (hi - lo)
        fa, fb = f(xa), f(xb)
        for _ in range(GOLDEN_F0_STEPS):
            left = fa < fb
            nhi = torch.where(left, xb, hi); nlo = torch.where(left, lo, xa)
            nxb = torch.where(left, xa, nlo + gr * (nhi - nlo)); nxa = torch.where(left, nhi - gr * (nhi - nlo), xb)
            fnew = f(torch.where(left, nxa, nxb))
            fa, fb = torch.where(left, fnew, fb), torch.where(left, fa, fnew)
            lo, hi, xa, xb = nlo, nhi, nxa, nxb
        sg = torch.where(fa < fb, xa, xb); fg = torch.minimum(fa, fb)
        u = fg < fbest
        F0b, Lb_ = torch.where(u, sg, sbest) ** 2, torch.where(u, fg, fbest)
        if glass.any():
            Fg = torch.full((nu,), F0_GLASS, device=DEV)
            Lg = solve(Fg, la_u, Sdn, S01, m_fix=m_fix, hold=hold)['loss']
            F0b = torch.where(glass, Fg, F0b); Lb_ = torch.where(glass, Lg, Lb_)
        return F0b, Lb_, Ln

    def loss_m(m_x, la_u, Sdn, S01):
        """the profile over m: m held at m_x, F0 and b re-solved"""
        return profile_F0(la_u, Sdn, S01, m_fix=m_x)[1]

    def rescale(o):
        """each unit's residual variance (moderated, mat4 _unit_variance) and the robust weights from it; the metal
        colour for the metal layer's multiple scattering"""
        Xb, yb, Xr, yr, lev = o['proj']
        tho = o['th'][uo]
        rr = yr - Xr[..., 0] * tho[:, :1] - Xr[..., 1] * tho[:, 1:]
        h = torch.where(vw[:, None] > 0, st['w'] / vw.clamp(min=1e-12)[:, None], torch.zeros_like(st['w']))
        ok = valid[:, None] & (vw[:, None] > 0)
        st['sc2'], st['scale_prior'] = _unit_variance(rr, lev, h, ok, uo, nu, p=6)
        u_ = rr / st['sc2'].sqrt()[uo][:, None]
        st['w'] = torch.where(u_.abs() <= 1.345, torch.ones_like(u_), 1.345 / u_.abs().clamp(min=1e-12)) * vw[:, None]
        mm = o['th'][:, :1]
        st['c'] = torch.where(mm > 1e-6, (o['th'][:, 1:4] / mm.clamp(min=1e-6)).clamp(0, 1), st['c'])

    def toward(x_bound, x_best, evalf, thr, res, Lref):
        """per unit: the value furthest toward x_bound whose loss rise over Lref stays within thr (evalf(x) -> loss
        (nu,)): the bound if allowed, else regula falsi (Illinois) between the bound and the best (mat5 _toward).
        Returns x (nu,), the rise at the bound (nu,)"""
        gB = evalf(x_bound) - Lref - thr
        x = torch.where(gB <= 0, x_bound, x_best)
        lo_, glo, hi_, ghi = x_bound.clone(), gB.clone(), x_best.clone(), -thr.clone()
        need = gB > 0
        side = torch.zeros(nu, device=DEV)
        for _ in range(N_SECANT):
            if not need.any():
                break
            dg = ghi - glo
            xm = hi_ - ghi * (hi_ - lo_) / torch.where(dg.abs() > 1e-30, dg, torch.full_like(dg, -1e-30))
            gm = evalf(xm) - Lref - thr
            okm = need & (gm <= 0)
            x = torch.where(okm, xm, x)
            hi_ = torch.where(okm, xm, hi_); ghi = torch.where(okm, gm, ghi)
            glo = torch.where(okm & (side == -1), 0.5 * glo, glo)
            bad = need & (gm > 0)
            lo_ = torch.where(bad, xm, lo_); glo = torch.where(bad, gm, glo)
            ghi = torch.where(bad & (side == 1), 0.5 * ghi, ghi)
            side = torch.where(okm, torch.full_like(side, -1), torch.where(bad, torch.ones_like(side), side))
            need = need & ((hi_ - lo_).abs() > res)
        return x, gB + thr

    # ---- start: roughness, F0, a first scale from the residuals with no metal layer
    la = torch.maximum(la_unit0, lo_u) if la_c is not None else torch.full((nu,), math.log(0.25), device=DEV)
    F0 = torch.full((nu,), F0c, device=DEV) if F0_start is None else F0_start.clamp(0, F0_MAX)
    F0 = torch.where(glass, torch.full_like(F0, F0_GLASS), F0)
    o = solve(F0, la, m_fix=zero)
    st['sc2'] = (2 * o['loss'] / nobs_u.clamp(min=1)).clamp(min=1e-12)
    Sdn = node_integrals(G, R, la.exp()[uo])
    S01 = integrals(G, R, la.exp()[uo], F0[uo])[1:3]
    for _ in range(3):                                # weights, scales, F0 and layers at the starting roughness
        F0, _, _ = profile_F0(la, Sdn, S01)
        o = solve(F0, la, Sdn, S01, full=True)
        rescale(o)
    it = 0
    F0cv = torch.full((len(G.t),), F0c, device=DEV)
    kmax = F0_MAX / F0c
    F0_d = profile_F0(la, Sdn, S01, m_fix=zero)[0]

    def loss_k(la_u, Sdc, S0_, S1_):
        """the dielectric layer alone (m = 0) with its strength k = F0 / F0c in closed form per unit (k in [0, kmax];
        STEP20 A / STEP21: a roughness search at one F0 drifts along the F0-roughness valley): the per-texel diffuse
        values eliminated, then a one-dimensional least squares at the reference F0c. The diffuse weight W_d and the
        multiple scattering depend on F0: they are taken at the F0 just found and k solved again (twice; 11-08 bedroom
        floor: W_d at the start's F0 0.01 instead of 0.04 is >10% off at its grazing views and pulled the search away
        from the roughness that needs the higher F0). Returns (loss, k)."""
        F0k = F0_d
        w = st['w']
        for _ in range(3):
            _, _, _, Wd, sd_, _, _ = parts_at(F0k, la_u, ex=(Sdc, S0_, S1_))
            Hk = sd_[:, None] * Sdc
            Wd3 = Wd[:, None].expand(-1, 3)
            den = torch.zeros((nt, 3), device=DEV).index_add_(0, t_, w * Wd3 ** 2).clamp(min=1e-20)
            yb = torch.zeros((nt, 3), device=DEV).index_add_(0, t_, w * Wd3 * I) / den
            xb = torch.zeros((nt, 3), device=DEV).index_add_(0, t_, w * Wd3 * Hk) / den
            yr = I - Wd3 * yb[t_]; xr = Hk - Wd3 * xb[t_]
            sxy = torch.zeros(nu, device=DEV).index_add_(0, uo, (w * xr * yr).sum(1))
            sxx = torch.zeros(nu, device=DEV).index_add_(0, uo, (w * xr * xr).sum(1))
            syy = torch.zeros(nu, device=DEV).index_add_(0, uo, (w * yr * yr).sum(1))
            k = (sxy / sxx.clamp(min=1e-30)).clamp(0, kmax)
            F0k = (k * F0c).clamp(0, F0_MAX)
        q = syy - 2 * k * sxy + k * k * sxx
        return 0.5 * q / st['sc2'] + 0.5 * float(((PB[0]) ** 2).sum()) / PB[1], k
    use_d = ~glass & ~(held & (tgt > 0))            # the dielectric start: not for glass (F0 held) nor metal facts

    def ev(la_u):
        """the loss at a roughness: the lower of two starts, both layers at their F0 (metal facts held) and the
        dielectric layer alone with its strength in closed form (STEP19's two models without a choice between them:
        at one F0 the metal layer can stand in for a dielectric highlight, a dark metal, and a search from there alone
        stayed in that basin, 11-08 bedroom floor)"""
        Sdf, S0_, S1_, Sdc = integrals(G, R, la_u.exp()[uo], F0[uo], F0cv)
        lf = solve(F0, la_u, ex=(Sdf, S0_, S1_))['loss']
        ld, _ = loss_k(la_u, Sdc, S0_, S1_)
        return torch.where(use_d, torch.minimum(lf, ld), lf)
    for pas in range(1 if stage == 1 else 2):
        if pas > 0:
            # stage 2's second pass: the rays again, half of them centred on the roughness found (less noise there, so
            # less dilution of F0), no roughness search on them: on rays centred on one roughness, alphas far from it
            # get noisier integrals, their loss is pushed up and the search is pulled toward the centre (STEP21
            # self-check; 11-08 bedroom floor: 0.31 -> 0.33 -> 0.36 over passes centred on the last result, 0.35 on
            # the log-uniform rays, against GT 0.39 / F0 0.04 best where each roughness had its own rays)
            R = None; Sdn = None; S01 = None; torch.cuda.empty_cache()          # the old rays first (memory)
            R = trace(model, G, la.exp()[unit_t], 0.5, torch.full((nt,), 1e-3, device=DEV), n_env, n_light, seed + 7 * stage + 101, emit_x=emit_x)
            Sdn = node_integrals(G, R, la.exp()[uo])
            S01 = integrals(G, R, la.exp()[uo], F0[uo])[1:3]
            F0, _, _ = profile_F0(la, Sdn, S01)
            o = solve(F0, la, Sdn, S01, full=True)
            rescale(o)
            break
        if stage == 1:
            tq = torch.linspace(0, 1, ALPHA_SCAN, device=DEV)
            grid = lo_u[:, None] * (1 - tq[None])                        # lo_u .. 0 in log alpha
        else:
            # stage 2 searches the roughness again around stage 1's (11-08 bedroom floor: stage 1's 32 rays put a
            # wood floor at roughness 0.31 against 0.39 measured at 128 rays, and the metal layer made up for the
            # rest): STAGE2_SCAN points 2 stage-1 grid steps either side (STEP21's scan), then the golden section
            tq = torch.linspace(-2, 2, STAGE2_SCAN, device=DEV)
            grid = (la[:, None] + tq[None] * STAGE2_STEP).clamp(max=0)
            grid = torch.maximum(grid, torch.maximum(lo_u, lo_s)[:, None])
        fg = torch.stack([ev(grid[:, j]) for j in range(grid.shape[1])], 1)
        jb = fg.argmin(1); ar = torch.arange(nu, device=DEV)
        lo = grid[ar, (jb - 1).clamp(min=0)]; hi = grid[ar, (jb + 1).clamp(max=grid.shape[1] - 1)]
        f_scan, x_scan = fg[ar, jb], grid[ar, jb]
        gr = (math.sqrt(5) - 1) / 2
        xa = hi - gr * (hi - lo); xb = lo + gr * (hi - lo)
        fa = ev(xa); fb = ev(xb)
        active = torch.ones(nu, dtype=torch.bool, device=DEV)
        while active.any() and it < 40:
            it += 1
            left = fa < fb
            nhi = torch.where(left, xb, hi); nlo = torch.where(left, lo, xa)
            nxb = torch.where(left, xa, nlo + gr * (nhi - nlo)); nxa = torch.where(left, nhi - gr * (nhi - nlo), xb)
            fnew = ev(torch.where(left, nxa, nxb))
            nfa = torch.where(left, fnew, fb); nfb = torch.where(left, fa, fnew)
            lo = torch.where(active, nlo, lo); hi = torch.where(active, nhi, hi)
            xa = torch.where(active, nxa, xa); xb = torch.where(active, nxb, xb)
            fa = torch.where(active, nfa, fa); fb = torch.where(active, nfb, fb)
            hh = (xb - xa).abs().clamp(min=1e-6)
            bst = torch.minimum(fa, fb)
            kappa = ((fa + fb - 2 * bst) / (0.25 * hh * hh)).clamp(min=0) + 1e-12
            active = active & ((hi - lo) > 1 / kappa.sqrt()) & ((hi - lo) > 1e-3)
        la = torch.where(fa < fb, xa, xb)
        la = torch.where(f_scan < torch.minimum(fa, fb), x_scan, la)
        Sdn = node_integrals(G, R, la.exp()[uo])
        S01 = integrals(G, R, la.exp()[uo], F0[uo])[1:3]
    F0, _, _ = profile_F0(la, Sdn, S01)
    o = solve(F0, la, Sdn, S01, full=True)
    rescale(o)
    F0, Lb, Ln = profile_F0(la, Sdn, S01)
    o = solve(F0, la, Sdn, S01, full=True)
    below = la <= lo_u + 1e-3
    hstep = torch.full((nu,), 0.05, device=DEV)
    fp = ev((la + hstep).clamp(max=0)); fm = ev(la - hstep); f0_ = ev(la)
    kap = (fp + fm - 2 * f0_) / (hstep * hstep)
    la_var = torch.where(kap > 0, 1 / kap.clamp(min=1e-12), torch.full_like(kap, float('inf')))
    spec_stage1 = ((o['th'][:, 0] > 0) | (F0 > 0)).clone()        # before the facts that move F0 / roughness
    rep = [dict() for _ in range(nu)]
    th = o['th']

    def at_m(m_x):
        F0x = profile_F0(la, Sdn, S01, m_fix=m_x)[0]
        return solve(F0x, la, Sdn, S01, m_fix=m_x, full=True)

    def m_calib(o_ref):
        mb = o_ref['th'][:, 0].clone()
        hm = torch.full((nu,), 0.05, device=DEV)
        e1, e2 = _two_offsets(-torch.minimum(hm, mb), torch.minimum(hm, (o_ref['mmax'] - mb).clamp(min=0)), hm)
        return calib(texel_loss(o_ref), [(e1, texel_loss(at_m(mb + e1))), (e2, texel_loss(at_m(mb + e2)))])

    if os.environ.get('MAT6_DEBUG') and held.any():
        def plain(o_):
            Xb, yb, Xr, yr, lev = o_['proj']
            tho = o_['th'][uo]
            rr = yr - Xr[..., 0] * tho[:, :1] - Xr[..., 1] * tho[:, 1:]
            pw = (vw[:, None] * rr * rr).sum(1)
            hw = (st['w'] * rr * rr).sum(1)
            return (torch.zeros(nu, device=DEV).index_add_(0, uo, pw), torch.zeros(nu, device=DEV).index_add_(0, uo, hw))
        Fh, Lh_, _ = profile_F0(la, Sdn, S01)
        oh_ = solve(Fh, la, Sdn, S01, full=True)
        Ff, Lf_, _ = profile_F0(la, Sdn, S01, hold=False)
        of_ = solve(Ff, la, Sdn, S01, hold=False, full=True)
        ph, hh = plain(oh_); pf, hf = plain(of_)
        for i in held.nonzero().squeeze(1).tolist():
            print('[mat6 debug] unit %d alpha %.4f: held m=%.2f F0 %.4f loss %.1f plain %.5g huber %.5g | free m %.3f c %s F0 %.4f loss %.1f plain %.5g huber %.5g | sc2 %.3g'
                  % (int(uu[i]), float(la[i].exp()), float(tgt[i]), float(Fh[i]), float(Lh_[i]), float(ph[i]), float(hh[i]),
                     float(of_['th'][i, 0]), [round(float(x), 3) for x in of_['th'][i, 1:4]], float(Ff[i]), float(Lf_[i]), float(pf[i]), float(hf[i]),
                     float(st['sc2'][i])), flush=True)
    # ---- metal facts: compare with m free at this roughness
    if held.any():
        F0_free, L_free, _ = profile_F0(la, Sdn, S01, hold=False)
        o_free = solve(F0_free, la, Sdn, S01, hold=False, full=True)
        k = m_calib(o_free)
        thr = thr_of(k)
        rise = Lb - L_free
        bad = held & (rise > thr)
        # STEP26: metal or not is the agent's statement and is held (bedroom: a mirror came out as 71% of a dark metal
        # over a white diffuse layer holding a blurred picture of the room). What the photos would prefer is reported
        for i in held.nonzero().squeeze(1).tolist():
            r_ = {'fact': 'metal=%s' % (float(tgt[i]) > 0), 'm_photos_best_at_this_roughness': float(o_free['th'][i, 0]),
                  'm_chosen': float(th[i, 0]), 'loss_rise_of_the_fact': float(rise[i]), 'allowed_rise': float(thr[i]),
                  'calibration_k': float(k[i])}
            if bool(bad[i]):
                r_['contradiction'] = ('the photos fit better with metallic %.3f; the fact is kept (check that this region is %s)'
                                       % (float(o_free['th'][i, 0]), 'metal' if float(tgt[i]) > 0 else 'not metal'))
            rep[i].setdefault('facts', []).append(r_)
        hold_m = torch.where(held, tgt, nan)
    else:
        hold_m = nan.clone()
    # units without a metal fact: the range of m the photos allow (the report says whether they decide metal or not)
    free_u = ~held
    if free_u.any():
        k = m_calib(o)
        thr = thr_of(k)
        mb = th[:, 0].clone()
        f_m = lambda x: loss_m(x, la, Sdn, S01)
        m_lo, _ = toward(zero.clone(), mb, f_m, thr, 1e-3, o['loss'])
        m_hi, _ = toward(o['mmax'].clone(), mb, f_m, thr, 1e-3, o['loss'])
        for i in free_u.nonzero().squeeze(1).tolist():
            rep[i]['metallic_range_photos_allow'] = [round(float(m_lo[i]), 4), round(float(m_hi[i]), 4)]
            rep[i]['metal_or_not_decided_by_photos'] = bool(float(m_hi[i]) < 0.5 or float(m_lo[i]) >= 0.5)

    def sol(F0u, la_u, Sdn_=None, S01_=None, ex=None, full=False):
        return solve(F0u, la_u, Sdn_, S01_, ex=ex, m_fix=hold_m, full=full)
    # ---- finish 'matte': F0 toward 0
    msel = torch.tensor([f.get('finish') == 'matte' and not f.get('glass') for f in fu], device=DEV)
    if msel.any():
        Lref = sol(F0, la, Sdn, S01)['loss']
        sb = F0.sqrt()
        s_n = nd['s']
        jb = Ln.argmin(1)
        e1 = (s_n[(jb - 1).clamp(min=0)] - sb); e1 = (sb + e1).clamp(min=0) - sb
        e2 = s_n[(jb + 1).clamp(max=J - 1)] - sb
        e1, e2 = _two_offsets(e1, e2, torch.full_like(sb, 0.5 * float(s_n[1] - s_n[0])))
        o_ref = sol(F0, la, Sdn, S01, full=True)
        kF = calib(texel_loss(o_ref), [(e1, texel_loss(sol((sb + e1).clamp(min=0) ** 2, la, Sdn, S01, full=True))),
                                         (e2, texel_loss(sol((sb + e2).clamp(min=0) ** 2, la, Sdn, S01, full=True)))])
        thrF = thr_of(kF)
        res_s = (s_n[1] - s_n[0]) * (1 - (math.sqrt(5) - 1) / 2) ** GOLDEN_F0_STEPS
        s_new, rise_b = toward(zero.clone(), sb, lambda x: sol(x * x, la, Sdn, S01)['loss'], thrF, res_s, Lref)
        F0_new = torch.where(msel, s_new ** 2, F0)
        for i in msel.nonzero().squeeze(1).tolist():
            r_ = {'fact': 'finish=matte', 'F0_photos_best': float(F0[i]), 'F0_chosen': float(F0_new[i]),
                  'loss_rise_at_bound': float(rise_b[i]), 'allowed_rise': float(thrF[i]), 'calibration_k': float(kF[i])}
            if float(rise_b[i]) > float(thrF[i]):
                r_['contradiction'] = 'the photos ask for a highlight layer: F0 at least %.4f' % float(F0_new[i])
            rep[i].setdefault('facts', []).append(r_)
        F0 = F0_new
        o = sol(F0, la, Sdn, S01, full=True)
        th = o['th']
    # ---- polished, glass: the roughness toward the resolution bound (integrals at each tried roughness)
    psel = torch.tensor([f.get('finish') == 'polished' or bool(f.get('glass')) for f in fu], device=DEV)
    psel = psel & (la > lo_u + 1e-3) & ((th[:, 0] > 0) | (F0 > 0))     # a roughness exists only with a highlight layer
    if psel.any():
        Lref = sol(F0, la, Sdn, S01)['loss']
        hs = torch.full((nu,), 0.1, device=DEV)
        ea, eb = _two_offsets(-torch.minimum(hs, la - lo_u), torch.minimum(hs, -la), hs)

        def ev_full(la_u):
            Sd1, S0_, S1_, _ = integrals(G, R, la_u.exp()[uo], F0[uo])
            return sol(F0, la_u, ex=(Sd1, S0_, S1_), full=True)
        ka = calib(texel_loss(sol(F0, la, Sdn, S01, full=True)), [(ea, texel_loss(ev_full(la + ea))), (eb, texel_loss(ev_full(la + eb)))])
        thra = thr_of(ka)
        la_new, rise_b = toward(lo_u.clone(), la.clone(), lambda x: ev_full(x)['loss'], thra, 1e-3, Lref)
        la_new = torch.where(psel, la_new, la)
        for i in psel.nonzero().squeeze(1).tolist():
            r_ = {'fact': 'polished' if not fu[i].get('glass') else 'glass: the smallest roughness', 'alpha_photos_best': float(la[i].exp()),
                  'alpha_chosen': float(la_new[i].exp()), 'alpha_resolution': float(lo_u[i].exp()),
                  'loss_rise_at_bound': float(rise_b[i]), 'allowed_rise': float(thra[i]), 'calibration_k': float(ka[i])}
            if float(rise_b[i]) > float(thra[i]):
                r_['contradiction'] = 'the photos ask for a rougher surface: alpha at least %.4f' % float(la_new[i].exp())
            rep[i].setdefault('facts', []).append(r_)
        la = la_new
        Sdn = node_integrals(G, R, la.exp()[uo])
        S01 = integrals(G, R, la.exp()[uo], F0[uo])[1:3]
        o = sol(F0, la, Sdn, S01, full=True)
        th = o['th']
        below = la <= lo_u + 1e-3
    # final: the exact Fresnel at the chosen F0 (the node spline only located it)
    Sd1, S0_, S1_, _ = integrals(G, R, la.exp()[uo], F0[uo])
    o = sol(F0, la, ex=(Sd1, S0_, S1_), full=True)
    th = o['th']
    Sd, S0, S1, Wd, sd_, sm_, alo = o['parts']
    Xb, yb = o['proj'][0], o['proj'][1]
    tht = th[unit_t]
    a = (yb - Xb[..., 0] * tht[:, :1] - Xb[..., 1] * tht[:, 1:]).clamp(min=0)          # per texel diffuse value
    m_o = th[uo, 0]; b_o = th[uo, 1:4]
    H = (1 - m_o)[:, None] * sd_[:, None] * Sd + sm_ * (b_o * S0 + m_o[:, None] * S1)  # each observation's highlight
    wv = vw[:, None].expand(-1, 3)
    hs_num = torch.zeros(nu, device=DEV).index_add_(0, uo, (wv * H).sum(1))
    hs_den = torch.zeros(nu, device=DEV).index_add_(0, uo, (wv * I).sum(1))
    hshare = hs_num / hs_den.clamp(min=1e-12)                                        # share of the photos the highlight makes
    for i in range(nu):
        rep[i].update({'unit': int(uu[i]), 'alpha': float(la[i].exp()), 'roughness': float(la[i].exp().sqrt()), 'F0': float(F0[i]),
                       'metallic': float(th[i, 0]), 'metal_colour': [round(float(x), 4) for x in (th[i, 1:4] / th[i, :1].clamp(min=1e-6)).clamp(0, 1)],
                       'alpha_below_resolution': bool(below[i]), 'alpha_resolution': float(lo_u[i].exp()),
                       'log_alpha_sd': math.sqrt(float(la_var[i])) if math.isfinite(float(la_var[i])) else None,
                       'texels': int((unit_t == i).sum()), 'stage': stage, 'highlight_share_of_photo': round(float(hshare[i]), 5)})
    return {'G': G, 'units': uu, 'unit_t': unit_t, 'la': la, 'F0': F0, 'th': th, 'a': a, 'H': H, 'rep': rep,
            'mmax': o['mmax'], 'seconds': time.time() - t0, 'iters': it, 'spec_stage1': spec_stage1}


def _two_offsets(e1, e2, h):
    """two offsets for a calibration: one on each side, or both on the side that exists when the best sits at a bound
    (e1 or e2 zero): then h and 2h on that side"""
    z1, z2 = e1.abs() < 1e-9, e2.abs() < 1e-9
    side = torch.where(z1, torch.ones_like(h), -torch.ones_like(h))
    a1 = torch.where(z1 | z2, side * h, e1)
    a2 = torch.where(z1 | z2, side * 2 * h, e2)
    return a1, a2


BETA_AT = float(os.environ.get('LP_BETA_AT', 1.0))     # diffuse_at: the share of the environment rays drawn from the unit's own lobe


def _diffuse_lsq(nt, t_, vw, Wd, I, H, floor=True):
    """per texel and channel the weighted least squares of photo - highlight on W_d (weights vw: the fusion's pixel
    shares, 0 for a clipped observation), at least 0 (floor)"""
    W3 = (vw * Wd)[:, None].expand(-1, 3).double()
    num = torch.zeros((nt, 3), dtype=torch.float64, device=DEV).index_add_(0, t_, W3 * (I - H).double())
    den = torch.zeros((nt, 3), dtype=torch.float64, device=DEV).index_add_(0, t_, W3 * Wd[:, None].double())
    a = torch.where(den > 0, num / den.clamp(min=1e-300), torch.zeros_like(num)).float()
    return a.clamp(min=0) if floor else a


def code_variance(I):
    """the rounding variance (grey, linear units) of a photo value I (n, 3) stored as 8-bit sRGB codes: per channel the
    width of its code's interval squared / 12 (a value uniform in the interval), the mean of the three channels / 3
    (the variance of their mean). An observation averaged over several pixels has less: this is its upper bound."""
    x = I.clamp(min=0, max=1)
    s = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-12) ** (1 / 2.4) - 0.055)
    dec = lambda c: torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    w = dec((s + 0.5 / 255).clamp(max=1)) - dec((s - 0.5 / 255).clamp(min=0))
    return (w ** 2 / 12).mean(1) / 3


def diffuse_wls(nt, t_, vw, Wd, I, H, ex, stats=False):
    """per texel and channel the diffuse value as _diffuse_lsq, each observation of a unit with a highlight layer
    weighted by its pixel share / its variance: the Monte Carlo variance of the environment rays' part of its
    highlight (mat4.integrals var; the lights' samples' variance is not in the weight: it comes from the samples the
    weight multiplies, and a weight must not) plus the rounding of the photo's code (code_variance). With unequal, known
    variances this is the least squares that has the smallest error and no bias; in effect a texel is read from the
    views in which it reflects least (a floor seen in ten views, three of them into a window's reflection: the three
    carry 12 times the noise, and whatever the highlight model misses there). No neighbours are involved and no
    texture is touched. (Why not by borrowing the highlight between neighbours: STEP26 notes 12-01, T9b.)
    The weight must not come from the rays the value comes from (rays that missed a bright spot give a low highlight
    and a low variance: the high diffuse values would weigh most): the first half of the environment rays is weighted
    by the second half's variance and the other way round (ex['half'], mat4.integrals: independent rays; half a
    half's variance is what all the rays' mean would have), and the two results are averaged. Without halves: the
    variance of the same rays. Observations of units without a highlight layer keep the pixel share alone.
    stats: also, per texel, what the allocation of more rays needs (fit_materials): the Monte Carlo variance of the
    diffuse value (grey; the weights' linear propagation of each observation's variance), the mean photo value (grey)
    under the same weights, and the number of observations that count."""
    spec = ex['spec']
    q2 = code_variance(I)
    wt = lambda V: torch.where(spec, vw / (q2 + V).clamp(min=1e-30), vw)
    if ex.get('half') is None:
        a = _diffuse_lsq(nt, t_, wt(ex['vH']), Wd, I, H)
    else:
        Ea, Va, Vb = ex['half']
        Eb = 2 * (H - ex['HL']) - Ea
        a1 = _diffuse_lsq(nt, t_, wt(0.5 * Vb), Wd, I, ex['HL'] + Ea, floor=False)
        a2 = _diffuse_lsq(nt, t_, wt(0.5 * Va), Wd, I, ex['HL'] + Eb, floor=False)
        a = (0.5 * (a1 + a2)).clamp(min=0)
    if not stats:
        return a
    w = wt(ex['vH']).double()
    z = lambda: torch.zeros(nt, dtype=torch.float64, device=DEV)
    den = z().index_add_(0, t_, w * Wd.double() ** 2)
    var = z().index_add_(0, t_, (w * Wd.double()) ** 2 * (ex['vH'] + ex['vL']).double()) / den.clamp(min=1e-300) ** 2
    sw = z().index_add_(0, t_, w)
    ib = z().index_add_(0, t_, w * I.mean(1).double()) / sw.clamp(min=1e-300)
    cnt = z().index_add_(0, t_, (w > 0).double())
    ok = (den > 0) & (sw > 0)
    return a, torch.where(ok, var, torch.zeros_like(var)).float(), torch.where(ok, ib, torch.zeros_like(ib)).float(), cnt.float()


def diffuse_at(model, rows, units, par, n_env=N2, n_light=N_LIGHT, emit_x=None, seed=31, var=False):
    """per texel the diffuse value at fixed highlight parameters of its unit (par: per region 'alpha', 'F0', 'm', 'b'),
    for texels that were not in their unit's fit sample: rays drawn from the unit's own lobe (BETA_AT: the roughness
    is fixed here, and with the lobe that is integrated as the proposal the weight of a ray no longer varies with the
    lobe; the passes that fit the roughness draw half their rays from a range of roughness, and until 2026-12-01 so
    did this one), the exact Fresnel at its F0, then per texel and channel the weighted least squares of photo - highlight on
    W_d (weights: the fusion's pixel shares), at least 0. A unit with no highlight layer needs no rays (highlight 0,
    W_d = 1). Returns a (k,3) and each observation's highlight H with the GroupObs. var: also, per observation, the
    part of H that the explicit lights' samples give ('HL'), the Monte Carlo variances of the environment rays' part
    and of the lights' part ('vH', 'vL'; grey; mat4.integrals var), the two halves of the environment rays ('half':
    the first half's part of H and the variances of the two halves' means, or None), W_d, the weight vw and whether
    its unit has a highlight layer ('spec'): what fit_materials needs to borrow the highlights between neighbours and
    solve again."""
    S = model.S
    G = _obs(S, rows)
    nt = G.nt; t_ = G.t_t
    uu, uinv = np.unique(units, return_inverse=True)
    unit_t = torch.as_tensor(uinv, device=DEV); uo = unit_t[t_]
    vw = (~G.sat_t).float() * G.wf_t
    I = G.I_t; mo = G.cos_o
    al_u = torch.as_tensor(np.asarray(par['alpha'])[uu], dtype=torch.float32, device=DEV)
    F0_u = torch.as_tensor(np.asarray(par['F0'])[uu], dtype=torch.float32, device=DEV)
    m_u = torch.as_tensor(np.asarray(par['m'])[uu], dtype=torch.float32, device=DEV)
    b_u = torch.as_tensor(np.asarray(par['b'])[uu], dtype=torch.float32, device=DEV).reshape(-1, 3)
    spec = ((m_u > 0) | (F0_u > 0))[uo]
    H = torch.zeros((len(G.t), 3), device=DEV)
    Wd = torch.ones(len(G.t), device=DEV)
    vH = torch.zeros(len(G.t), device=DEV); vL = torch.zeros(len(G.t), device=DEV); HL = torch.zeros((len(G.t), 3), device=DEV)
    half = None
    if bool(spec.any()):
        R = trace(model, G, al_u[unit_t], BETA_AT, torch.full((nt,), 1e-3, device=DEV), n_env, n_light, seed + 211, emit_x=emit_x)
        alo = al_u[uo]; F0o = F0_u[uo]
        E_, Ea = lobe_E(mo, alo)
        sd_ = ms_scale(E_, Ea, favg_diel(F0_u)[uo])
        c = torch.where(m_u[:, None] > 0, (b_u / m_u[:, None].clamp(min=1e-6)).clamp(0, 1), torch.full_like(b_u, 0.9))
        sm_ = ms_scale(E_[:, None], Ea[:, None], (c + (1 - c) / 21)[uo])
        mo_ = m_u[uo]; bo_ = b_u[uo]
        if var:
            R['keep_j'] = True
            Sd, S0, S1, _, vx = integrals(G, R, alo, F0o, var=((1 - mo_) * sd_, sm_ * bo_, sm_ * mo_[:, None]))
            vH = torch.where(spec, vx['v_env'], vH); vL = torch.where(spec, vx['v_lights'], vL)
            HL = torch.where(spec[:, None], vx['lights'], HL)
            if vx['env_a'] is not None:
                z1 = torch.zeros_like(vH)
                half = (torch.where(spec[:, None], vx['env_a'], torch.zeros_like(HL)), torch.where(spec, vx['v_a'], z1), torch.where(spec, vx['v_b'], z1))
            vx = None
        else:
            Sd, S0, S1, _ = integrals(G, R, alo, F0o)
        R = None
        H = (1 - mo_)[:, None] * sd_[:, None] * Sd + sm_ * (bo_ * S0 + mo_[:, None] * S1)
        H = torch.where(spec[:, None], H, torch.zeros_like(H))
        Wd = torch.where(spec, 1 - lobe_Fbar(mo, alo, F0o), Wd)
    a = _diffuse_lsq(nt, t_, vw, Wd, I, H)
    a = torch.where((m_u[unit_t] >= 1)[:, None], torch.zeros_like(a), a)     # a metal (m = 1) has no diffuse layer
    if var:
        return a, H, G, {'vH': vH, 'vL': vL, 'HL': HL, 'Wd': Wd, 'vw': vw, 'spec': spec, 'half': half}
    return a, H, G


def fit_materials(model, rows, E, facts=None, emit_x=None, quiet=False, chunk_texels=60_000, n1=N1, n2=N2, n_light=N_LIGHT,
                  seed=31, n2_fit=N2_FIT):
    """every texel's material, units = regions (S.part_row). facts: {region id: facts}. Stage 1 for all units, stage 2
    for those with a highlight layer (metal layer or F0 > 0), the facts applied in each unit's last stage. Returns
    per-texel arrays (numpy), the per-region parameters and reports."""
    t0 = time.time()
    S = model.S
    rows = np.asarray(rows); k = len(rows)
    mat4._tables()
    part = S.part_row[rows].astype(np.int64)
    order = np.argsort(part, kind='stable')
    rs, ps = rows[order], part[order]
    Es = np.asarray(E)[order]
    # the fit sample: every texel of a unit up to FIT_CAP, else FIT_CAP of them at random (seeded by the unit)
    in_fit = np.ones(k, bool)
    u_all, st_all, cnt_all = np.unique(ps, return_index=True, return_counts=True)
    for u_, s_, c_ in zip(u_all, st_all, cnt_all):
        if c_ > FIT_CAP:
            pick = np.random.default_rng(int(u_) + 1).choice(c_, FIT_CAP, replace=False)
            m_ = np.zeros(c_, bool); m_[pick] = True
            in_fit[s_:s_ + c_] = m_
    fit_pos = np.nonzero(in_fit)[0]
    rest_pos = np.nonzero(~in_fit)[0]
    nr = S.npart
    par = {'alpha': np.full(nr, 0.25), 'F0': np.zeros(nr), 'm': np.zeros(nr), 'b': np.zeros((nr, 3))}
    reports = {}
    a_all = torch.zeros((k, 3), device=DEV)

    def keep(out, pos):
        G = out['G']; ut = out['unit_t']
        for i, u in enumerate(out['units']):
            par['alpha'][u] = float(out['la'][i].exp()); par['F0'][u] = float(out['F0'][i])
            par['m'][u] = float(out['th'][i, 0]); par['b'][u] = out['th'][i, 1:4].cpu().numpy()
            reports[int(u)] = out['rep'][i]
        a_all[torch.as_tensor(pos, device=DEV)] = out['a']

    t1 = time.time()
    spec_units = []
    for a_, b_ in _unit_chunks(ps[fit_pos], chunk_texels):
        pos = fit_pos[a_:b_]
        out = fit_units(model, rs[pos], ps[pos], 1, facts=facts, n_env=n1, n_light=n_light, emit_x=emit_x, seed=seed,
                        E=Es[pos])
        keep(out, pos)
        # units with a highlight layer before their facts go to stage 2 (their facts are applied there)
        spec_units += list(out['units'][out['spec_stage1'].cpu().numpy()])
    if not quiet:
        print('  materials stage 1 (%d texels, %d regions, %d rays per observation): %.0fs' % (k, len(np.unique(ps)), n1, time.time() - t1))
    t2 = time.time()
    sel = np.isin(ps, spec_units) & in_fit
    # stage 2's sample: with n2_fit rays per observation, n2 / n2_fit of each unit's fit sample at most (the same rays);
    # the texels of the fit sample left out get their diffuse values below, like the texels outside it
    kf = max(int(n2_fit) // int(n2), 1)
    sel2 = sel.copy()
    if kf > 1:
        cap2 = max(FIT_CAP // kf, 1)
        u2, st2, cnt2 = np.unique(ps[sel], return_index=True, return_counts=True)
        isel = np.nonzero(sel)[0]
        for u_, s_, c_ in zip(u2, st2, cnt2):
            if c_ > cap2:
                drop = np.ones(c_, bool); drop[np.random.default_rng(int(u_) + 7).choice(c_, cap2, replace=False)] = False
                sel2[isel[s_:s_ + c_][drop]] = False
    n2t = 0
    if sel2.any():
        idx = np.nonzero(sel2)[0]
        for a2, b2 in _unit_chunks(ps[idx], max(chunk_texels // kf, 1)):
            pos = idx[a2:b2]
            uu = np.unique(ps[pos])
            la_c = torch.as_tensor(np.log(par['alpha'][uu]), dtype=torch.float32, device=DEV)
            F0s = torch.as_tensor(par['F0'][uu], dtype=torch.float32, device=DEV)
            out = fit_units(model, rs[pos], ps[pos], 2, facts=facts, la_c=la_c, F0_start=F0s, n_env=n2 * kf, n_light=n_light * kf,
                            emit_x=emit_x, seed=seed, E=Es[pos])
            keep(out, pos)
            n2t += len(pos)
    # the diffuse values weighted by each observation's variance (diffuse_wls; 2026-12-01): every texel of a unit
    # with a highlight layer, its fit sample too, gets its diffuse value from the same 128 rays with these weights (a
    # sample texel keeping its own value from other rays and weights would stand out as a grain among its neighbours).
    # LP_NO_IVW=1: the pixel shares alone, as before (for comparison)
    hb = not os.environ.get('LP_NO_IVW')
    has_layer = (par['m'] > 0) | (par['F0'] > 0)
    rest_pos = np.nonzero(~in_fit | (sel & ~sel2) | (has_layer[ps] & hb))[0]
    if not quiet:
        print('  materials stage 2 (%d rays per observation, %d texels of %d regions with a highlight layer): %.0fs'
              % (n2 * kf, n2t, len(spec_units), time.time() - t2))
    # the texels outside the fit samples: their diffuse values at their unit's parameters
    t3 = time.time()
    rays2 = hb and not os.environ.get('LP_NO_RAYS2')
    st_var = torch.zeros(k, device=DEV); st_ib = torch.zeros(k, device=DEV); st_cnt = torch.zeros(k, device=DEV)
    for a3 in range(0, len(rest_pos), chunk_texels):   # independent per texel: plain slices (a region kept whole was
        pos = rest_pos[a3:a3 + chunk_texels]          # one chunk of 1 M+ texels: 128 rays each overran the GPU memory)
        if hb:
            a_r, H_r, G_r, ex = diffuse_at(model, rs[pos], ps[pos], par, n_env=n2, n_light=n_light, emit_x=emit_x, seed=seed, var=True)
            if bool(ex['spec'].any()):
                a_w, v_w, i_w, c_w = diffuse_wls(G_r.nt, G_r.t_t, ex['vw'], ex['Wd'], G_r.I_t, H_r, ex, stats=True)
                m_t = torch.as_tensor(par['m'][ps[pos]], dtype=torch.float32, device=DEV)
                a_r = torch.where((m_t >= 1)[:, None], torch.zeros_like(a_w), a_w)
                pt = torch.as_tensor(pos, device=DEV)
                lay = torch.zeros(G_r.nt, dtype=torch.bool, device=DEV); lay[G_r.t_t[ex['spec']]] = True
                lay &= m_t < 1
                st_var[pt] = torch.where(lay, v_w, torch.zeros_like(v_w)); st_ib[pt] = i_w; st_cnt[pt] = c_w
                del a_w, m_t, v_w, i_w, c_w, pt, lay
            del ex
        else:
            a_r, H_r, G_r = diffuse_at(model, rs[pos], ps[pos], par, n_env=n2, n_light=n_light, emit_x=emit_x, seed=seed)
        a_all[torch.as_tensor(pos, device=DEV)] = a_r
        del a_r, H_r, G_r
    if not quiet and len(rest_pos):
        print('  materials: %d texels outside the fit samples%s, diffuse at their region\'s parameters: %.0fs'
              % (len(rest_pos), ' and of regions with a highlight layer (weighted by the observations\' variances)' if hb else '', time.time() - t3))
    hb_info = {'weights': 'pixel share / (Monte Carlo variance of the highlight + rounding of the photo code)'} if hb else None
    # more rays where the diffuse value still carries the most noise (the irradiance's rule, irr4.irradiance_rule: a
    # first batch gives every texel its noise per ray; a second batch of the same total goes where it lowers the sum
    # of the squared errors the most). The error of a texel's diffuse value counts in units of the photo's code step
    # at the texel's brightness s_t (what shows in a picture; the step of an 8-bit code, code_variance: near black it
    # does not go to zero, so a dark texel does not draw the rays as it would with a relative error): minimise
    # sum_t var_t / s_t^2 with var_t = A_t / n_t under sum_t K_t n_t = the first batch's
    # total (K_t observations, n_t rays for each of them) -> n_t proportional to sqrt(A_t / K_t) / s_t, rounded to a
    # power of two (the stratified grid). A texel given at least twice the first batch's rays is solved again from
    # that many independent rays (in place of the first batch; the lights' samples in the same proportion, at most
    # the 256 a table entry's sample index holds); the others keep what they have. LP_NO_RAYS2=1: no second batch
    if rays2 and bool((st_var > 0).any()):
        t4 = time.time()
        need = (st_var > 0) & (st_cnt > 0)
        st_ib = (36 * code_variance(st_ib[:, None].expand(-1, 3))).sqrt()          # the code step at the texel's photo value
        r_ = torch.where(need, (n2 * st_var / st_cnt.clamp(min=1)).sqrt() / st_ib.clamp(min=1e-30), torch.zeros_like(st_var)).double()
        budget = float((st_cnt[need] * n2).sum())
        n_t = budget * r_ / float((st_cnt.double() * r_).sum())
        n_p = (2 ** torch.ceil(torch.log2(n_t.clamp(min=1)))).long()
        n_p = torch.where(need & (n_t >= 2 * n2), n_p, torch.zeros_like(n_p))
        sizes = sorted(int(v) for v in torch.unique(n_p).tolist() if v > 0)
        done, rays_ = 0, 0.0
        err0 = float((st_var[need] / st_ib[need] ** 2).sum())
        for nn in sizes:
            pos_n = torch.nonzero(n_p == nn).squeeze(1).cpu().numpy()
            step = max(1, int(chunk_texels * n2 // nn))
            for a3 in range(0, len(pos_n), step):
                pos = pos_n[a3:a3 + step]
                a_r, H_r, G_r, ex = diffuse_at(model, rs[pos], ps[pos], par, n_env=nn, n_light=min(256, n_light * nn // n2), emit_x=emit_x,
                                               seed=seed + 4801, var=True)
                a_w, v_w, i_w, c_w = diffuse_wls(G_r.nt, G_r.t_t, ex['vw'], ex['Wd'], G_r.I_t, H_r, ex, stats=True)
                pt = torch.as_tensor(pos, device=DEV)
                a_all[pt] = a_w; st_var[pt] = v_w
                rays_ += float(c_w.sum()) * nn
                del a_r, H_r, G_r, ex, a_w, v_w, i_w, c_w, pt
            done += len(pos_n)
        err1 = float((st_var[need] / st_ib[need] ** 2).sum())
        hb_info['second_batch'] = {'texels': int(done), 'of': int(need.sum()), 'rays_first': budget, 'rays_second': rays_, 'largest': sizes[-1] if sizes else 0,
                                   'rms_relative_error_before': float(np.sqrt(err0 / max(int(need.sum()), 1))),
                                   'rms_relative_error_after': float(np.sqrt(err1 / max(int(need.sum()), 1)))}
        if not quiet:
            print('  materials: a second batch of rays for %d of %d texels (up to %d rays per observation; %.2f x the first batch\'s rays): '
                  'rms of the Monte Carlo error of the diffuse value in code steps of the photo %.3f -> %.3f, %.0fs'
                  % (done, int(need.sum()), sizes[-1] if sizes else 0, rays_ / max(budget, 1), hb_info['second_batch']['rms_relative_error_before'],
                     hb_info['second_batch']['rms_relative_error_after'], time.time() - t4))
    del st_var, st_ib, st_cnt
    inv = np.empty(k, np.int64); inv[order] = np.arange(k)
    a = a_all[torch.as_tensor(inv, device=DEV)]
    a = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    Et = torch.as_tensor(np.asarray(E), dtype=torch.float32, device=DEV).clamp(min=1e-9)
    reg = torch.as_tensor(S.part_row[rows], device=DEV)
    mt = torch.as_tensor(par['m'], dtype=torch.float32, device=DEV)[reg]
    alb = (a / ((1 - mt)[:, None].clamp(min=1e-3) * Et)).cpu().numpy()
    c = np.where(par['m'][:, None] > 0, np.clip(par['b'] / np.maximum(par['m'], 1e-6)[:, None], 0, 1), 0.0)
    res = {'rows': rows, 'albedo': alb, 'diffuse': a.cpu().numpy(), 'metallic': par['m'][S.part_row[rows]],
           'metal_colour': c[S.part_row[rows]], 'roughness': np.sqrt(par['alpha'])[S.part_row[rows]],
           'F0': par['F0'][S.part_row[rows]], 'region_params': par, 'regions': reports, 'highlight_borrow': hb_info,
           'seconds': time.time() - t0}
    if not quiet:
        print('  materials: %d texels, %d regions in %.0fs' % (k, len(reports), res['seconds']))
    return res
