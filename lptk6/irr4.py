"""lptk4 irradiance with its errors (STEP17 item 2, steps 2b-2d).

E / pi of every texel = measured light gathered by rays (the photos at the hits, the world for escapes) + explicit
lights. Default (STEP17 2d, after the bedroom checks): the previous round's ray counts (1024 gather, 256 per light) in
one stratified batch each, then the gathered part borrowed between neighbouring texels; at the same rays this halves
the Monte Carlo error (against a reference with 8x the rays: median 2.3% -> 1.0%, 90% 6.7% -> 3.3%), and the
reported error matches the measured one.

- each batch's error comes from adjacent cells of its stratified grid (core4 last_var / last_var_direct): slightly
  high where the integrand changes from cell to cell, never low;
- the target (reported, and used by allocate=True): photo noise^2 (fused value, relative) * E^2 + measured-light
  uncertainty^2 + the light fit's errors carried to E (strengths and world);
- allocate=True: a first batch, then the rest of the same budget by n ~ s / t. Not the default: on bedroom it left as
  many texels above their target and doubled the 90% tail (rays went to the few texels with tiny targets);
- borrowing (2d): the gathered part, between neighbouring texels of one connected part (the adjacent pairs of
  core4._pairs), a Gaussian Markov random field on that graph:
    - observations: each texel's own estimate with its Monte Carlo variance;
    - prior: the difference between two adjacent texels has the variance measured on the data, by classes of distance
      and normal difference (the mean squared difference minus both Monte Carlo variances), its graph weight set so
      that the prior reproduces it on average (Foster: the mean effective resistance of an edge is (nodes - parts) /
      edges);
    - posterior mean by conjugate gradients, stopped when every texel's remaining correction is below 1e-3 of its
      value (a global residual norm stops after one iteration: it is dominated by the texels with almost no error);
      posterior variance from samples of the posterior (perturbation: x = Q^-1 (W^1/2 e1 + B^T w^1/2 e2)).
  The explicit lights are borrowed the same way, each light on its own (borrow_lights, 2026-12-01): until then they
  were left out because their shadows can be sharp, and their sample noise was what was left of the texel-to-texel
  noise of E (bedroom wall: differences between neighbours 0.02% of E in the gathered part after its borrowing, 0.45%
  in the lights' part, 1.1% at the 90% point; it showed as grain on plain walls, albedo = photo / E).
"""
import math, time
import numpy as np
import torch

DEV = 'cuda'
# the lights' direct part with the numbers every light shares made once per block of texels (core4.direct_lights_t;
# STEP26 notes 2026-11-20 item A). False: light by light as before (for the test that both give the same numbers)
LIGHTS_TOGETHER = True


def light_var(model, units, esc):
    """variance of E / pi (k,3) from the light fit's errors of the strengths and the world (log parameters, both
    kinds of error added): dE_c / d log x_lc = unit_l x_lc, dE_c / d log w_c = escape share w_c. units (k, n_lights)
    unit-strength E / pi of each light, esc (k,) share of escaped rays. None when no fit left its errors."""
    lc = getattr(model, 'light_cov', None)
    if lc is None:
        return None
    C = torch.as_tensor(np.asarray(lc['cov'], float), dtype=torch.float32, device=DEV)
    pos = {L['name']: i for i, L in enumerate(model.lights)}
    X = torch.as_tensor(np.array([L['x'] for L in model.lights], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
    w = torch.as_tensor(model.world, dtype=torch.float32, device=DEV)
    out = torch.zeros((units.shape[0], 3), device=DEV)
    for c in range(3):
        cols, J = [], []
        o = 0
        for nm, p, k in lc['free']:
            if p == 'x' and (nm == 'world' or nm in pos):
                cols.append(o + (c if k == 3 else 0))
                J.append(esc * w[c] if nm == 'world' else units[:, pos[nm]] * X[pos[nm], c])
            o += k
        if cols:
            Jm = torch.stack(J, 1)
            Cc = C[cols][:, cols]
            out[:, c] = ((Jm @ Cc) * Jm).sum(1)
    return out


class Graph:
    """the adjacent pairs of core4._pairs among a set of rows, within one region (lptk6: the stitched mesh joins
    surfaces that touch, and the agent's regions separate the materials), with distances and normal differences"""

    def __init__(self, S, rows):
        self.k = len(rows)
        pos = torch.full((S.nobs,), -1, dtype=torch.int64, device=DEV)
        rt = torch.as_tensor(rows, device=DEV)
        pos[rt] = torch.arange(self.k, device=DEV)
        if not hasattr(S, '_pi_t'):
            S._pi_t = torch.as_tensor(S.pi.astype(np.int64), device=DEV); S._pj_t = torch.as_tensor(S.pj.astype(np.int64), device=DEV)
        a, b = pos[S._pi_t], pos[S._pj_t]
        ok = (a >= 0) & (b >= 0) & (S.reg_row_t[S._pi_t] == S.reg_row_t[S._pj_t])
        self.a, self.b = a[ok], b[ok]
        C = S.C_t[rt]; N = S.Nt_row[rt]
        self.d = (C[self.a] - C[self.b]).norm(dim=1)
        self.q = (1 - (N[self.a] * N[self.b]).sum(1)).clamp(min=0)          # normal difference, 0 on a flat part
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        aa, bb = self.a.cpu().numpy(), self.b.cpu().numpy()
        ncomp = connected_components(sp.coo_matrix((np.ones(len(aa), np.int8), (aa, bb)), shape=(self.k, self.k)), directed=False)[0]
        self.rbar = max(self.k - ncomp, 1) / max(len(self.a), 1)             # mean effective resistance of an edge (Foster)

    def lap(self, w, x):
        """L_w x for x (k, c)"""
        dx = (x[self.a] - x[self.b]) * w[:, None]
        return torch.zeros_like(x).index_add_(0, self.a, dx).index_add_(0, self.b, -dx)

    def bt(self, y):
        """B^T y for edge values y (edges, c)"""
        return torch.zeros((self.k, y.shape[1]), device=DEV).index_add_(0, self.a, y).index_add_(0, self.b, -y)


def edge_variance(g, G, V):
    """measured variance of the difference between adjacent texels of the true gathered light (grey): per class of
    distance (quantile bins) and normal difference (flat; quantile bins of the rest), the mean of (G_a - G_b)^2 - V_a
    - V_b relative to the pair's mean squared, never below its own standard error. Returns (edges,) absolute."""
    m = 0.5 * (G[g.a] + G[g.b])
    rel = ((G[g.a] - G[g.b]) ** 2 - V[g.a] - V[g.b]) / m.clamp(min=1e-30) ** 2
    ok = m > 0
    out = torch.zeros_like(m)
    if not ok.any():
        return out, {'classes': 0, 'median_rel_sd': float('nan')}
    ld = torch.log(g.d.clamp(min=1e-12))
    de = torch.quantile(ld[ok][torch.randperm(int(ok.sum()), device=DEV)[:1_000_000]], torch.linspace(0, 1, 9, device=DEV))
    bd = torch.clamp(torch.searchsorted(de.contiguous(), ld.contiguous()) - 1, 0, 7)
    flat = g.q <= 1e-6
    bq = torch.zeros_like(bd)
    if (~flat & ok).any():
        qq = g.q[~flat & ok]
        qe = torch.quantile(qq[torch.randperm(len(qq), device=DEV)[:1_000_000]], torch.linspace(0, 1, 5, device=DEV))
        bq = torch.where(flat, 0, 1 + torch.clamp(torch.searchsorted(qe.contiguous(), g.q.contiguous()) - 1, 0, 3))
    cls = bd * 5 + bq
    nb = 40
    cnt = torch.zeros(nb, device=DEV).index_add_(0, cls[ok], torch.ones(int(ok.sum()), device=DEV))
    s1 = torch.zeros(nb, device=DEV).index_add_(0, cls[ok], rel[ok])
    s2 = torch.zeros(nb, device=DEV).index_add_(0, cls[ok], rel[ok] ** 2)
    mean = s1 / cnt.clamp(min=1)
    se = ((s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0) / cnt.clamp(min=1)).sqrt()
    est = torch.maximum(mean, se)
    return est[cls] * m ** 2, {'classes': int((cnt > 0).sum()), 'median_rel_sd': float(est[cnt > 0].sqrt().median())}


def _cg(g, W, w, B, iters=5000, tol=None):
    """solve (diag W + L_w) x = B (k, c) by conjugate gradients with the diagonal as preconditioner. Stops when every
    texel's remaining correction |r_i| / d_i is below tol_i (default 1e-3 of its own value: far below any noise
    here). A norm over all texels is no test: it is dominated by the few texels with almost no error (huge W), and
    stopped the bedroom solve after one iteration with most texels unsolved (mean 14% low)."""
    dg = W + torch.zeros_like(W).index_add_(0, g.a, w).index_add_(0, g.b, w)
    Mi = (1 / dg)[:, None]
    A = lambda x: W[:, None] * x + g.lap(w, x)
    x = B * Mi
    r = B - A(x); z = Mi * r; p = z.clone(); rz = (r * z).sum(0)
    for it in range(iters):
        Ap = A(p)
        al = rz / (p * Ap).sum(0).clamp(min=1e-30)
        x = x + al * p; r = r - al * Ap
        z = Mi * r
        lim = (1e-3 * x.abs()) if tol is None else (tol if torch.is_tensor(tol) else torch.full_like(x, float(tol)))
        if bool((z.abs() <= lim + 1e-30).all()):
            break
        rz2 = (r * z).sum(0)
        p = z + (rz2 / rz.clamp(min=1e-30)) * p; rz = rz2
    return x, it + 1


def borrow(g, G, V, K=32, seed=0):
    """posterior of the gathered light G (k,3) with Monte Carlo variances V (k,) (grey) on the graph g: mean (k,3),
    variance (k,) (grey), info. K samples of the posterior for its variance (relative error about sqrt(2 / K))."""
    Gg = G.mean(1)
    floor = (1e-6 * Gg) ** 2 + 1e-30                          # numerical: a texel with no noise keeps its value
    Vc = torch.maximum(V, floor)
    tau2, info = edge_variance(g, Gg, Vc)
    w = g.rbar / tau2.clamp(min=1e-30)
    W = 1 / Vc
    mean, it = _cg(g, W, w, W[:, None] * G)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    acc = torch.zeros(g.k, device=DEV); done = 0
    while done < K:
        c = min(8, K - done)
        e1 = torch.randn((g.k, c), generator=gen, device=DEV); e2 = torch.randn((len(g.a), c), generator=gen, device=DEV)
        bsm = W.sqrt()[:, None] * e1 + g.bt(w.sqrt()[:, None] * e2)
        xs, _ = _cg(g, W, w, bsm, tol=1e-3 * (1 / W.sqrt())[:, None])
        acc += (xs ** 2).sum(1); done += c
    var = acc / K
    info.update({'cg_iterations': it, 'edges': int(len(g.a)), 'mean_effective_resistance': g.rbar})
    return mean, var, info


def borrow_lights(g, D, VD, nL):
    """the lights' unit responses D (k, lights) with their Monte Carlo variances VD borrowed between neighbouring
    texels like the gathered part (borrow), each light on its own: the prior, the variance of the difference between
    adjacent texels by classes of distance and normal difference, is measured on that light's own field (edge_variance).
    A light with sharp shadows shows large differences there (a weak prior), and a texel all of whose samples agree
    (fully lit or fully hidden) has no variance and keeps its value; a soft light loses its sample noise. Only between
    texels the light was sampled on (nL > 0). Returns the posterior means; the variances stay the samples' (an upper
    bound: no posterior samples are drawn)."""
    import copy
    out = D.clone()
    its = []
    for l in range(D.shape[1]):
        v = VD[:, l]
        if not bool((v > 0).any()):
            continue
        on = nL[:, l] > 0
        ok = on[g.a] & on[g.b]
        if not bool(ok.any()):
            continue
        h = copy.copy(g)
        h.a, h.b, h.d, h.q = g.a[ok], g.b[ok], g.d[ok], g.q[ok]
        G = D[:, l]
        Vc = torch.maximum(v, (1e-6 * G) ** 2 + 1e-30)          # numerical: a texel with no noise keeps its value
        tau2, _ = edge_variance(h, G, Vc)
        w = g.rbar / tau2.clamp(min=1e-30)
        W = 1 / Vc
        mean, it = _cg(h, W, w, (W * G)[:, None], tol=(0.01 * Vc.sqrt())[:, None])     # to 1% of each texel's own sample sd
        out[:, l] = mean[:, 0]
        its.append(it)
    return out, {'lights': len(its), 'cg_iterations_max': max(its) if its else 0}


def _pow2(x):
    """the smallest power of two >= x (at least 4: two pairs of strata), elementwise for a LongTensor"""
    x = x.clamp(min=4).double()
    return (2 ** torch.ceil(torch.log2(x))).long()


def irradiance_rule(model, rows, seed=100, n0=64, borrow_gather=False, quiet=False, K=32, budget=None, allocate=False,
                    n_gather=1024, n_direct=256, direct=None):
    """E / pi (k,3) at rows; also returns a report. Rays by the error rule within the previous round's total
    (STEP17 2c, revised after the bedroom check: the rule alone asked for >10x the rays there, and the measured
    spatial correlation was too weak to borrow from, so the efficiency rule is the binding constraint):
    - a first batch of n0 (gather and each light) gives every texel its per-sample standard deviations s (adjacent
      strata) and its target t (photo noise, measured-light uncertainty, light-fit errors);
    - the rest of the budget (default 1024 gather + 256 per light per texel, the previous round's counts) goes where
      it lowers sum_i V_i / t_i^2 the most: n_ki proportional to s_ki / t_i (Lagrange), rounded to powers of two so
      that every batch keeps a square-ish stratified grid;
    - borrow_gather: afterwards, the gathered part borrowed between neighbours once (2d), with its errors.
    direct (STEP26 section 44): the report's 'direct' of an earlier call on the same rows, lights and sheets: the
    lights' part is taken from it and not sampled again (it does not depend on what the gather rays read)."""
    t0 = time.time()
    S = model.S
    rows = np.asarray(rows); k = len(rows)
    lights = model.lights; nl = len(lights)
    world = np.asarray(model.world, float)
    world_t = torch.as_tensor(world, dtype=torch.float32, device=DEV)
    X = torch.as_tensor(np.array([L['x'] for L in lights], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
    xg = X.mean(1)
    emit = model.emit_objs()
    if budget is None:
        budget = 1024 + 256 * nl
    nG = torch.zeros(k, device=DEV); sG = torch.zeros((k, 3), device=DEV); vG = torch.zeros(k, device=DEV)
    sSD = torch.zeros((k, 3), device=DEV); sFR = torch.zeros((k, 4), device=DEV)
    reuse = direct is not None and not allocate and tuple(direct['nL'].shape) == (k, nl)
    if reuse:              # the lights' part of an earlier call, taken as it is (this path does not change it)
        nL, sL, vL = direct['nL'], direct['sL'], direct['vL']
    else:
        nL = torch.zeros((k, nl), device=DEV); sL = torch.zeros((k, nl), device=DEV); vL = torch.zeros((k, nl), device=DEV)
    rays = {'gather': 0, 'lights': 0}

    # STEP19 B: light through the translucent sheets, at the sheets' tau_s from the last light fit: the gather adds
    # tau_s (what is behind along each ray - the cameras' average behind) for rays that meet a sheet, the lights add
    # what reaches the texel through one sheet (sampled on the lights)
    model.refresh()
    tt = model.tau_t()
    ctx = getattr(S, 'trans_ctx', None)
    if tt is not None and ctx is not None:
        Xc = torch.stack([X[[L['name'] for L in lights].index(nm)] for nm in model.ctx_names]) if model.ctx_names else torch.zeros((0, 3), device=DEV)
        ctx['collapse'] = (tt, Xc, world_t)
        if allocate:
            raise ValueError('irradiance_rule: allocate=True is not supported with translucent sheets')
    else:
        tt = None
    sTC = torch.zeros((k, 3), device=DEV); TX = torch.zeros((k, 3), device=DEV)

    def g_batch(idx, n, rnd):
        E_b, fr_b = S.gather_t(rows[idx.cpu().numpy()], n=n, seed=seed + 7919 * rnd, emit_objs=emit, world=world)
        nG[idx] += n; sG[idx] += n * E_b; vG[idx] += n * n * S.last_var
        sSD[idx] += n * S.last_sd; sFR[idx] += n * fr_b
        if getattr(S, 'last_trans_corr', None) is not None:
            sTC[idx] += n * S.last_trans_corr
        rays['gather'] += n * len(idx)

    def l_batch(l, idx, n, rnd):
        e_b = S.direct_t(lights[l], rows[idx.cpu().numpy()], n=n, seed=seed + 1 + 7919 * rnd,
                         through=tt is not None and model.unitT(lights[l], torch.as_tensor(rows[:1], device=DEV)) is not None)
        nL[idx, l] += n; sL[idx, l] += n * e_b; vL[idx, l] += n * n * S.last_var_direct
        if tt is not None and getattr(S, 'last_through', None) is not None:
            TX[idx] += (S.last_through @ tt) * X[l]
        rays['lights'] += n * len(idx)

    def l_all(idx, n, rnd):
        """every light at the texels idx with n samples each: l_batch for each light, its shared numbers made once per
        block (LIGHTS_TOGETHER); the same numbers and sums"""
        if not LIGHTS_TOGETHER:
            for l in range(nl):
                l_batch(l, idx, n, rnd)
            return
        r1 = torch.as_tensor(rows[:1], device=DEV)
        thr = [tt is not None and model.unitT(L, r1) is not None for L in lights]

        def take(l, a, b, e_b, var_b, et_b):
            ii = idx[a:b]
            nL[ii, l] += n; sL[ii, l] += n * e_b; vL[ii, l] += n * n * var_b
            if et_b is not None:
                TX[ii] += (et_b @ tt) * X[l]
        S.direct_lights_t(lights, rows[idx.cpu().numpy()], take, n=n, seed=seed + 1 + 7919 * rnd, through=thr)
        rays['lights'] += n * len(idx) * nl

    photo2 = torch.as_tensor(S.fvar[rows].mean(1), dtype=torch.float32, device=DEV)     # relative^2, inf: no unclipped view

    def state():
        Gm = sG / nG[:, None]; VG = vG / nG ** 2; SDm = sSD / nG[:, None]; FR = sFR / nG[:, None]
        D = sL / nL.clamp(min=1); VD = vL / nL.clamp(min=1) ** 2
        Gt = Gm + FR[:, :1] * world_t + sTC / nG[:, None]
        E = Gt + D @ X + TX
        Eg = E.mean(1).clamp(min=1e-30)
        lv = light_var(model, D, FR[:, 0])
        tgt2 = photo2 * Eg ** 2 + (SDm ** 2).mean(1) + (lv.mean(1) if lv is not None else 0)
        return Gt, VG, D, VD, E, Eg, tgt2

    allk = torch.arange(k, device=DEV)
    if not allocate:
        # the previous round's counts in one stratified batch each (the bedroom check: allocating them by s / t made the
        # 90% tail twice as large and left as many texels above their target), then borrowing
        g_batch(allk, n_gather, 0)
        if reuse:
            TX = direct['TX'].clone()
        else:
            l_all(allk, n_direct, 0)
        n0 = None
    else:
        g_batch(allk, n0, 0)
        l_all(allk, n0, 0)
    Gt, VG, D, VD, E, Eg, tgt2 = state()
    V0 = VG + (VD * xg ** 2).sum(1)
    log = [{'round': 0, 'above_target': float((V0 > tgt2).float().mean()), 'mc_rel_median': float((V0.sqrt() / Eg).median()),
            'seconds': time.time() - t0}]
    # the rest of the budget: n_ki ~ s_ki / t_i
    t = tgt2.sqrt()
    sg = (VG * nG).sqrt(); sl = (VD * nL * xg ** 2).sqrt()                      # per-sample sd (k,), (k, nl)
    ok = torch.isfinite(t) & (t > 0)
    rg = torch.where(ok, sg / t.clamp(min=1e-30), torch.zeros_like(sg))
    rl = torch.where(ok[:, None], sl / t.clamp(min=1e-30)[:, None], torch.zeros_like(sl))
    rest = max(k * budget - rays['gather'] - rays['lights'], 0) if allocate else 0
    tot = float(rg.sum() + rl.sum())
    if tot > 0 and rest > 0:
        ng = rest * rg / tot; nlz = rest * rl / tot
        p2 = lambda x: torch.where(x >= 4, 2 ** torch.round(torch.log2(x.clamp(min=4))), torch.zeros_like(x)).long()
        bg = p2(ng)
        for n_ in torch.unique(bg[bg > 0]).tolist():
            g_batch((bg == n_).nonzero().squeeze(1), int(n_), 1)
        for l in range(nl):
            bl = p2(nlz[:, l])
            for n_ in torch.unique(bl[bl > 0]).tolist():
                l_batch(l, (bl == n_).nonzero().squeeze(1), int(n_), 1)
    Gt, VG, D, VD, E, Eg, tgt2 = state()
    binfo = None
    if borrow_gather:
        g = Graph(S, rows)
        Gb, VGb, binfo = borrow(g, Gt, VG, K=K, seed=seed)
        Db, linfo = borrow_lights(g, D, VD, nL)
        binfo['lights'] = linfo
        E = Gb + Db @ X + TX; VG = VGb
        Eg = E.mean(1).clamp(min=1e-30)
    V = VG + (VD * xg ** 2).sum(1)
    log.append({'round': 1, 'above_target': float((V > tgt2).float().mean()), 'mc_rel_median': float((V.sqrt() / Eg).median()),
                'mc_rel_90': float(torch.quantile((V.sqrt() / Eg)[:1_000_000], 0.9)), 'borrow': binfo, 'seconds': time.time() - t0})
    if not quiet:
        for q in log:
            print('  irradiance rule %s: %.1f%% of texels above their target; MC error median %.4f%s (%.0fs)'
                  % ('first batch' if q['round'] == 0 else 'after the budget', 100 * q['above_target'], q['mc_rel_median'],
                     '' if q.get('borrow') is None else '; borrowing: %d CG iterations, edge sd %.3f' % (q['borrow']['cg_iterations'], q['borrow']['median_rel_sd']),
                     q['seconds']))
        print('  rays per texel: gather %.0f, lights %.0f (budget %d)' % (rays['gather'] / k, rays['lights'] / k, budget))
    if ctx is not None:
        ctx.pop('collapse', None)
    rep = {'rounds': log, 'rays_per_texel_gather': rays['gather'] / k, 'rays_per_texel_lights': rays['lights'] / k,
           'translucent_share': float((sTC / nG[:, None] + TX).abs().mean() / E.abs().mean().clamp(min=1e-12)) if tt is not None else 0.0,
           'seconds': time.time() - t0, 'gather_rays_per_texel': nG.cpu().numpy(), 'mc_var': V.cpu().numpy(),
           'target_var': tgt2.cpu().numpy(), 'direct': {'nL': nL, 'sL': sL, 'vL': vL, 'TX': TX}}
    return E, rep
