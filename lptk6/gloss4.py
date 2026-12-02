"""lptk4 cross-view evidence: highlights of a group of texels (STEP9_SEMANTIC_DESIGN.md, version 4).

For a texel t seen in views v (photo I_tv, view direction o):

    I_tv = k'_t * (1 - s5_tv) * E_t / pi  +  F0 * S0_tv(alpha)  +  S1_tv(alpha)           (dielectric)
    I_tv,c = ks_t,c * S0_tv(alpha) + S1_tv(alpha)                                           (metal, ks = base colour)
    I_tv = k_t * E_t / pi                                                                   (matte)

s5 = (1 - n.o)^5; (1 - F) = (1 - F0)(1 - s5) exactly for Schlick, so k' = k_d (1 - F0). S0 and S1 are the GGX
highlight integrals of the incident light with the two parts of the Fresnel factor, so that the highlight is linear in
F0 (FIPT's split): explicit lights by light sampling with their fitted strengths, everything else (photos at ray hits,
declared emitters at their fitted radiance, the world) by GGX importance sampling around the mirror direction.
- metal: Schlick's F = F0 (1 - (1-c)^5) + (1-c)^5 (the Principled metal with a white tint is Schlick);
- dielectric (STEP16): the exact Fresnel equations of unpolarised light at an interface of IOR n = (1 + sqrt F0) /
  (1 - sqrt F0), written as F0 a(c) + b(c) by expanding at the group's semantic F0 (exact there, < 1% off within
  +-0.01 of it). Schlick is 12-27% low for a dielectric at 40-70 degrees, which left 8-10% of the wood highlights in
  bedroom unexplained.

The per-texel diffuse value (k' or k) is eliminated exactly for every texel: it can only explain what does not
change with the view, so it cannot absorb a highlight, and roughness / F0 / metal colour are set by the view-
dependent part alone. Group parameters (alpha = roughness^2, F0 or metal colour) are shared by the group.
Clipped photos are lower bounds.
"""
import math, time
import numpy as np
import torch

DEV = 'cuda'


def _ggx_D(nh, a2):
    d = nh * nh * (a2 - 1) + 1
    return a2 / (math.pi * d * d)


def _G1(c, a2):
    return 2 * c / (c + torch.sqrt(a2 + (1 - a2) * c * c))


def fresnel_dielectric(c, n):
    """reflectance of unpolarised light at a dielectric interface of relative IOR n, c = cos(angle to the half vector)"""
    g = torch.sqrt((n * n - 1 + c * c).clamp(min=0))
    A = (g - c) / (g + c).clamp(min=1e-9)
    B = (c * (g + c) - 1) / (c * (g - c) + 1)
    return 0.5 * A * A * (1 + B * B)


def ior_of_F0(F0):
    s = math.sqrt(F0)
    return (1 + s) / (1 - s)


def dielectric_split(c, F0_ref):
    """the exact dielectric Fresnel as F(c; F0) ~ F0 a(c) + b(c), expanded at F0_ref (exact there)"""
    F0_ref = min(max(float(F0_ref), 1e-4), 0.9)
    e = min(1e-3, 0.5 * F0_ref)
    a = (fresnel_dielectric(c, ior_of_F0(F0_ref + e)) - fresnel_dielectric(c, ior_of_F0(F0_ref - e))) / (2 * e)
    return a, fresnel_dielectric(c, ior_of_F0(F0_ref)) - F0_ref * a


class GroupObs:
    """observations of a set of texel rows: per (texel, view) the photo, its clip flag / bound, view direction"""

    def __init__(self, S, rows, max_texels=None, seed=0):
        rows = np.asarray(rows)
        if max_texels and len(rows) > max_texels:
            rows = np.sort(np.random.default_rng(seed).choice(rows, max_texels, replace=False))
        self.S, self.rows = S, rows
        a, b = S.row_ptr[rows], S.row_ptr[rows + 1]
        cnt = b - a
        idx = np.repeat(a, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        self.t = np.repeat(np.arange(len(rows)), cnt)               # texel index (into rows) of each observation
        self.view = S.obs_view[idx].astype(np.int64)
        self.sat = S.obs_sat[idx]
        self.I = np.where(self.sat[:, None], S.obs_lb[idx], S.obs_L[idx]).astype(np.float32)
        keep = (S.obs_n[idx] > 0) | self.sat
        self.t, self.view, self.sat, self.I = self.t[keep], self.view[keep], self.sat[keep], self.I[keep]
        P = S.texel_centres(rows)
        self.P = torch.as_tensor(P, dtype=torch.float32, device=DEV)
        self.N = S.Nt_row[torch.as_tensor(rows, device=DEV)]
        cam = torch.as_tensor(S.c2w[self.view][:, :3, 3], dtype=torch.float32, device=DEV)
        o = cam - self.P[torch.as_tensor(self.t, device=DEV)]
        self.o = o / o.norm(dim=1, keepdim=True)                     # towards the camera
        self.t_t = torch.as_tensor(self.t, device=DEV)
        self.I_t = torch.as_tensor(self.I, device=DEV)
        self.sat_t = torch.as_tensor(self.sat, device=DEV)
        self.cos_o = (self.o * self.N[self.t_t]).sum(-1).clamp(min=1e-4)
        self.s5 = (1 - self.cos_o) ** 5
        self.nt = len(rows)
        # clusters (3D cells of 64 texels within a part) for error bars of group comparisons
        cs = 64 * float(np.median(S.cell[rows]))
        g = np.floor(P / cs).astype(np.int64)
        key = S.part_row[rows].astype(np.int64) * 2_000_003 + ((g[:, 0] * 73856093) ^ (g[:, 1] * 19349663) ^ (g[:, 2] * 83492791))
        _, self.cl = np.unique(key, return_inverse=True)


def spec_shading(model, G, alpha, n_env=32, n_light=32, seed=11, emit_x=None, diag=None, F0_ref=0.04, n_patterns=64):
    """highlight integrals (n_obs, 3) for GGX roughness alpha (= roughness^2) at every observation of G:
    {'S0', 'S1'} with Schlick's Fresnel (metal: highlight = ks S0 + S1) and {'D0', 'D1'} with the exact dielectric
    Fresnel expanded at F0_ref (dielectric: highlight = F0 D0 + D1, exact at F0 = F0_ref).
    emit_x: {object index: rgb} radiance of declared emitter objects (hit by environment rays).
    One sample pattern shared by all texels makes an error that is the same over a whole flat group (STEP16: +9% and
    -8% on bedroom's wood floor and furniture with 32 rays), which no sum over texels removes. STEP17: every texel
    has its own stratified environment directions and points on the lights (core4.texel_strat, keyed by its row), so
    the error is plain noise, independent between texels. They do not depend on alpha, so fits across roughness keep
    common random numbers. n_patterns=1 (and diag): one pattern for every texel, the old behaviour, kept for the
    legacy control; any other value means every texel its own."""
    S = model.S
    import core4, lights4
    a2 = torch.tensor(float(alpha) ** 2, device=DEV)
    nobs = len(G.t)
    if (n_patterns is not None and n_patterns <= 1) or diag is not None:
        gen = torch.Generator(device=DEV); gen.manual_seed(seed)
        U = core4.stratified(n_env, 2, gen)[None].expand(G.nt, n_env, 2)
        ULt = core4.stratified(n_light, 3, gen)                       # (n_light, 3) shared
    else:
        rows_t = torch.as_tensor(G.rows, device=DEV)
        U = core4.texel_strat(rows_t, n_env, 2, seed)                  # (nt, n_env, 2)
        ULt = core4.texel_strat(rows_t, n_light, 3, seed + 1)         # (nt, n_light, 3)
    S0 = torch.zeros((nobs, 3), device=DEV); S1 = torch.zeros((nobs, 3), device=DEV)
    D0 = torch.zeros((nobs, 3), device=DEV); D1 = torch.zeros((nobs, 3), device=DEV)
    N = G.N[G.t_t]; o = G.o; co = G.cos_o
    # --- environment (photos at hits, declared emitters, world) by GGX importance sampling of half vectors
    tt, bb = core4.frame_t(N)
    emit_mask = torch.zeros(len(S.names), dtype=torch.bool, device=DEV)
    emit_rad = torch.zeros((len(S.names), 3), device=DEV)
    for k, v in (emit_x or {}).items():
        emit_mask[k] = True; emit_rad[k] = torch.as_tensor(v, dtype=torch.float32, device=DEV)
    world = torch.as_tensor(model.world, dtype=torch.float32, device=DEV)
    chunk = max(1, 6_000_000 // n_env)
    for s in range(0, nobs, chunk):
        sl = slice(s, min(nobs, s + chunk)); m = sl.stop - sl.start
        u = U[G.t_t[sl]]                                                        # (m, n, 2): its texel's numbers
        th = torch.atan(float(alpha) * torch.sqrt(u[..., 0] / (1 - u[..., 0]).clamp(min=1e-9)))     # GGX: tan^2 = a^2 u/(1-u)
        ph = 2 * math.pi * u[..., 1]
        hl = torch.stack([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()], -1)                # (m,n,3) local
        H = hl[..., :1] * tt[sl, None] + hl[..., 1:2] * bb[sl, None] + hl[..., 2:] * N[sl, None]
        oh = (o[sl, None] * H).sum(-1)
        Li = 2 * oh[..., None] * H - o[sl, None]
        ci = (Li * N[sl, None]).sum(-1)
        nh = (H * N[sl, None]).sum(-1).clamp(min=1e-6)
        ok = (ci > 0) & (oh > 0)
        P = G.P[G.t_t[sl]]
        O = (P + N[sl] * S.offset_t(P))[:, None].expand_as(Li)
        thit, pid = S.cast_t(O, Li)
        hit = torch.isfinite(thit)
        L = torch.zeros((m * n_env, 3), device=DEV)
        L[~hit] = world
        unk = torch.zeros(m * n_env, dtype=torch.bool, device=DEV)     # rays that met a surface no photo saw
        if hit.any():
            Of, Df = O.reshape(-1, 3)[hit], Li.reshape(-1, 3)[hit]
            Hp = Of + Df * thit[hit, None]
            Lh, st = S.lookup_t(pid[hit], Hp)
            ob = S.obj_t[pid[hit]]
            em = emit_mask[ob]
            Lh[em] = emit_rad[ob[em]]
            fm = (st == 3) & ~em
            if getattr(model, 'fill', None) is not None and fm.any():
                # as for the measured incident light: unobserved surfaces seen in reflection get the model's prediction
                Lh[fm] = model.fill(Hp[fm], pid[hit][fm], Df[fm])
            else:
                Lh[fm] = 0
                hit_idx = hit.nonzero().squeeze(1)
                unk[hit_idx[fm]] = True
            L[hit] = Lh
            if diag is not None:
                kind = torch.zeros(m * n_env, dtype=torch.int64, device=DEV)          # 0 escaped
                kk = torch.where(em, 1, torch.where(st == 1, 2, torch.where(st == 3, 3, 4)))
                kind[hit] = kk
                diag.setdefault('kind', []).append(kind.reshape(m, n_env))
        L = L.reshape(m, n_env, 3)
        if getattr(S, 'unknown', 'mean_known') != 'zero':
            # the same rule as the measured incident light (STEP15): a surface no photo saw is taken as the known
            # surroundings of this observation on average, not as black (black made the highlights 12-15% too weak)
            un = unk.reshape(m, n_env)
            kn = (~un).float()
            mk = (L * kn[..., None]).sum(1) / kn.sum(1).clamp(min=1)[:, None]
            L = torch.where(un[..., None], mk[:, None], L)
        g = _G1(co[sl, None], a2) * _G1(ci.clamp(min=1e-6), a2)
        w = torch.where(ok, g * oh / (co[sl, None] * nh), torch.zeros_like(g))                     # f cos / pdf without F
        lh = (Li * H).sum(-1).clamp(0, 1)
        f5 = (1 - lh) ** 5
        if diag is not None:
            kd = diag['kind'][-1]
            diag.setdefault('w', []).append(torch.stack([((kd == q).float() * w).mean(1) for q in range(5)], 1))
        S0[sl] += ((w * (1 - f5))[..., None] * L).mean(1)
        S1[sl] += ((w * f5)[..., None] * L).mean(1)
        fa, fb = dielectric_split(lh, F0_ref)
        D0[sl] += ((w * fa)[..., None] * L).mean(1)
        D1[sl] += ((w * fb)[..., None] * L).mean(1)
    # --- explicit lights (not geometry): light sampling, visibility once per texel, each texel its own light points.
    # One call per light (STEP17: a loop over sample patterns made 64 small GPU calls per light, which took most of
    # the time of the group fits).
    Pt = G.P[:, None].expand(G.nt, n_light, 3)
    for Lt in model.lights:
        if Lt['type'] == 'emitter':
            continue
        x = torch.as_tensor(Lt['x'], dtype=torch.float32, device=DEV)
        w_, dist, contrib = lights4.sample(S, Lt, Pt, G.N, ULt)                                  # (nt, n, .)
        live = contrib > 0
        if live.any():
            O = Pt + G.N[:, None] * S.offset_t(Pt)
            dd = dist - (w_ * (G.N[:, None] * S.offset_t(Pt))).sum(-1)
            occ = torch.zeros_like(live)
            occ[live] = S.occluded_t(O[live], w_[live], (dd[live] * (1 - 1e-4)).clamp(min=0))
            contrib = contrib * (~occ)
        for s in range(0, nobs, 2_000_000):
            sl = slice(s, min(nobs, s + 2_000_000))
            tt_ = G.t_t[sl]
            wl = w_[tt_]; c = contrib[tt_]                                                        # (m, n, 3), (m, n)
            Hh = wl + o[sl, None]; Hh = Hh / Hh.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            ci = (wl * N[sl, None]).sum(-1).clamp(min=1e-6)
            nh = (Hh * N[sl, None]).sum(-1).clamp(min=0)
            D = _ggx_D(nh, a2)
            g = _G1(co[sl, None], a2) * _G1(ci, a2)
            f = D * g / (4 * ci * co[sl, None])                                                    # BRDF without F
            lh = (wl * Hh).sum(-1).clamp(0, 1)
            f5 = (1 - lh) ** 5
            # L_spec = pi * mean_s f(w_s) * contrib_s   (contrib_s: samples of E / pi, cosine included)
            S0[sl] += math.pi * ((f * (1 - f5) * c).mean(1))[:, None] * x
            S1[sl] += math.pi * ((f * f5 * c).mean(1))[:, None] * x
            fa, fb = dielectric_split(lh, F0_ref)
            D0[sl] += math.pi * ((f * fa * c).mean(1))[:, None] * x
            D1[sl] += math.pi * ((f * fb * c).mean(1))[:, None] * x
    return {'S0': S0, 'S1': S1, 'D0': D0, 'D1': D1}


def _fit_class(G, A, S0, S1, cls, iters=6):
    """per-texel diffuse eliminated; group F0 (dielectric) or per-texel metal colour. Huber IRLS on residuals
    standardised by a robust scale; clipped observations are lower bounds. Returns F (sum of Huber losses),
    per-cluster losses, parameters, per-texel values."""
    I = G.I_t; t = G.t_t; nt = G.nt; sat = G.sat_t[:, None]
    w = torch.ones_like(I)
    F0 = torch.zeros(3, device=DEV)
    for it in range(iters):
        if cls == 'metal':
            # per texel and channel: I = ks S0 + S1
            num = torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * S0 * (I - S1))
            den = torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * S0 * S0).clamp(min=1e-12)
            kt = (num / den).clamp(0, 1)
            pred = kt[t] * S0 + S1
        else:
            Y = I - (F0 * S0 + S1 if cls == 'dielectric' else 0)
            num = torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * A * Y)
            den = torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * A * A).clamp(min=1e-12)
            kt = (num / den).clamp(min=0)
            if cls == 'dielectric':
                # F0 (grey): residualise S0 against the texel's own diffuse direction, then 1-D weighted LS
                proj = torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * A * S0) / den
                S0r = S0 - proj[t] * A
                Yr = (I - S1) - (torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * A * (I - S1)) / den)[t] * A
                f0 = float((w * S0r * Yr).sum() / (w * S0r * S0r).sum().clamp(min=1e-12))
                F0 = torch.full((3,), min(max(f0, 0.0), 1.0), device=DEV)
                Y = I - (F0 * S0 + S1)
                num = torch.zeros((nt, 3), device=DEV).index_add_(0, t, w * A * Y)
                kt = (num / den).clamp(min=0)
            pred = kt[t] * A + (F0 * S0 + S1 if cls == 'dielectric' else 0)
        r = I - pred
        r = torch.where(sat, r.clamp(min=0), r)          # clipped: the true value is >= I; only pred < I counts
        sc = 1.4826 * (r - r.median()).abs().median() + 1e-9
        u = r / sc
        w = torch.where(u.abs() <= 1.345, torch.ones_like(u), 1.345 / u.abs().clamp(min=1e-12))
    return r, kt, F0


def fit_group(model, rows, classes=('matte', 'dielectric', 'metal'), roughness=None, n_env=32, n_light=32,
              max_texels=20000, emit_x=None, quiet=False, name=''):
    """compare matte / dielectric / metal for one group of texels on cross-view evidence; roughness is searched
    continuously (golden section on log alpha) unless given. Returns a report with each class's F, the change
    against matte with z (clusters), roughness, F0 or metal colour, and how many observations carried highlight
    signal."""
    t0 = time.time()
    G = GroupObs(model.S, rows, max_texels)
    rt = torch.as_tensor(G.rows, device=DEV)
    E = model.E(rt)                                                  # E / pi per texel
    Ed = E[G.t_t]
    A_d = (1 - G.s5)[:, None] * Ed                                   # dielectric diffuse direction
    cache = {}

    def shading(alpha):
        if alpha not in cache:
            cache[alpha] = spec_shading(model, G, alpha, n_env, n_light, emit_x=emit_x)
        return cache[alpha]

    res = {'group': name, 'texels': G.nt, 'observations': int(len(G.t)), 'classes': {}}
    r_m, k_m, _ = _fit_class(G, Ed, None, None, 'matte')
    # one scale for every class's loss (the matte fit's robust residual scale), so the F values are comparable
    sc0 = float(1.4826 * (r_m - r_m.median()).abs().median()) + 1e-9

    def huber(r):
        u = (r / sc0).abs()
        return torch.where(u <= 1.345, 0.5 * u * u, 1.345 * u - 0.5 * 1.345 ** 2)

    loss_m = huber(r_m).sum(1)
    res['classes']['matte'] = {'F': float(loss_m.sum())}
    cl = torch.as_tensor(G.cl[G.t], device=DEV); ncl = int(G.cl.max()) + 1

    for cls in [c for c in classes if c != 'matte']:
        A = A_d if cls == 'dielectric' else None

        def pair(sh, cls=cls):
            # dielectric: exact Fresnel expanded at the semantic F0; metal: Schlick
            return (sh['D0'], sh['D1']) if cls == 'dielectric' else (sh['S0'], sh['S1'])

        def F_at(la):
            S0, S1 = pair(shading(float(np.exp(la))))
            r, kt, F0 = _fit_class(G, A, S0, S1, cls)
            return float(huber(r).sum()), r, kt, F0
        if roughness is None:
            lo, hi = math.log(0.05 ** 2), math.log(1.0)          # roughness 0.05 .. 1 (alpha 0.0025 .. 1)
            gr = (math.sqrt(5) - 1) / 2
            a, b = hi - gr * (hi - lo), lo + gr * (hi - lo)
            fa, fb = F_at(a)[0], F_at(b)[0]
            for _ in range(9):
                if fa < fb:
                    hi, b, fb = b, a, fa; a = hi - gr * (hi - lo); fa = F_at(a)[0]
                else:
                    lo, a, fa = a, b, fb; b = lo + gr * (hi - lo); fb = F_at(b)[0]
            la = a if fa < fb else b
        else:
            la = math.log(roughness ** 2)
        F, r, kt, F0 = F_at(la)
        d = (loss_m - huber(r).sum(1))
        Dc = torch.zeros(ncl, device=DEV).index_add_(0, cl, d).cpu().numpy()
        z = float(Dc.sum() / max(math.sqrt(ncl) * Dc.std(), 1e-30))
        S0, S1 = pair(shading(float(np.exp(la))))
        sig = (S0.mean(1) > 0.05 * G.I_t.mean(1)).float().mean()
        ent = {'F': F, 'dF_vs_matte': float(res['classes']['matte']['F'] - F), 'z_vs_matte': z,
               'roughness': float(math.sqrt(math.exp(la))), 'highlight_obs_share': float(sig)}
        if cls == 'dielectric':
            ent['F0'] = float(F0[0])
        else:
            ent['metal_colour_median'] = kt.median(0).values.tolist()
        res['classes'][cls] = ent
    res['seconds'] = time.time() - t0
    if not quiet:
        line = ', '.join('%s F %.3g%s' % (c, v['F'], '' if c == 'matte' else ' (dF %.3g, z %.1f, r %.2f%s)' % (
            v['dF_vs_matte'], v['z_vs_matte'], v['roughness'], ', F0 %.3f' % v['F0'] if 'F0' in v else ', colour %s' % np.round(v['metal_colour_median'], 2).tolist()))
            for c, v in res['classes'].items())
        print('gloss %s (%d texels, %d obs, %.0fs): %s' % (name, G.nt, len(G.t), res['seconds'], line))
    return res
