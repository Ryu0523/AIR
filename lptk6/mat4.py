"""lptk4 materials, one model for every texel (STEP17 items 2e, 3, 4).

Photo of texel t in view v (Principled BSDF, Cycles 4):

    I_tv = a_t W_d(mu_o; alpha_t, F0_t)                          diffuse value a = (1 - m) base E / pi, layered under
         + (1 - m_t) s_d Sd_tv(alpha_t, F0_t)                    the dielectric highlight (white, exact Fresnel)
         + m_t s_m (c_t S0_tv(alpha_t) + S1_tv(alpha_t))         and the metal highlight (Schlick = F82 tint white)

- W_d = 1 - the highlight layer's albedo in the view direction: the lobe-averaged exact Fresnel (Cycles'
  closure_layering_weight with its generalized-Schlick albedo table), tabulated numerically (_tables).
- the microfacet lobe is GGX with height-correlated masking (Cycles); s_d, s_m are the multiple-scattering energy
  compensation of Cycles' multi-GGX: 1 + Fms (1 - E(mu_o)) / E(mu_o), Fms = Fss E_avg / (1 - Fss (1 - E_avg)), Fss
  the average Fresnel (metal: c + (1 - c) / 21; dielectric: of the exact equations).
- the unit the photos can decide (STEP17 item 4): a diffuse value a per texel (RGB); metallic m, metal colour
  (b = m c), roughness alpha (GGX, = roughness^2) and the dielectric's F0 (reported also as k = F0 / F0c, F0c the
  physical reference, IOR 1.4-1.7; F0 = 0: no highlight layer) shared by each connected part of the geometry
  (fit_materials_parts). The dielectric highlight and W_d use the exact Fresnel at the part's F0, as Cycles renders it
  (STEP19 F: a highlight linear in k under-predicted Cycles 1.15-2.4x at low F0). At a fixed F0 the model is linear in
  (a, m, b), solved exactly with its bounds; F0 by a 1-D profile; the roughness by another, alternating.
  Nothing is per material class; the parts come from the mesh, not from the agent. A version
  with every parameter per texel and neighbours coupled (fit_materials, joint_linear) is kept, not used: with ~6 views
  per texel rough diffuse and rough metal cannot be told apart, and the neighbour-difference widths measured from such
  noisy per-texel estimates are too wide to pool the evidence.
- a metal has no diffuse part: the base colour (1 - m) leaves is at most 1 for the bulk (median) of a part's texels;
  metal or not by the evidence (BIC: m and the metal colour are four more parameters; each part's own residual
  scale); weak parts shrink toward their object, objects toward the scene (DerSimonian-Laird spreads); observations
  weighted by their pixel footprint.
- highlight integrals: environment (photos at ray hits, declared emitters, the world) by half vectors drawn from a
  log-uniform mixture of GGX lobes over [alpha_min, 1] (stage 1, where the roughness is searched), then half centred
  on the part's roughness (stage 2, only parts with a highlight layer); explicit lights by points on them. Area lights
  and the sun are reached by both, combined by the balance heuristic (2e), so there is no roughness floor; a point or
  spot light has no area and only light sampling reaches it. One set of rays serves every roughness by re-weighting.
- alpha_min per part = the angular resolution of its incident light (median over its observations of the hit texel's
  size / hit distance, and the camera pixel's angle): a lobe narrower than that cannot be told apart in the photos;
  parts whose fit sits there are reported as below resolution.
Clipped observations are left out of the fits (lower bounds only).
"""
import math, time, os
import numpy as np
import torch

DEV = 'cuda'
PI = math.pi
IOR_PRIOR = (1.4, 1.7)          # physical data: common dielectrics (STEP17 section 2)
METAL_F0_MIN = 0.5              # physical data: the normal-incidence reflectance (grey) of common metals is 0.5-1.0


# ------------------------------------------------------------------ microfacet pieces (item 3)
def D_ggx(nh, a2):
    d = nh * nh * (a2 - 1) + 1
    return a2 / (PI * d * d).clamp(min=1e-30)


def _lam(mu, a2):
    mu = mu.clamp(min=1e-6)
    return (torch.sqrt(a2 + (1 - a2) * mu * mu) - mu) / (2 * mu)


def G2(mo, mi, a2):
    """height-correlated Smith masking-shadowing (Heitz 2014), as in Cycles"""
    return 1 / (1 + _lam(mo, a2) + _lam(mi, a2))


def F_diel(c, n):
    """unpolarised reflectance at a dielectric interface of relative IOR n, c = cos(angle to the half vector)"""
    g = torch.sqrt((n * n - 1 + c * c).clamp(min=0))
    A = (g - c) / (g + c).clamp(min=1e-9)
    B = (c * (g + c) - 1) / (c * (g - c) + 1)
    return 0.5 * A * A * (1 + B * B)


def ior_of(F0):
    s = torch.sqrt(torch.as_tensor(F0).clamp(1e-6, 0.81))
    return (1 + s) / (1 - s)


def F0_of(n):
    return ((n - 1) / (n + 1)) ** 2


def ior_exact(F0):
    """relative IOR of a dielectric of normal reflectance F0, without a lower clamp: F0 = 0 gives n = 1, no interface and
    no reflection at any angle (ior_of's clamp at 1e-6 leaves ~0.08 at 3 degrees from grazing)"""
    s = torch.sqrt(torch.as_tensor(F0).clamp(0, 0.81))
    return (1 + s) / (1 - s)


# ------------------------------------------------------------------ the dielectric highlight at any F0 (STEP19 F)
F0_MAX = 0.16      # the largest dielectric F0 searched (IOR 2.33, the Fbar table's end)
F0_NODES = 13      # nodes of the interpolation in F0 (amount of computation; count chosen by the measured error, f0_nodes)
_ND = {}


def f0_nodes():
    """F0 nodes uniform in s = sqrt(F0) on [0, sqrt(F0_MAX)] and the natural cubic spline in s through them (K maps the
    node values to the spline's second derivatives). The exact Fresnel is smooth in s; in F0 itself it is steep near 0
    at grazing angles. Used only to locate the best F0 (the profile over F0); the fit at the chosen F0 uses the exact
    Fresnel. Measured (STEP19): max relative error of F over the half-vector cosine c >= 0.1, 13 nodes: 7e-4 for
    F0 >= 0.02, 5e-3 for F0 >= 0.005 (9 nodes: 2e-3, 3e-2). On bedroom v0000's observations (alpha 0.01-0.6): the
    highlight's relative error has median <= 2e-4 for F0 >= 0.02, 1e-3 at F0 0.005, 1.5e-2 at F0 0.002; error / photo
    99th percentile <= 1.4e-3 for F0 >= 0.005 (photo noise ~2%)."""
    if _ND:
        return _ND
    J = F0_NODES
    sn = torch.linspace(0, math.sqrt(F0_MAX), J, device=DEV, dtype=torch.float64)
    h = float(sn[1] - sn[0])
    T = torch.zeros((J - 2, J - 2), dtype=torch.float64, device=DEV)
    D = torch.zeros((J - 2, J), dtype=torch.float64, device=DEV)
    for i in range(J - 2):
        T[i, i] = 4
        if i > 0:
            T[i, i - 1] = 1
        if i < J - 3:
            T[i, i + 1] = 1
        D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
    K = torch.zeros((J, J), dtype=torch.float64, device=DEV)
    K[1:-1] = torch.linalg.solve(T, D) * 6 / h ** 2
    _ND.update({'s': sn.float(), 'F0': (sn ** 2).float(), 'n': ior_exact(sn ** 2).float(), 'K': K.float(), 'h': h})
    return _ND


def f0_weights(F0):
    """(n,) -> (n, J): the spline's value at F0 of a function known at the nodes is weights @ node values"""
    nd = f0_nodes(); J = len(nd['s']); h = nd['h']
    s = torch.sqrt(F0.clamp(0, F0_MAX))
    i = torch.clamp((s / h).floor().long(), 0, J - 2)
    t = ((s - nd['s'][i]) / h).clamp(0, 1)
    ar = torch.arange(len(F0), device=DEV)
    W = torch.zeros((len(F0), J), device=DEV)
    W[ar, i] = 1 - t
    W[ar, i + 1] += t
    W += ((h * h / 6) * ((1 - t) ** 3 - (1 - t)))[:, None] * nd['K'][i] + ((h * h / 6) * (t ** 3 - t))[:, None] * nd['K'][i + 1]
    return W


def D_mix(nh, a0, Lw, a1=None):
    """GGX D mixed over alpha log-uniform on [a0, a1] (Lw = ln(a1 / a0); a1 = 1 by default), in closed form:
    int a^2 / (pi (c a^2 + s)^2) da / (a Lw) = (1 / (2 pi c Lw)) (1 / (c a0^2 + s) - 1 / (c a1^2 + s)), c = nh^2,
    s = 1 - c"""
    c = (nh * nh).clamp(min=1e-12)
    s = (1 - c).clamp(min=0)
    top = 1.0 if a1 is None else 1 / (c * a1 * a1 + s).clamp(min=1e-30)
    return (1 / (2 * PI * c * Lw)) * (1 / (c * a0 * a0 + s).clamp(min=1e-30) - top)


def favg_diel(F0):
    """average Fresnel 2 int F(mu) mu dmu of a dielectric (k,) -> (k,)"""
    mu = (torch.arange(256, device=DEV) + 0.5) / 256
    return 2 * (F_diel(mu[None], ior_of(F0)[:, None]) * mu[None]).mean(1)


_T = {}


def _tables():
    """numerical tables (MC, 4096 half vectors per cell; table resolution is numerical, not a model choice):
    E(mu, alpha) single-scattering albedo of the GGX lobe without Fresnel; E_avg(alpha); Fbar(mu, alpha, F0) the
    lobe-averaged exact dielectric Fresnel. Axes: alpha log-spaced 1e-4..1, mu midpoints, F0 0..0.16."""
    if _T:
        return _T
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_mat4_tables_v2.pt')
    if os.path.exists(p):
        _T.update(torch.load(p, map_location=DEV))
        _T['Fbar'][:, :, 0] = 0          # F0 = 0: no interface (the table was made with ior_of's clamp)
        return _T
    la = torch.linspace(math.log(1e-4), 0.0, 49, device=DEV)
    mus = (torch.arange(64, device=DEV) + 0.5) / 64
    f0s = torch.linspace(0.0, 0.4, 17, device=DEV) ** 2                  # 0 .. 0.16 (0: no highlight layer)
    n_s = 4096
    g = torch.Generator(device=DEV); g.manual_seed(0)
    E = torch.zeros((len(la), len(mus)), device=DEV)
    Fb = torch.zeros((len(la), len(mus), len(f0s)), device=DEV)
    nior = ior_of(f0s)
    for ia, a in enumerate(la.exp()):
        a2 = a * a
        u = torch.rand((len(mus), n_s, 2), generator=g, device=DEV)
        ct = torch.sqrt((1 - u[..., 0]) / (1 + (a2 - 1) * u[..., 0])); st = (1 - ct * ct).clamp(min=0).sqrt()
        ph = 2 * PI * u[..., 1]
        h = torch.stack([st * ph.cos(), st * ph.sin(), ct], -1)
        o = torch.stack([(1 - mus * mus).sqrt(), torch.zeros_like(mus), mus], -1)[:, None]
        oh = (o * h).sum(-1)
        i = 2 * oh[..., None] * h - o
        mi = i[..., 2]
        w = torch.where((mi > 0) & (oh > 0), G2(mus[:, None], mi, a2) * oh / (mus[:, None] * ct.clamp(min=1e-9)), torch.zeros_like(oh))
        E[ia] = w.mean(1)
        Fv = F_diel(oh.clamp(0, 1)[..., None], nior)                       # (mu, n, F0)
        Fb[ia] = (w[..., None] * Fv).sum(1) / w.sum(1).clamp(min=1e-30)[:, None]
    mu_e = (torch.arange(256, device=DEV) + 0.5) / 256
    Eavg = torch.stack([2 * (_interp1(E[ia], mus, mu_e) * mu_e).mean() for ia in range(len(la))])
    Fb[:, :, 0] = 0
    _T.update({'la': la, 'mu': mus, 'f0': f0s, 'E': E, 'Eavg': Eavg, 'Fbar': Fb})
    torch.save({k: v.cpu() for k, v in _T.items()}, p)
    return _T


def _interp1(y, x, xq):
    i = torch.clamp(torch.searchsorted(x.contiguous(), xq.contiguous()) - 1, 0, len(x) - 2)
    w = ((xq - x[i]) / (x[i + 1] - x[i])).clamp(0, 1)
    return y[i] * (1 - w) + y[i + 1] * w


def _idx(x, xq):
    i = torch.clamp(torch.searchsorted(x.contiguous(), xq.contiguous()) - 1, 0, len(x) - 2)
    return i, ((xq - x[i]) / (x[i + 1] - x[i])).clamp(0, 1)


def lobe_E(mu, alpha):
    """E(mu, alpha), E_avg(alpha) from the tables (bilinear in log alpha, mu)"""
    T = _tables()
    ia, wa = _idx(T['la'], torch.log(alpha.clamp(1e-4, 1)).contiguous())
    im, wm = _idx(T['mu'], mu.clamp(T['mu'][0], T['mu'][-1]).contiguous())
    E = T['E']
    e = (E[ia, im] * (1 - wa) * (1 - wm) + E[ia + 1, im] * wa * (1 - wm) + E[ia, im + 1] * (1 - wa) * wm + E[ia + 1, im + 1] * wa * wm)
    ea = T['Eavg'][ia] * (1 - wa) + T['Eavg'][ia + 1] * wa
    return e.clamp(min=1e-4), ea.clamp(min=1e-4)


def lobe_Fbar(mu, alpha, F0):
    """lobe-averaged exact dielectric Fresnel (trilinear); W_d = 1 - Fbar"""
    T = _tables()
    ia, wa = _idx(T['la'], torch.log(alpha.clamp(1e-4, 1)).contiguous())
    im, wm = _idx(T['mu'], mu.clamp(T['mu'][0], T['mu'][-1]).contiguous())
    jf, wf = _idx(T['f0'], F0.clamp(T['f0'][0], T['f0'][-1]).contiguous())
    Fb = T['Fbar']
    out = 0
    for da, wa_ in ((0, 1 - wa), (1, wa)):
        for dm, wm_ in ((0, 1 - wm), (1, wm)):
            for df, wf_ in ((0, 1 - wf), (1, wf)):
                out = out + Fb[ia + da, im + dm, jf + df] * wa_ * wm_ * wf_
    return out


def ms_scale(E, Ea, Fss):
    """Cycles' multi-GGX energy compensation of the single-scattering lobe"""
    Fms = Fss * Ea / (1 - Fss * (1 - Ea)).clamp(min=1e-6)
    return 1 + Fms * (1 - E) / E


# ------------------------------------------------------------------ rays for one set of observations
class Rays:
    """environment samples of every observation (stored, re-weighted for any alpha) and light samples of every texel"""


def _translucent_along(model, S, tt, ctx, Hp, D, ob, em, rr, Lh):
    """STEP19 B (trans4): a ray that meets a translucent texel h reads what h sends along it: its photo minus tau_s x
    the cameras' average behind h, plus tau_s x what is behind h along this ray (the ray continued through the sheet:
    the first explicit light, else the surface, else the world). Highlight rays are sampled from the lobe only here,
    the lights' own samples treat the sheet as opaque, so nothing is counted twice."""
    import trans4
    trm = S.translucent_obj_t[ob] & ~em & (rr >= 0)
    if not trm.any():
        return Lh
    q = trm.nonzero().squeeze(1)
    sl_ = ctx['slot'][rr[q]]
    ok = sl_ >= 0
    q, sl_ = q[ok], sl_[ok]
    if not len(q):
        return Lh
    c = S.trans_idx_t[ob[q]]
    Hq, Dq = Hp[q], D[q]
    O2 = Hq + Dq * (4 * S.offset_t(Hq))
    U2, Lm2, var2, esc2, kn2 = trans4.behind(S, model.lights, O2, Dq)
    w = torch.as_tensor(model.world, dtype=torch.float32, device=DEV)
    X = torch.as_tensor(np.array([L_['x'] for L_ in model.lights], float).reshape(-1, 3), dtype=torch.float32, device=DEV)
    xs = {L_['name']: X[i] for i, L_ in enumerate(model.lights)}
    Xc = torch.stack([xs.get(nm, torch.zeros(3, device=DEV)) for nm in model.ctx_names]) if model.ctx_names else torch.zeros((0, 3), device=DEV)
    Cv = ctx['Cm'][sl_] + ctx['Cw'][sl_][:, None] * w
    if Xc.shape[0]:
        Cv = Cv + ctx['C_unit'][sl_] @ Xc
    Lb = Lm2 + esc2.float()[:, None] * w + (U2 @ X if X.shape[0] else 0)
    Lb = torch.where(kn2[:, None], Lb, Cv)                       # unknown behind: the cameras' average stands in
    Lh = Lh.clone()
    Lh[q] = (Lh[q] + tt[c] * (Lb - Cv)).clamp(min=0)
    return Lh


def _light_frame_hits(model, O, D, tmax):
    """explicit area lights hit by rays before tmax: (light index, distance, cos at the light) or -1"""
    import lights4
    k = len(O)
    which = torch.full((k,), -1, dtype=torch.int64, device=DEV)
    tb = tmax.clone(); cl = torch.zeros(k, device=DEV)
    for li, L in enumerate(model.lights):
        if L['type'] != 'area':
            continue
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
        which = torch.where(ok, li, which); tb = torch.where(ok, t, tb); cl = torch.where(ok, -dz, cl)
    return which, tb, cl


def _light_area(L):
    sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
    return float(sz[0]) * float(sz[1]) * (PI / 4 if L.get('shape', 'rect') == 'disk' else 1.0)


def trace(model, G, a_c, beta, a0, n_env, n_light, seed, emit_x=None, a1=None):
    """samples for the observations of G (gloss4.GroupObs). Per texel: proposal centre a_c (k,), its weight beta
    (scalar), the lower end a0 (k,) of the log-uniform part. Returns a dict of tensors on the GPU."""
    import core4, lights4, fitlights4
    S = model.S
    rows_t = torch.as_tensor(G.rows, device=DEV)
    nobs = len(G.t)
    U = core4.texel_strat(rows_t, n_env, 2, seed)                        # (nt, n, 2) each texel its own directions
    Um = core4.texel_u01(rows_t, n_env, 1, seed + 5)[..., 0]            # (nt, n) which lobe of the mixture
    N = G.N[G.t_t]; o = G.o; mo = G.cos_o
    tt, bb = core4.frame_t(N)
    t_ = G.t_t
    a0o = a0[t_]; aco = a_c[t_]
    a1o = torch.ones_like(a0o) if a1 is None else a1[t_]      # lptk6: the log-uniform part on [a0, a1] (default a1 = 1)
    Lw = torch.log(a1o / a0o)
    emit_mask = torch.zeros(len(S.names), dtype=torch.bool, device=DEV)
    emit_rad = torch.zeros((len(S.names), 3), device=DEV)
    for k, v in (emit_x or {}).items():
        emit_mask[k] = True; emit_rad[k] = torch.as_tensor(v, dtype=torch.float32, device=DEV)
    world = torch.as_tensor(model.world, dtype=torch.float32, device=DEV)
    suns = [(li, L) for li, L in enumerate(model.lights) if L['type'] == 'sun']
    area = [L['type'] == 'area' for L in model.lights]
    out = {k: torch.zeros((nobs, n_env), device=DEV) for k in ('nh', 'mi', 'oh', 'Dp')}
    out['L'] = torch.zeros((nobs, n_env, 3), device=DEV)
    res_hit = torch.zeros(nobs, device=DEV)                              # median hit texel size / distance
    chunk = max(1, 6_000_000 // n_env)
    nls = n_light
    tt_ = model.tau_t() if hasattr(model, 'tau_t') else None       # STEP19 B: the sheets' tau_s, None when none
    ctx_ = getattr(S, 'trans_ctx', None)
    if ctx_ is None:
        tt_ = None
    for s in range(0, nobs, chunk):
        sl = slice(s, min(nobs, s + chunk)); m = sl.stop - sl.start
        u = U[t_[sl]]; um = Um[t_[sl]]
        # which lobe: the centre with probability beta, else alpha log-uniform on [a0, 1]
        lo = um >= beta
        uu = ((um - beta) / max(1 - beta, 1e-9)).clamp(0, 1)
        al = torch.where(lo, a1o[sl, None] * torch.exp(-Lw[sl, None] * (1 - uu)), aco[sl, None].expand_as(uu))
        a2s = al * al
        ct = torch.sqrt((1 - u[..., 0]) / (1 + (a2s - 1) * u[..., 0]).clamp(min=1e-12)).clamp(max=1)
        st = (1 - ct * ct).clamp(min=0).sqrt(); ph = 2 * PI * u[..., 1]
        H = (st * ph.cos())[..., None] * tt[sl, None] + (st * ph.sin())[..., None] * bb[sl, None] + ct[..., None] * N[sl, None]
        oh = (o[sl, None] * H).sum(-1)
        Li = 2 * oh[..., None] * H - o[sl, None]
        mi = (Li * N[sl, None]).sum(-1)
        nh = ct
        ok = (mi > 0) & (oh > 0)
        a2c = (aco[sl] ** 2)[:, None]
        Dp = beta * D_ggx(nh, a2c) + (1 - beta) * D_mix(nh, a0o[sl, None], Lw[sl, None], a1o[sl, None])
        # STEP20: ray origins spread over each observation's texel: its photo value averages the texel's area, so
        # traced from the centre alone a sharp lobe fits like a rough one (mirrors: roughness 0.07 instead of 0)
        rq = rows_t[t_[sl]]
        Pa = S.texel_points_t(rq, core4.texel_u01(rq, n_env, 2, seed + core4.POS_SEED))
        O = Pa + N[sl][:, None] * S.offset_t(Pa)
        thit, pid = S.cast_t(O, Li)
        hit = torch.isfinite(thit)
        L = torch.zeros((m * n_env, 3), device=DEV)
        L[~hit] = world
        unk = torch.zeros(m * n_env, dtype=torch.bool, device=DEV)
        rres = torch.full((m * n_env,), float('nan'), device=DEV)
        Of, Df = O.reshape(-1, 3), Li.reshape(-1, 3)
        if hit.any():
            Hp = Of[hit] + Df[hit] * thit[hit, None]
            # STEP19 C: faces no photo saw read the face fill (state 5) when the model has one
            Lh, stt, rr = S.lookup_t(pid[hit], Hp, with_row=True, D=Df[hit])
            ob = S.obj_t[pid[hit]]
            em = emit_mask[ob]
            Lh[em] = emit_rad[ob[em]]
            fm = (stt == 3) & ~em
            Lh[fm] = 0
            hidx = hit.nonzero().squeeze(1)
            unk[hidx[fm]] = True
            if tt_ is not None:
                Lh = _translucent_along(model, S, tt_, ctx_, Hp, Df[hit], ob, em, rr, Lh)
            L[hit] = Lh
            ff = rr >= 0
            rres[hidx[ff]] = S.cell_t[rr[ff]] / thit[hit][ff].clamp(min=1e-6)
        # explicit area lights and the sun along the same rays, weighted by the balance heuristic against light sampling
        if any(area) or suns:
            pb = (Dp * nh / (4 * oh.clamp(min=1e-9))).reshape(-1)         # this proposal's pdf of the direction
            tm = torch.where(hit, thit, torch.full_like(thit, float('inf')))
            if any(area):
                wh, tl, cl = _light_frame_hits(model, Of, Df, tm)
                for li, L_ in enumerate(model.lights):
                    if not area[li]:
                        continue
                    q = wh == li
                    if q.any():
                        pl = tl[q] ** 2 / (_light_area(L_) * cl[q].clamp(min=1e-9))
                        wmis = n_env * pb[q] / (n_env * pb[q] + nls * pl)
                        L[q] = L[q] * 0 + torch.as_tensor(fitlights4.lamp_radiance(L_), dtype=torch.float32, device=DEV) * wmis[:, None]
                        if hit.any():
                            pass
            for li, L_ in suns:
                dl = -torch.as_tensor(L_['direction'], dtype=torch.float32, device=DEV); dl = dl / dl.norm()
                half = 0.5 * float(L_.get('angle', 0.00918))
                omega = 2 * PI * (1 - math.cos(half))
                q = (~hit) & ((Df @ dl) >= math.cos(half))
                if q.any():
                    wmis = n_env * pb[q] / (n_env * pb[q] + nls / omega)
                    L[q] = L[q] + torch.as_tensor(L_['x'], dtype=torch.float32, device=DEV) / omega * wmis[:, None]
        L = L.reshape(m, n_env, 3)
        if getattr(S, 'unknown', 'mean_known') != 'zero':
            un = unk.reshape(m, n_env); kn = (~un & ok).float()
            mk = (L * kn[..., None]).sum(1) / kn.sum(1).clamp(min=1)[:, None]
            L = torch.where(un[..., None], mk[:, None], L)
        L = L * ok[..., None]
        out['nh'][sl] = nh; out['mi'][sl] = mi.clamp(min=1e-6); out['oh'][sl] = oh.clamp(min=1e-6); out['Dp'][sl] = Dp
        out['L'][sl] = L
        rr_ = rres.reshape(m, n_env)
        res_hit[sl] = torch.nanmedian(rr_, dim=1).values.nan_to_num(0)
    # explicit lights: points on them, visibility once per texel (each texel its own points)
    Pt = S.texel_points_t(rows_t, core4.texel_u01(rows_t, n_light, 2, seed + 1 + core4.POS_SEED))   # over the texel (STEP20)
    ULt = core4.texel_strat(rows_t, n_light, 3, seed + 1)
    lw, lc, lp, lx = [], [], [], []
    for li, Lt in enumerate(model.lights):
        if Lt['type'] == 'emitter':
            continue
        w_, dist, contrib = lights4.sample(S, Lt, Pt, G.N, ULt)
        live = contrib > 0
        if live.any():
            O = Pt + G.N[:, None] * S.offset_t(Pt)
            dd = dist - (w_ * (G.N[:, None] * S.offset_t(Pt))).sum(-1)
            occ = torch.zeros_like(live)
            occ[live] = S.occluded_t(O[live], w_[live], (dd[live] * (1 - 1e-4)).clamp(min=0))
            contrib = contrib * (~occ)
        if Lt['type'] == 'area':
            x, y, z = lights4.frame(Lt['direction'], Lt.get('xaxis'))
            cosl = (-w_ * z).sum(-1).clamp(min=1e-9)
            pl = dist ** 2 / (_light_area(Lt) * cosl)
        elif Lt['type'] == 'sun':
            half = 0.5 * float(Lt.get('angle', 0.00918))
            pl = torch.full_like(contrib, 1 / (2 * PI * (1 - math.cos(half))))
        else:
            pl = torch.full_like(contrib, float('inf'))                   # no area: light sampling only
        lw.append(w_); lc.append(contrib); lp.append(pl); lx.append(torch.as_tensor(Lt['x'], dtype=torch.float32, device=DEV))
    out.update({'lw': lw, 'lc': lc, 'lp': lp, 'lx': lx, 'n_env': n_env, 'n_light': n_light, 'beta': beta,
                'a_c': a_c, 'a0': a0, 'a1': a1, 'res_hit': res_hit})
    return out


def _precompute(G, R, F0_o, F0_o2=None):
    """everything of the integrals that does not depend on alpha (Fresnel at F0_o, and at F0_o2 if given, the
    balance-heuristic weights, light directions' half vectors), once per set of rays: the roughness search then only
    re-weights.
    The explicit lights (STEP26 section 44 item 19): one table 'lt' of the light samples that contribute (contribution
    not 0: inside the light's cone, on its emitting side, above the texel's horizon, not blocked), the lights after one
    another: per entry its observation 'o', its light 'l' (a row of 'x', the strengths), the half-vector and incident
    cosines 'nh', 'ci', the plain weight 'g' and the cosine 'oh' (_light_table; 2026-11-20: the Fresnel parts are made
    from g and oh where integrals() reads them, and the table is kept with the rays, since it does not depend on F0). A sample contributing exactly 0 adds 0 to every sum and is
    not stored: one dense set of arrays per light took observations x samples x lights x 32 bytes - 40 GB for the
    60,000 sampled texels of one region in a scene with 53 lights, most of which reach none of them."""
    mo = G.cos_o
    n1 = ior_exact(F0_o)[:, None]
    Fd = F_diel(R['oh'], n1); f5 = (1 - R['oh']) ** 5
    L = R['L']
    pre = {'env': (L * Fd[..., None], L * (1 - f5)[..., None], L * f5[..., None]),
           # a ray whose proposal density is 0 is no sample of the proposal: weight 0 (dividing by a floor instead
           # overflowed single precision where the view's cosine is at its own floor, and inf x radiance 0 = NaN)
           'wbase': torch.where(R['Dp'] > 0, R['oh'] / (R['Dp'].clamp(min=1e-30) * mo[:, None] * R['nh'].clamp(min=1e-6)),
                                torch.zeros_like(R['oh'])), 'F0': F0_o,
           'F02': F0_o2, 'env2': None, 'lt': None}
    n2 = None
    if F0_o2 is not None:
        n2 = ior_exact(F0_o2)[:, None]
        pre['env2'] = L * F_diel(R['oh'], n2)[..., None]
    pre['n1f'] = n1[:, 0]; pre['n2f'] = None if n2 is None else n2[:, 0]   # integrals() makes the Fresnel parts with these
    if '_lt' not in R:
        R['_lt'] = _light_table(G, R)            # does not depend on F0: once per set of rays
    pre['lt'] = R['_lt']
    return pre


def _light_table(G, R):
    """the explicit lights' table of _precompute: per contributing (observation, light sample) entry its observation
    'o', its light 'l' (a row of 'x', the strengths), 'nh', 'ci', the weight 'g' and the cosine 'oh'; the parts that
    depend on F0 are made from g and oh where they are read (integrals). Counted per light first, each column
    allocated once and filled light by light (the same computation per light as when each light was a piece of its
    own; the entries in the same order)."""
    t_ = G.t_t; mo = G.cos_o; o = G.o; N = G.N[t_]
    beta, n_env, nls = R['beta'], R['n_env'], R['n_light']
    a0o = R['a0'][t_]; aco = R['a_c'][t_]
    a1o = torch.ones_like(a0o) if R.get('a1') is None else R['a1'][t_]
    Lw = torch.log(a1o / a0o)
    ac2 = aco ** 2
    lights = [(c_, wl_, pl_, x_) for wl_, c_, pl_, x_ in zip(R['lw'], R['lc'], R['lp'], R['lx'])]
    cnt = [int((c_ != 0)[t_].sum()) for c_, _, _, _ in lights]
    n = sum(cnt)
    if n == 0:
        return None
    f32 = dict(dtype=torch.float32, device=DEV)
    lt = {'o': torch.empty(n, dtype=torch.int32, device=DEV), 'l': torch.empty(n, dtype=torch.int16, device=DEV),
          'nh': torch.empty(n, **f32), 'ci': torch.empty(n, **f32), 'g': torch.empty(n, **f32), 'oh': torch.empty(n, **f32)}
    if R.get('keep_j'):          # each entry's sample on its light: integrals(var=...) pairs neighbouring samples
        assert nls <= 256, nls
        lt['j'] = torch.empty(n, dtype=torch.uint8, device=DEV)
    xs = []
    s = 0
    for (c_, wl_, pl_, x_), k in zip(lights, cnt):
        if k == 0:
            continue
        oi, sj = (c_ != 0)[t_].nonzero(as_tuple=True)       # the (observation, sample) pairs of this light that contribute
        ti = t_[oi]
        wl = wl_[ti, sj]; c = c_[ti, sj]; pl = pl_[ti, sj]
        oo = o[oi]; Nn = N[oi]
        Hh = wl + oo; Hh = Hh / Hh.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        ci = (wl * Nn).sum(-1).clamp(min=1e-6)
        nhl = (Hh * Nn).sum(-1).clamp(min=0)
        ohl = (oo * Hh).sum(-1).clamp(min=1e-6)
        Dpl = beta * D_ggx(nhl, ac2[oi]) + (1 - beta) * D_mix(nhl, a0o[oi], Lw[oi], a1o[oi])
        pb = Dpl * nhl / (4 * ohl)
        wm = torch.where(torch.isfinite(pl), nls * pl / (nls * pl + n_env * pb).clamp(min=1e-30), torch.ones_like(pl))
        g = PI * c * wm / (4 * ci * mo[oi])
        sl = slice(s, s + k)
        lt['o'][sl] = oi.to(torch.int32); lt['l'][sl] = len(xs)
        lt['nh'][sl] = nhl; lt['ci'][sl] = ci; lt['g'][sl] = g; lt['oh'][sl] = ohl
        if 'j' in lt:
            lt['j'][sl] = sj.to(torch.uint8)
        xs.append(x_)
        s += k
        del oi, sj, ti, wl, c, pl, oo, Nn, Hh, ci, nhl, ohl, Dpl, pb, wm, g
    lt['x'] = torch.stack(xs)
    return lt


LT_CHUNK = 8_000_000      # entries of the lights' table handled at a time (work / memory; no estimate depends on it)


def _lt_pieces(lt):
    """the lights' table in pieces of LT_CHUNK entries: (slice, the entries' observations, their lights' strengths in
    double precision (entries, 3))"""
    n = len(lt['o'])
    for s in range(0, n, LT_CHUNK):
        sl = slice(s, min(n, s + LT_CHUNK))
        yield sl, lt['o'][sl].long(), lt['x'][lt['l'][sl].long()].double()


def integrals(G, R, alpha_o, F0_o, F0_o2=None, chunk=400_000, var=None):
    """per observation at alpha_o (nobs,) and F0_o (nobs,; fixed for one set of rays): Sd (3) exact dielectric
    Fresnel, S0, S1 (3) the two Schlick parts; the alpha-independent parts are cached in R. Returns (Sd, S0, S1, Sd2),
    Sd2 the dielectric part at a second F0 per observation F0_o2 (None if not given).
    var = (cd (nobs,), c0 (nobs, 3), c1 (nobs, 3)): also, for the highlight cd Sd + c0 S0 + c1 S1 these samples give,
    a dict: 'lights' (nobs, 3) the part of it that the explicit lights' samples give (the rest is the environment
    rays'), and the Monte Carlo variances (grey) of the two parts, 'v_env' and 'v_lights' (nobs,). Environment rays:
    from neighbouring cells of their stratified grid (samples 2 i and 2 i + 1, core4.texel_strat; as core4's last_var:
    slightly high where the integrand changes from cell to cell, never low). Also the two halves of the environment
    rays (the pairs of cells taken alternately; which half is called the first is drawn per observation, so that the
    two are exchangeable): 'env_a' (nobs, 3) the first half's mean (the second's is twice the whole minus it) and
    'v_a', 'v_b' the variances of the two halves' means (None when the rays are not a multiple of 4): a half's
    variance is independent of the other half's value. Explicit lights (the table must hold each
    entry's sample, R['keep_j'] before the first call): the same pairs among one light's samples at one observation, a
    sample that is not stored adding 0."""
    pre = R.get('_pre')
    same2 = (F0_o2 is None) or (pre is not None and pre['F02'] is not None and torch.equal(pre['F02'], F0_o2))
    if pre is None or not torch.equal(pre['F0'], F0_o) or not same2:
        pre = R['_pre'] = None                          # the old tables first (memory)
        pre = R['_pre'] = _precompute(G, R, F0_o, F0_o2)
    two = F0_o2 is not None
    nobs = len(G.t)
    mo = G.cos_o
    Sd = torch.zeros((nobs, 3), device=DEV); S0 = torch.zeros_like(Sd); S1 = torch.zeros_like(Sd)
    Sd2 = torch.zeros_like(Sd) if two else None
    VH = VL = HL = None
    if var is not None:
        cd, c0, c1 = var
        VH = torch.zeros(nobs, device=DEV); VL = torch.zeros(nobs, device=DEV); HL = torch.zeros((nobs, 3), device=DEV)
        halves = R['n_env'] % 4 == 0
        EA = torch.zeros((nobs, 3), device=DEV) if halves else None
        VA = torch.zeros(nobs, device=DEV) if halves else None; VB = torch.zeros(nobs, device=DEV) if halves else None
        gen = torch.Generator(device=DEV); gen.manual_seed(977)
    LFd, LF0, LF1 = pre['env']
    for s in range(0, nobs, chunk):
        sl = slice(s, min(nobs, s + chunk))
        a2 = (alpha_o[sl] ** 2)[:, None]
        w = D_ggx(R['nh'][sl], a2) * G2(mo[sl, None], R['mi'][sl], a2) * pre['wbase'][sl]
        if var is not None:
            for s2 in range(sl.start, sl.stop, 50_000):      # each ray's share of the highlight, grey (in pieces: memory)
                q = slice(s2, min(sl.stop, s2 + 50_000))
                y_ = w[q.start - sl.start:q.stop - sl.start, :, None] * (cd[q, None, None] * LFd[q] + c0[q, None, :] * LF0[q]
                                                                          + c1[q, None, :] * LF1[q])
                x_ = y_.mean(-1)
                n_ = x_.shape[1]
                if halves:
                    d2 = (x_[:, 0::2] - x_[:, 1::2]) ** 2
                    va = d2[:, 0::2].sum(1) / (n_ // 2) ** 2; vb = d2[:, 1::2].sum(1) / (n_ // 2) ** 2
                    ya = y_.reshape(len(x_), n_ // 4, 4, 3)
                    ea = ya[:, :, :2].mean((1, 2)); eb = ya[:, :, 2:].mean((1, 2))
                    swap = torch.rand(len(x_), device=DEV, generator=gen) < 0.5
                    EA[q] = torch.where(swap[:, None], eb, ea)
                    VA[q] = torch.where(swap, vb, va); VB[q] = torch.where(swap, va, vb)
                    VH[q] = (va + vb) / 4
                    d2 = va = vb = ya = ea = eb = swap = None
                else:
                    VH[q] = ((x_[:, 0::2] - x_[:, 1::2]) ** 2).sum(1) / n_ ** 2 if n_ % 2 == 0 else x_.var(1) / n_
            x_ = y_ = None
        Sd[sl] = (w[..., None] * LFd[sl]).mean(1)
        S0[sl] = (w[..., None] * LF0[sl]).mean(1)
        S1[sl] = (w[..., None] * LF1[sl]).mean(1)
        if two:
            Sd2[sl] = (w[..., None] * pre['env2'][sl]).mean(1)
    lt = pre.get('lt')
    if lt is not None:
        # the explicit lights: per observation the sum over its entries of the table / the samples per light (= the
        # mean over all of a light's samples, the others being 0), summed over the lights; in double precision
        nls = R['n_light']
        a2o = alpha_o ** 2
        n1f, n2f = pre['n1f'], pre['n2f']
        acc = [torch.zeros((nobs, 3), dtype=torch.float64, device=DEV) for _ in range(4 if two else 3)]
        yv = torch.empty(len(lt['o']), dtype=torch.float32, device=DEV) if var is not None else None
        for sl, ob, x in _lt_pieces(lt):
            a2 = a2o[ob]
            f = (D_ggx(lt['nh'][sl], a2) * G2(mo[ob], lt['ci'][sl], a2)).double()
            g = lt['g'][sl]; oh = lt['oh'][sl]; f5 = (1 - oh) ** 5
            parts = [g * F_diel(oh, n1f[ob]), g * (1 - f5), g * f5] + ([g * F_diel(oh, n2f[ob])] if two else [])
            for A_, p_ in zip(acc, parts):
                A_.index_add_(0, ob, (f * p_)[:, None] * x)
            if var is not None:      # each entry's share of the highlight (grey), before the division by the samples
                yv[sl] = (f[:, None] * (cd[ob, None] * parts[0][:, None] + c0[ob] * parts[1][:, None]
                                        + c1[ob] * parts[2][:, None]) * x).mean(-1).float()
        if var is not None:
            # pairs of neighbouring samples (2 i, 2 i + 1) of one light at one observation; the entries of a light are
            # in the order (observation, sample), so the two of a pair are next to each other where both are stored;
            # an entry alone: its partner added 0
            assert nls % 2 == 0 and 'j' in lt, "R['keep_j'] before the first integrals() of these rays"
            o_, l_, j_ = lt['o'], lt['l'], lt['j']
            first = torch.zeros(len(yv), dtype=torch.bool, device=DEV)
            first[:-1] = (o_[:-1] == o_[1:]) & (l_[:-1] == l_[1:]) & ((j_[:-1] // 2) == (j_[1:] // 2))
            dv = yv.clone()
            dv[:-1] -= torch.where(first[:-1], yv[1:], torch.zeros_like(yv[1:]))
            dv[1:][first[:-1]] = 0
            VL = (torch.zeros(nobs, dtype=torch.float64, device=DEV).index_add_(0, o_.long(), dv.double() ** 2)
                  / float(nls) ** 2).float()
            HL = ((cd[:, None] * acc[0] + c0 * acc[1] + c1 * acc[2]) / nls).float()
            yv = dv = first = None
        Sd += (acc[0] / nls).float(); S0 += (acc[1] / nls).float(); S1 += (acc[2] / nls).float()
        if two:
            Sd2 += (acc[3] / nls).float()
    if var is not None:
        return Sd, S0, S1, Sd2, {'v_env': VH, 'v_lights': VL, 'lights': HL, 'env_a': EA, 'v_a': VA, 'v_b': VB}
    return Sd, S0, S1, Sd2


def node_integrals(G, R, alpha_o, chunk=50_000):
    """the dielectric highlight integral Sd (nobs, 3, J) with the exact Fresnel at each F0 node (f0_nodes), on the same
    rays and weights as integrals(); the profile over F0 interpolates between them (f0_weights). Node 0 is F0 = 0: no
    reflection."""
    pre = R.get('_pre')
    if pre is None:
        pre = R['_pre'] = _precompute(G, R, torch.full((len(G.t),), f0_prior()[0], device=DEV))
    nd = f0_nodes(); nn = nd['n']; J = len(nn)
    nobs = len(G.t); mo = G.cos_o; L = R['L']; ne = L.shape[1]
    out = torch.zeros((nobs, 3, J), device=DEV)
    for s in range(0, nobs, chunk):
        sl = slice(s, min(nobs, s + chunk))
        a2 = (alpha_o[sl] ** 2)[:, None]
        w = D_ggx(R['nh'][sl], a2) * G2(mo[sl, None], R['mi'][sl], a2) * pre['wbase'][sl]
        oh = R['oh'][sl]; Ls = L[sl]
        for j in range(1, J):
            out[sl, :, j] = torch.einsum('on,onc->oc', w * F_diel(oh, nn[j]), Ls) / ne
    lt = pre.get('lt')
    if lt is not None:
        nls = R['n_light']
        a2o = alpha_o ** 2
        acc = torch.zeros((nobs, 3, J), dtype=torch.float64, device=DEV)
        for sl, ob, x in _lt_pieces(lt):
            a2 = a2o[ob]
            f = (D_ggx(lt['nh'][sl], a2) * G2(mo[ob], lt['ci'][sl], a2) * lt['g'][sl]).double()
            for j in range(1, J):
                acc[:, :, j].index_add_(0, ob, (f * F_diel(lt['oh'][sl], nn[j]))[:, None] * x)
        out += (acc / nls).float()
    return out


# ------------------------------------------------------------------ the per-texel fit
def _design(Wd, Sd, S0, S1, sd_, sm_, m0, k0):
    """design (nobs, 3 channels, 8) for u = (a_rgb, m, b_rgb, k): photo = a W_d + (1 - m) k s_d Sd + s_m (b S0 + m S1),
    linearised in the product m k at (m0, k0) (per observation, from its texel)"""
    nobs = len(Wd)
    A = torch.zeros((nobs, 3, 8), device=DEV)
    for ch in range(3):
        A[:, ch, ch] = Wd
        A[:, ch, 3] = sm_[:, ch] * S1[:, ch] - k0 * sd_ * Sd[:, ch]
        A[:, ch, 4 + ch] = sm_[:, ch] * S0[:, ch]
        A[:, ch, 7] = (1 - m0) * sd_ * Sd[:, ch]
    # the linearisation's constant: (1 - m) k = (1 - m0) k + (-k0) m + m0 k0 + O(dm dk)
    c0 = (m0 * k0 * sd_)[:, None] * Sd
    return A, c0


def _normal(G, I, w, Wd, Sd, S0, S1, sd_, sm_, m0, k0):
    """per-texel normal equations (nt, 8, 8), (nt, 8), no priors"""
    nt = G.nt; t_ = G.t_t; nobs = len(t_)
    A, c0 = _design(Wd, Sd, S0, S1, sd_, sm_, m0, k0)
    y = I - c0
    Aw = A * w[..., None]
    NtN = torch.zeros((nt, 64), device=DEV).index_add_(0, t_, torch.einsum('ocj,ock->ojk', Aw, A).reshape(nobs, 64)).reshape(nt, 8, 8)
    rhs = torch.zeros((nt, 8), device=DEV).index_add_(0, t_, torch.einsum('ocj,oc->oj', Aw, y))
    return NtN, rhs


def _bounds(u, kmax):
    m = u[:, 3].clamp(0, 1)
    b = torch.minimum(u[:, 4:7].clamp(min=0), m[:, None])
    k = u[:, 7].clamp(0, kmax)
    return m, b, k


def _a_given(G, I, w, Wd, Sd, S0, S1, sd_, sm_, m, b, k):
    """the diffuse value per texel and channel with m, b, k held (closed form)"""
    t_ = G.t_t
    rest = I - ((1 - m) * k)[t_][:, None] * sd_[:, None] * Sd - sm_ * (b[t_] * S0 + m[t_][:, None] * S1)
    num = torch.zeros((G.nt, 3), device=DEV).index_add_(0, t_, w * Wd[:, None] * rest)
    den = torch.zeros((G.nt, 3), device=DEV).index_add_(0, t_, w * (Wd ** 2)[:, None]).clamp(min=1e-12)
    a = (num / den).clamp(min=0)
    pred = a[t_] * Wd[:, None] + (I - rest)
    return a, I - pred


def _solve(G, I, w, Wd, Sd, S0, S1, sd_, sm_, prior, kmax, m0=None, k0=None, sc2=None):
    """per-texel weighted least squares for u = (a_rgb, m, b_rgb, k) at fixed alpha, with Gaussian priors per texel
    (prior: 'm', 'b' (3), 'k' as (mean, var), parameter units); the photos' normal equations divided by the noise
    variance sc2 (None: priors 1e-6 as strong, for a first residual scale); bounds, then a again. Returns u,
    variances (diagonal of the inverse normal matrix, parameter units), residuals."""
    nt = G.nt; t_ = G.t_t
    m0 = torch.zeros(nt, device=DEV) if m0 is None else m0
    k0 = torch.ones(nt, device=DEV) if k0 is None else k0
    NtN, rhs = _normal(G, I, w, Wd, Sd, S0, S1, sd_, sm_, m0[t_], k0[t_])
    if sc2 is None:
        NtN = NtN * 1e6; rhs = rhs * 1e6
    else:
        NtN = NtN / sc2; rhs = rhs / sc2
    mu, v = prior['m']; NtN[:, 3, 3] += 1 / v; rhs[:, 3] += mu / v
    mu, v = prior['b']
    for ch in range(3):
        NtN[:, 4 + ch, 4 + ch] += 1 / v[:, ch]; rhs[:, 4 + ch] += mu[:, ch] / v[:, ch]
    mu, v = prior['k']; NtN[:, 7, 7] += 1 / v; rhs[:, 7] += mu / v
    dg = NtN.diagonal(dim1=1, dim2=2)
    NtN = NtN + torch.diag_embed(1e-9 * dg.mean(1, keepdim=True).expand(-1, 8) + 1e-20)
    u = torch.linalg.solve(NtN, rhs[..., None])[..., 0]
    m, b, k = _bounds(u, kmax)
    a, r = _a_given(G, I, w, Wd, Sd, S0, S1, sd_, sm_, m, b, k)
    u = torch.cat([a, m[:, None], b, k[:, None]], 1)
    var = torch.linalg.inv(NtN).diagonal(dim1=1, dim2=2)
    return u, var, r


def f0_prior():
    """the dielectric's F0 from its IOR, common dielectrics 1.4-1.7 (physical data): the reference F0c (the mean) at
    which the integrals are taken, the variance of k = F0 / F0c, and the largest k (F0 0.16, the tables' end)"""
    F0c = float(F0_of(torch.tensor(sum(IOR_PRIOR) / 2)))
    lo_, hi_ = float(F0_of(torch.tensor(IOR_PRIOR[0]))), float(F0_of(torch.tensor(IOR_PRIOR[1])))
    return F0c, ((hi_ - lo_) / math.sqrt(12)) ** 2 / F0c ** 2, 0.16 / F0c


def _huber(u):
    au = u.abs()
    return torch.where(au <= 1.345, 0.5 * u * u, 1.345 * au - 0.5 * 1.345 ** 2)


class TexelFit:
    """the fit of one set of texel rows (all of a scene, or the texels of a few views)"""

    def __init__(self, model, rows, E, emit_x=None, quiet=False, seed=31):
        self.model, self.S = model, model.S
        self.rows = np.asarray(rows)
        self.E = E                                   # (k,3) E / pi at rows (for the albedo only)
        self.emit_x, self.quiet, self.seed = emit_x, quiet, seed


def _obs(S, rows):
    """gloss4.GroupObs plus each observation's weight from its pixel footprint: the share of the pixel's area that
    belongs to the texel, (cell / footprint)^2 at most 1, as in the fused photo (core4._fused): an oblique view whose
    pixel covers several texels saw a blur of this texel and its neighbours"""
    import gloss4
    G = gloss4.GroupObs(S, rows)
    rows = G.rows
    a, b = S.row_ptr[rows], S.row_ptr[rows + 1]
    cnt = b - a
    idx = np.repeat(a, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    keep = (S.obs_n[idx] > 0) | S.obs_sat[idx]
    tt = np.repeat(np.arange(len(rows)), cnt)[keep]
    wf = np.minimum(1.0, S.cell_area[rows][tt] / np.maximum(S.obs_fp[idx][keep], 1e-9) ** 2)
    G.wf_t = torch.as_tensor(wf, dtype=torch.float32, device=DEV)
    return G


def fit_chunk(model, rows, stage, a_c=None, prior=None, n_env=32, n_light=32, emit_x=None, seed=31, weights=None):
    """one chunk of texels: rays, then per texel the alpha search (golden section on log alpha, each texel until its
    bracket is narrower than its own error) and the linear parameters. stage 1: log-uniform proposal over [a0, 1];
    stage 2: half of it centred on a_c. prior: per texel {'m', 'b', 'F0', 'la'} (mean, var) or None (stage 1: only
    the physical F0 prior, and m, b nearly free)."""
    S = model.S
    G = _obs(S, rows)
    nt = G.nt; t_ = G.t_t
    valid = ~G.sat_t
    I = G.I_t
    a_init = torch.ones(nt, device=DEV) if a_c is None else a_c
    # stage-1 lower end: the smallest lobe any photo could resolve, refined from the rays' own hit resolution
    a0 = torch.full((nt,), 1e-3, device=DEV)
    beta = 0.0 if stage == 1 else 0.5
    R = trace(model, G, a_init, beta, a0, n_env, n_light, seed + 7 * stage, emit_x=emit_x)
    # measured resolution (per texel): median over its observations of the hit texel size / distance
    res = torch.zeros(nt, device=DEV).index_reduce_(0, t_, R['res_hit'], 'amax', include_self=False)
    res = torch.maximum(res, torch.full_like(res, 1.0 / float(S.f)))     # and the camera pixel's own angle
    a_lo = (0.5 * res).clamp(1e-3, 0.5)
    mo = G.cos_o
    F0c, kvar, kmax = f0_prior()
    if prior is None:
        big = torch.full((nt,), 1e6, device=DEV)
        prior = {'m': (torch.full((nt,), 0.5, device=DEV), big), 'b': (torch.zeros((nt, 3), device=DEV), big[:, None].expand(nt, 3).contiguous()),
                 'k': (torch.ones(nt, device=DEV), torch.full((nt,), kvar, device=DEV)), 'la': None}
    F0 = torch.full((nt,), F0c, device=DEV)
    w = valid.float()[:, None].expand(-1, 3).clone()
    scale = None
    c_cur = torch.full((nt, 3), 0.9, device=DEV)

    def evaluate(la_t, F0_t, w, need=False):
        al = la_t.exp()
        alo = al[t_]
        Sd, S0, S1, dS = integrals(G, R, alo, F0_t[t_])
        E_, Ea = lobe_E(mo, alo)
        sd_ = ms_scale(E_, Ea, favg_diel(F0_t)[t_])
        sm_ = ms_scale(E_[:, None], Ea[:, None], (c_cur + (1 - c_cur) / 21)[t_])
        Wd = 1 - lobe_Fbar(mo, alo, F0_t[t_])
        u, var, r = _solve(G, I, w, Wd, Sd, S0, S1, sd_, sm_, prior, kmax, sc2=None if scale is None else scale ** 2)
        sc = scale if scale is not None else float(1.4826 * (r[valid] - r[valid].median()).abs().median()) + 1e-9
        loss = torch.zeros(nt, device=DEV).index_add_(0, t_, (_huber(r / sc) * (w > 0)).sum(1))
        if prior.get('la') is not None:
            mu, v = prior['la']
            loss = loss + 0.5 * (la_t - mu) ** 2 / v
        out = (loss, u, var, r, sc)
        if need:
            out = out + ((Sd, S0, S1, Wd, sd_, sm_, alo),)
        return out

    # robust weights and the residual scale at the starting roughness
    la0 = torch.log(a_init.clamp(min=1e-3))
    for _ in range(2):
        loss, u, var, r, sc = evaluate(la0, F0, w)
        scale = sc
        uu = (r / scale)
        w = torch.where(uu.abs() <= 1.345, torch.ones_like(uu), 1.345 / uu.abs().clamp(min=1e-12)) * valid.float()[:, None]
    # golden section per texel on log alpha
    if stage == 1:
        lo = torch.log(a_lo); hi = torch.zeros(nt, device=DEV)
    else:
        sdv = prior['la'][1].sqrt() if prior.get('la') is not None else torch.full((nt,), 1.0, device=DEV)
        lo = torch.maximum(la0 - 2 * sdv.clamp(min=0.2), torch.log(a_lo)); hi = torch.minimum(la0 + 2 * sdv.clamp(min=0.2), torch.zeros(nt, device=DEV))
        lo = torch.minimum(lo, hi - 1e-3)
    gr = (math.sqrt(5) - 1) / 2
    xa = hi - gr * (hi - lo); xb = lo + gr * (hi - lo)
    fa = evaluate(xa, F0, w)[0]; fb = evaluate(xb, F0, w)[0]
    active = torch.ones(nt, dtype=torch.bool, device=DEV)
    it = 0
    while active.any() and it < 40:
        it += 1
        left = fa < fb
        nhi = torch.where(left, xb, hi); nlo = torch.where(left, lo, xa)
        nxb = torch.where(left, xa, nlo + gr * (nhi - nlo)); nxa = torch.where(left, nhi - gr * (nhi - nlo), xb)
        fnew = evaluate(torch.where(left, nxa, nxb), F0, w)[0]
        nfa = torch.where(left, fnew, fb); nfb = torch.where(left, fa, fnew)
        upd = active
        lo = torch.where(upd, nlo, lo); hi = torch.where(upd, nhi, hi)
        xa = torch.where(upd, nxa, xa); xb = torch.where(upd, nxb, xb)
        fa = torch.where(upd, nfa, fa); fb = torch.where(upd, nfb, fb)
        # curvature from the bracket (parabola through lo, xa / xb, hi is not stored: use the two inner points and
        # their spacing): a texel stops when its bracket is narrower than its own standard error of log alpha
        h = (xb - xa).abs().clamp(min=1e-6)
        best = torch.minimum(fa, fb)
        kappa = ((fa + fb - 2 * best) / (0.25 * h * h)).clamp(min=0) + 1e-12
        se = 1 / kappa.sqrt()
        active = active & ((hi - lo) > se) & ((hi - lo) > 1e-3)
    la = torch.where(fa < fb, xa, xb)
    # its error: curvature of the profile at the minimum by central differences of width = the final bracket
    h = ((hi - lo) / 2).clamp(min=0.02)
    f0_, u, var, r, sc, parts = evaluate(la, F0, w, need=True)
    fp = evaluate((la + h).clamp(max=0), F0, w)[0]; fm = evaluate(la - h, F0, w)[0]
    kap = ((fp + fm - 2 * f0_) / (h * h))
    la_var = torch.where(kap > 0, 1 / kap.clamp(min=1e-12), torch.full_like(kap, float('inf')))
    below = la <= torch.log(a_lo) + 1e-3
    F0n = u[:, 7] * F0c
    return {'G': G, 'la': la, 'la_var': la_var, 'alpha_below_resolution': below, 'a_lo': a_lo, 'u': u, 'var': var, 'F0': F0n, 'F0c': F0,
            'scale': sc, 'parts': parts, 'w': w, 'iters': it}


# ------------------------------------------------------------------ borrowing (GMRF on the adjacent pairs)
def _dl(d2, vsum, iters=4):
    """between-pair variance tau^2 of true differences from observed squared differences d2 with known error
    variances vsum (DerSimonian-Laird, iterated): weights 1 / (tau^2 + vsum)^2, so pairs with large errors carry
    little. Returns (tau^2, its standard error sqrt(2 / sum w)). Float64, weights scaled by their largest (variances
    near 0 made float32 sums overflow)."""
    d2 = d2.double(); vsum = vsum.double().clamp(min=0)
    t2 = torch.clamp((d2 - vsum).mean(), min=0)
    for _ in range(iters):
        w = 1 / (t2 + vsum).clamp(min=1e-300) ** 2
        w = w / w.max()
        t2 = torch.clamp((w * (d2 - vsum)).sum() / w.sum(), min=0)
    w = 1 / (t2 + vsum).clamp(min=1e-300) ** 2
    return t2.float(), torch.sqrt(2 / w.sum()).float()


def edge_tau2(g, x, v, ok):
    """per edge: the variance of the true difference between the two texels, measured by classes of distance (8
    quantile bins) and normal difference (flat, 4 quantile bins); at least its own standard error"""
    a, b = g.a, g.b
    both = ok[a] & ok[b]
    if not both.any():
        return torch.full((len(a),), float('inf'), device=DEV)
    d2 = (x[a] - x[b]) ** 2; vs = v[a] + v[b]
    ld = torch.log(g.d.clamp(min=1e-12))
    sel = both.nonzero().squeeze(1)
    qs = torch.quantile(ld[sel][torch.randperm(len(sel), device=DEV)[:1_000_000]], torch.linspace(0, 1, 9, device=DEV))
    bd = torch.clamp(torch.searchsorted(qs.contiguous(), ld.contiguous()) - 1, 0, 7)
    flat = g.q <= 1e-6
    bq = torch.zeros_like(bd)
    if (~flat & both).any():
        qq = g.q[~flat & both]
        qe = torch.quantile(qq[torch.randperm(len(qq), device=DEV)[:1_000_000]], torch.linspace(0, 1, 5, device=DEV))
        bq = torch.where(flat, 0, 1 + torch.clamp(torch.searchsorted(qe.contiguous(), g.q.contiguous()) - 1, 0, 3))
    cls = bd * 5 + bq
    allt2, allse = _dl(d2[sel], vs[sel])
    out = torch.full((len(a),), float(torch.maximum(allt2, allse)), device=DEV)
    for c in range(40):
        m = both & (cls == c)
        if int(m.sum()) >= 2:
            t2, se = _dl(d2[m], vs[m])
            out[cls == c] = torch.maximum(t2, se)
    return out


def _part_size(S, rows):
    pr = torch.as_tensor(S.part_row[np.asarray(rows)], device=DEV)
    _, inv, cnt = torch.unique(pr, return_inverse=True, return_counts=True)
    return cnt[inv].float()


def _level(x, v, ok):
    """the scene's own level of a field: precision-weighted mean and DerSimonian-Laird spread across texels"""
    xm = (x[ok] / v[ok]).sum() / (1 / v[ok]).sum()
    sp, _ = _dl((x[ok] - xm) ** 2, v[ok])
    sp = float(sp) + 1e-6
    return float((x[ok] / (v[ok] + sp)).sum() / (1 / (v[ok] + sp)).sum()), sp


def gmrf(S, rows, x, v, K=16, seed=0, quiet=True, name='', level=None):
    """posterior mean and variance of a scalar field x (k,) with per-texel variances v (k,) (inf: no evidence) on the
    adjacent-pair graph of rows (edge variances measured: edge_tau2). level: (mean, variance) of the level of a part
    with no evidence (e.g. a physical prior); default the scene's own (_level). The level counts once per connected
    part (spread over its texels). Also returns the cavity (the prior from everything but the texel itself)."""
    import irr4
    g = irr4.Graph(S, rows)
    ok = torch.isfinite(v) & (v > 0) & torch.isfinite(x)
    W = torch.where(ok, 1 / v.clamp(min=1e-30), torch.zeros_like(v))
    xs = torch.where(ok, x, torch.zeros_like(x))
    if not ok.any():
        return x, v, x, v, {'note': 'no evidence'}
    xbar, sp = level if level is not None else _level(xs, v, ok)
    tau2 = edge_tau2(g, xs, torch.where(ok, v, torch.full_like(v, float('inf'))), ok).clamp(min=1e-12)
    w = g.rbar / tau2
    W0 = 1 / (sp * _part_size(S, rows))
    Wt = W + W0
    B = (W * xs + W0 * xbar)[:, None]
    mean_, it = irr4._cg(g, Wt, w, B, tol=1e-3 * math.sqrt(sp))
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    acc = torch.zeros(g.k, device=DEV); done = 0
    while done < K:
        c = min(8, K - done)
        e1 = torch.randn((g.k, c), generator=gen, device=DEV); e2 = torch.randn((len(g.a), c), generator=gen, device=DEV)
        bsm = Wt.sqrt()[:, None] * e1 + g.bt(w.sqrt()[:, None] * e2)
        xsmp, _ = irr4._cg(g, Wt, w, bsm, tol=1e-3 * (1 / Wt.sqrt())[:, None])
        acc += (xsmp ** 2).sum(1); done += c
    pv = (acc / K).clamp(min=1e-12)
    pm = mean_[:, 0]
    cp = (1 / pv - W).clamp(min=1e-30)
    cm = (pm / pv - W * xs) / cp
    info = {'cg_iterations': it, 'edges': int(len(g.a)), 'texels_with_evidence': float(ok.float().mean()),
            'edge_sd_median': float(tau2.sqrt().median()), 'level': xbar, 'level_sd': math.sqrt(sp)}
    if not quiet:
        print('   borrow %s: %.0f%% of texels with evidence, edge sd median %.3g, level %.3g +- %.3g, %d CG iterations'
              % (name, 100 * info['texels_with_evidence'], info['edge_sd_median'], xbar, math.sqrt(sp), it))
    return pm, pv, cm, 1 / cp, info


def _spd_inv(A):
    """inverse of a batch of symmetric positive (semi)definite matrices, robustly: symmetric diagonal scaling, float64,
    a relative ridge of 1e-10 (numerical). Batches up to 400k go through numpy on the CPU (a GPU batched float64
    inverse costs ~40 ms per call whatever the batch)."""
    A = A.double()
    d = A.diagonal(dim1=1, dim2=2).clamp(min=1e-300).sqrt()
    As = A / d[:, :, None] / d[:, None, :]
    As = 0.5 * (As + As.transpose(1, 2)) + 1e-10 * torch.eye(A.shape[1], device=A.device, dtype=torch.float64)
    if len(As) <= 400_000:
        Ai = torch.as_tensor(np.linalg.inv(As.cpu().numpy()), device=A.device)
    else:
        Ai = torch.linalg.inv(As)
    return Ai / d[:, :, None] / d[:, None, :]


def joint_linear(S, rows, NtN, rhs, coupled, tau2, level, quiet=True, iters=2000):
    """the linear parameters of all texels at once: per-texel normal equations (k, P, P), (k, P) from the photos, and
    for the coupled components j a GMRF between adjacent texels (edge variances tau2[j] (edges,)) plus a level
    (mean, variance) counted once per connected part. Conjugate gradients (float64) with a two-level preconditioner:
    block Jacobi per texel plus one value per connected part for the coupled components (the Laplacian is 0 on it,
    so a strongly coupled part is solved by the coarse level). Stops when every texel's remaining correction is below
    1e-3 of its value."""
    import irr4
    g = irr4.Graph(S, rows)
    k, P = rhs.shape
    npart = _part_size(S, rows).double()
    A0 = NtN.double().clone(); b0 = rhs.double().clone()
    ws = {}
    for j in coupled:
        ws[j] = (g.rbar / tau2[j].clamp(min=1e-12)).double()
        mu, var = level[j]
        W0 = 1 / (var * npart)
        A0[:, j, j] += W0; b0[:, j] += W0 * mu
    A0 = 0.5 * (A0 + A0.transpose(1, 2))
    deg = torch.zeros((k, P), device=DEV, dtype=torch.float64)
    for j in coupled:
        deg[:, j] = torch.zeros(k, device=DEV, dtype=torch.float64).index_add_(0, g.a, ws[j]).index_add_(0, g.b, ws[j])
    Pm = _spd_inv(A0 + torch.diag_embed(deg))
    cj = torch.as_tensor(list(coupled), device=DEV)
    pr = torch.as_tensor(S.part_row[np.asarray(rows)], device=DEV)
    _, pid = torch.unique(pr, return_inverse=True)
    npt = int(pid.max()) + 1
    nc = len(coupled)
    Ac = torch.zeros((npt, nc * nc), device=DEV, dtype=torch.float64).index_add_(0, pid, A0[:, cj][:, :, cj].reshape(k, nc * nc)).reshape(npt, nc, nc)
    Aci = _spd_inv(Ac)

    def lap(w, x):
        dx = (x[g.a] - x[g.b]) * w[:, None]
        return torch.zeros_like(x).index_add_(0, g.a, dx).index_add_(0, g.b, -dx)

    def prec(r):
        z = torch.bmm(Pm, r[..., None])[..., 0]
        rc = torch.zeros((npt, nc), device=DEV, dtype=torch.float64).index_add_(0, pid, r[:, cj])
        z[:, cj] += torch.bmm(Aci, rc[..., None])[..., 0][pid]
        return z

    def Aop(u):
        out = torch.bmm(A0, u[..., None])[..., 0]
        for j in coupled:
            out[:, j:j + 1] += lap(ws[j], u[:, j:j + 1])
        return out
    u = prec(b0)
    r = b0 - Aop(u); z = prec(r); p = z.clone(); rz = (r * z).sum()
    for it in range(iters):
        Ap = Aop(p)
        al = rz / (p * Ap).sum().clamp(min=1e-300)
        u = u + al * p; r = r - al * Ap
        z = prec(r)
        if os.environ.get('MAT4_DEBUG') and it % 100 == 0:
            zz = torch.bmm(Pm, r[..., None])[..., 0].abs() / (u.abs() + 1e-3)
            print('   [debug] it %d: rz %.3g, worst relative correction %.3g, share above 1e-3 %.4f' % (
                it, float(rz), float(zz.max()), float((zz > 1e-3).float().mean())))
        if bool((torch.bmm(Pm, r[..., None])[..., 0].abs() <= 1e-3 * (u.abs() + 1e-3)).all()):
            break
        rz2 = (r * z).sum()
        p = z + (rz2 / rz) * p; rz = rz2
    if not quiet:
        print('   joint solve: %d CG iterations' % (it + 1))
    return u.float(), it + 1


# ------------------------------------------------------------------ the whole fit
def fit_materials(model, rows, E, emit_x=None, quiet=False, chunk_texels=60_000, n1=32, n2=64, n_light=32, borrow=True,
                  seed=31):
    """every texel's material (module docstring). rows: sorted observed-texel rows, E: (k,3) E / pi at rows (numpy or
    tensor) for the albedo. Returns a dict of per-texel arrays (numpy) and a report.
    1. stage 1: rays from the log-uniform mixture; per texel alpha (golden section, each texel until its bracket is
       narrower than its own error) with its error;
    2. log alpha borrowed between neighbours (gmrf);
    3. stage 2: rays half centred on the borrowed alpha; alpha again near it with the cavity prior; the per-texel
       integrals kept;
    4. the linear parameters of all texels jointly (joint_linear): m, b (= metal colour x m) and k (the dielectric
       highlight as a multiple of its value at the physical reference F0) coupled between neighbours of one connected
       part, with the measured neighbour differences; their levels counted once per part: k's is the physical IOR
       prior (so a whole part's photos can take it to 0, a surface with no highlight layer), m's and b's the scene's
       own. Linearised in m k: solved twice;
    5. the diffuse value a per texel with the rest held, with W_d at the final F0. a is never coupled (texture)."""
    t0 = time.time()
    S = model.S
    rows = np.asarray(rows); k = len(rows)
    assert (np.diff(rows) > 0).all(), 'rows must be sorted'
    _tables()
    Et = torch.as_tensor(np.asarray(E), dtype=torch.float32, device=DEV)
    F0c, kvar, kmax = f0_prior()
    # 1. stage 1
    la1 = torch.zeros(k, device=DEV); lv1 = torch.full((k,), float('inf'), device=DEV)
    t1 = time.time()
    for s in range(0, k, chunk_texels):
        rr = rows[s:s + chunk_texels]
        out = fit_chunk(model, rr, 1, n_env=n1, n_light=n_light, emit_x=emit_x, seed=seed)
        la1[s:s + len(rr)] = out['la']; lv1[s:s + len(rr)] = out['la_var']
    if not quiet:
        print('  materials stage 1 (%d texels, %d rays per observation): %.0fs' % (k, n1, time.time() - t1))
    # 2. log alpha borrowed
    if borrow:
        la_p, la_pv, la_c, la_cv, info_a = gmrf(S, rows, la1, lv1, quiet=quiet, name='log alpha')
    else:
        la_p, la_pv, la_c, la_cv, info_a = la1, lv1, la1, torch.full_like(lv1, 1e6), None
    # 3. stage 2
    keys = ('a_r', 'a_g', 'a_b', 'm', 'b_r', 'b_g', 'b_b', 'k')
    U = torch.zeros((k, 8), device=DEV); V = torch.zeros((k, 8), device=DEV)
    la2 = torch.zeros(k, device=DEV); lv2 = torch.zeros(k, device=DEV)
    below = torch.zeros(k, dtype=torch.bool, device=DEV); alo = torch.zeros(k, device=DEV)
    store = []
    t2 = time.time()
    for s in range(0, k, chunk_texels):
        rr = rows[s:s + chunk_texels]; sl = slice(s, s + len(rr)); nt = len(rr)
        big = torch.full((nt,), 1e6, device=DEV)
        prior = {'m': (torch.full((nt,), 0.5, device=DEV), big), 'b': (torch.zeros((nt, 3), device=DEV), big[:, None].expand(nt, 3).contiguous()),
                 'k': (torch.ones(nt, device=DEV), torch.full((nt,), kvar, device=DEV)), 'la': (la_c[sl], la_cv[sl])}
        out = fit_chunk(model, rr, 2, a_c=la_p[sl].exp(), prior=prior, n_env=n2, n_light=n_light, emit_x=emit_x, seed=seed)
        U[sl] = out['u']; V[sl] = out['var']
        la2[sl] = out['la']; lv2[sl] = out['la_var']; below[sl] = out['alpha_below_resolution']; alo[sl] = out['a_lo']
        Sd, S0, S1, Wd, sd_, sm_, alo_o = out['parts']
        G = out['G']
        store.append({'t': G.t_t.to(torch.int32).cpu(), 'I': G.I_t.cpu(), 'w': out['w'].half().cpu(), 'mo': G.cos_o.cpu(),
                      'al': alo_o.cpu(), 'Sd': Sd.cpu(), 'S0': S0.cpu(), 'S1': S1.cpu(), 'Wd': Wd.cpu(), 'sd': sd_.cpu(),
                      'sm': sm_.cpu(), 'scale': out['scale']})
    if not quiet:
        print('  materials stage 2 (%d rays per observation): %.0fs' % (n2, time.time() - t2))
    infos = {'log_alpha': info_a}

    def chunk_obs(ci_, nt):
        st = store[ci_]
        Gq = type('G', (), {})(); Gq.nt = nt; Gq.t_t = st['t'].to(DEV).long()
        return Gq, {q: (st[q].to(DEV).float() if torch.is_tensor(st[q]) else st[q]) for q in st if q != 't'}

    m = U[:, 3].clone(); bq = U[:, 4:7].clone(); kk = U[:, 7].clone()
    if borrow:
        # 4. jointly, twice (the product m k linearised at the last solution)
        import irr4
        g = irr4.Graph(S, rows)
        # levels (once per part, for parts the photos do not decide): k the physical IOR prior; m and b their physical
        # domain [0, 1], uniform (mean 1/2, variance 1/12). The scene's own spread is no level: where single texels
        # cannot tell, it comes out ~0 (no evidence of variation is not evidence of none) and pins every part.
        tau2, level = {}, {7: (1.0, kvar), 3: (0.5, 1 / 12), 4: (0.5, 1 / 12), 5: (0.5, 1 / 12), 6: (0.5, 1 / 12)}
        for j in (3, 4, 5, 6, 7):
            xj, vj = U[:, j], V[:, j]
            okj = torch.isfinite(vj) & (vj > 0) & torch.isfinite(xj)
            vv = torch.where(okj, vj, torch.full_like(vj, float('inf')))
            tau2[j] = edge_tau2(g, xj, vv, okj)
            if j not in level:
                level[j] = _level(xj, vv, okj)
            infos[keys[j]] = {'edge_sd_median': float(tau2[j].sqrt().median()), 'level': level[j][0], 'level_sd': math.sqrt(level[j][1])}
            if not quiet:
                print('   borrow %s: edge sd median %.3g, level %.3g +- %.3g' % (keys[j], infos[keys[j]]['edge_sd_median'],
                                                                            level[j][0], math.sqrt(level[j][1])))
        t3 = time.time()
        m0 = torch.zeros(k, device=DEV); k0 = torch.ones(k, device=DEV)
        its = []
        for rep in range(2):
            NtN = torch.zeros((k, 8, 8), device=DEV); rhs = torch.zeros((k, 8), device=DEV)
            for ci_, s in enumerate(range(0, k, chunk_texels)):
                rr = rows[s:s + chunk_texels]; sl = slice(s, s + len(rr))
                Gq, q = chunk_obs(ci_, len(rr))
                Nq, rq = _normal(Gq, q['I'], q['w'], q['Wd'], q['Sd'], q['S0'], q['S1'], q['sd'], q['sm'], m0[sl][Gq.t_t], k0[sl][Gq.t_t])
                NtN[sl] = Nq / q['scale'] ** 2; rhs[sl] = rq / q['scale'] ** 2
            u, it = joint_linear(S, rows, NtN, rhs, (3, 4, 5, 6, 7), tau2, level, quiet=True)
            its.append(it)
            m, bq, kk = _bounds(u, kmax)
            m0, k0 = m, kk
        infos['joint'] = {'cg_iterations': its, 'seconds': time.time() - t3}
        if not quiet:
            print('  materials, joint solve with neighbours: %.0fs (%s CG iterations)' % (time.time() - t3, its))
    # 5. the diffuse value with W_d at the final F0
    F0 = (kk * F0c).clamp(0, 0.16)
    a = torch.zeros((k, 3), device=DEV)
    for ci_, s in enumerate(range(0, k, chunk_texels)):
        rr = rows[s:s + chunk_texels]; sl = slice(s, s + len(rr))
        Gq, q = chunk_obs(ci_, len(rr))
        Wd = 1 - lobe_Fbar(q['mo'], q['al'], F0[sl][Gq.t_t])
        a[sl], _ = _a_given(Gq, q['I'], q['w'], Wd, q['Sd'], q['S0'], q['S1'], q['sd'], q['sm'], m[sl], bq[sl], kk[sl])
    Eg = Et.clamp(min=1e-9)
    alb = (a / ((1 - m)[:, None].clamp(min=1e-3) * Eg)).cpu().numpy()
    c = (bq / m[:, None].clamp(min=1e-6)).clamp(0, 1).cpu().numpy()
    res = {'rows': rows, 'albedo': alb, 'diffuse': a.cpu().numpy(), 'metallic': m.cpu().numpy(), 'metal_colour': c,
           'roughness': la2.exp().sqrt().cpu().numpy(), 'log_alpha_var': lv2.cpu().numpy(), 'F0': F0.cpu().numpy(),
           'alpha_below_resolution': below.cpu().numpy(), 'alpha_resolution': alo.cpu().numpy(),
           'var': V.cpu().numpy(), 'seconds': time.time() - t0, 'borrow': infos}
    if not quiet:
        print('  materials: %d texels in %.0fs; metallic > 0.5: %.1f%%; roughness median %.2f; F0 median %.3f; below resolution %.1f%%'
              % (k, res['seconds'], 100 * float((m > 0.5).float().mean()), float(np.median(res['roughness'])), float(F0.median()),
                 100 * float(below.float().mean())))
    return res


# ------------------------------------------------------------------ highlights shared by a connected part (the data's unit)
def _seg_median(x, seg, nseg):
    """median of x within each segment (seg (n,) ids < nseg); nan where a segment is empty. Sort by value, then stably
    by segment."""
    if len(x) == 0:
        return torch.full((nseg,), float('nan'), device=DEV)
    o1 = torch.argsort(x)
    o2 = torch.argsort(seg[o1], stable=True)
    xs = x[o1][o2]
    cnt = torch.zeros(nseg, dtype=torch.int64, device=DEV).index_add_(0, seg, torch.ones_like(seg))
    st = torch.cumsum(cnt, 0) - cnt
    lo = (st + (cnt - 1).clamp(min=0) // 2).clamp(max=len(x) - 1)
    hi = (st + cnt // 2).clamp(max=len(x) - 1)
    return torch.where(cnt > 0, 0.5 * (xs[lo] + xs[hi]), torch.full_like(xs[lo], float('nan')))


def _trigamma_inv(y, iters=50):
    """x with trigamma(x) = y (Smyth 2004, Newton on 1 / x)"""
    x = 0.5 + 1 / y
    for _ in range(iters):
        tri = torch.polygamma(1, x)
        dif = tri * (1 - tri / y) / torch.polygamma(2, x)
        x = x + dif
        if bool((-dif / x < 1e-8).all()):
            break
    return x


def _unit_variance(r, lev, h, ok, unit_o, nu, p):
    """each unit's residual variance, moderated by empirical Bayes (Smyth 2004, limma): the unit's own mean square
    s^2 = sum h r^2 / d, d = sum h (1 - lev) - p (leverage on the per-texel diffuse values and p shared parameters
    taken out; h the robust weights), and a scaled inverse chi-square prior (d0, s0^2) fitted to all units' s^2 by
    moments of log s^2. Posterior (d s^2 + d0 s0^2) / (d + d0): a part with many observations keeps its own scale, one
    with a few residual degrees of freedom is drawn to the common one by as much as the measured spread of the units'
    scales allows. Returns the variances (nu,) and {'d0', 's0'}."""
    hm = (h * ok).float()
    ss = torch.zeros(nu, device=DEV, dtype=torch.float64).index_add_(0, unit_o, (hm * r * r).sum(1).double())
    dd = torch.zeros(nu, device=DEV, dtype=torch.float64).index_add_(0, unit_o, (hm * (1 - lev).clamp(min=0)).sum(1).double()) - p
    own = (dd > 0) & (ss > 0)
    s2 = torch.where(own, ss / dd.clamp(min=1e-9), torch.zeros_like(ss))
    fit = own & (dd >= 1)          # the prior from units with at least one residual degree of freedom (log chi^2 with
                                   # fewer is numerically unstable; they still get their posterior below)
    if int(fit.sum()) < 3:         # too few units to measure their spread: one pooled variance for all (a unit's own
                                   # from a few residuals came out ~0 and gave evidence of 3e11, STEP19)
        if own.any():
            s0 = float(ss[own].sum() / dd[own].sum())
        else:                      # no unit has residuals beyond its parameters: no scale, so no evidence (the
            s0 = float('inf')      # shrinkage decides, as for a singular unit)
        return torch.full_like(s2, s0).float().clamp(min=1e-12), {'d0': float('inf'), 's0': math.sqrt(s0)}
    d_ = dd[fit]; z = torch.log(s2[fit])
    e = z - torch.digamma(d_ / 2) + torch.log(d_ / 2)
    n = len(e); em = e.mean()
    v = ((e - em) ** 2).sum() / (n - 1) - torch.polygamma(1, d_ / 2).mean()
    if float(v) > 0:
        d0 = 2 * _trigamma_inv(v)
        s0 = torch.exp(em + torch.digamma(d0 / 2) - torch.log(d0 / 2))
        post = torch.where(own, (dd.clamp(min=0) * s2 + d0 * s0) / (dd.clamp(min=0) + d0), s0.expand_as(s2))
        d0f = float(d0)
    else:                          # no spread beyond sampling: one common variance
        s0 = torch.exp(em); post = s0.expand_as(s2).clone(); d0f = float('inf')
    return post.float().clamp(min=1e-12), {'d0': d0f, 's0': float(s0.sqrt())}


def _reduce_f0(G, unit_t, nu, I, w, Wd, Hd, S0, S1, sm_, only_yy=False):
    """the per-texel diffuse values eliminated (per texel and channel) at a fixed F0 per unit. photo = a W_d + (1 - m) Hd
    + s_m (b S0 + m S1), Hd the dielectric highlight (exact Fresnel at the unit's F0, multiple scattering included), so
    photo - Hd = a W_d + m (s_m S1 - Hd) + s_m b S0 is linear in theta = (m, b_rgb), with no linearisation. Each
    channel's row has two entries (m and its own b), so the sums are taken per channel and the 4 x 4 system assembled.
    Returns the reduced normal equations N (nu, 4, 4), r (nu, 4), yy (nu,) and (Xb, yb, Xr, yr, lev): per texel and
    channel a = yb - Xb[..., 0] m - Xb[..., 1] b_c, per observation the residual yr - Xr[..., 0] m - Xr[..., 1] b_c, and
    each observation's leverage on its texel's diffuse value. only_yy: the dielectric alone (theta = 0) needs only yy."""
    t_ = G.t_t; nt = G.nt
    uo = unit_t[t_]
    y = I - Hd
    Wd3 = Wd[:, None].expand(-1, 3)
    den = torch.zeros((nt, 3), device=DEV).index_add_(0, t_, w * Wd3 ** 2).clamp(min=1e-20)
    yb = torch.zeros((nt, 3), device=DEV).index_add_(0, t_, w * Wd3 * y) / den
    yr = y - Wd3 * yb[t_]
    if only_yy:
        return None, None, torch.zeros(nu, device=DEV).index_add_(0, uo, (w * yr * yr).sum(1)), None
    X = torch.stack([sm_ * S1 - Hd, sm_ * S0], -1)                         # (nobs, 3, 2): m, own b
    Xb = torch.zeros((nt, 6), device=DEV).index_add_(0, t_, ((w * Wd3)[..., None] * X).reshape(-1, 6)).reshape(nt, 3, 2) / den[..., None]
    Xr = X - Wd3[..., None] * Xb[t_]
    x0, x1 = Xr[..., 0], Xr[..., 1]
    q = torch.cat([w * x0 * x0, w * x0 * x1, w * x1 * x1, w * x0 * yr, w * x1 * yr, w * yr * yr], 1)     # (nobs, 18)
    Q = torch.zeros((nu, 18), device=DEV).index_add_(0, uo, q)
    N = torch.zeros((nu, 4, 4), device=DEV)
    N[:, 0, 0] = Q[:, 0:3].sum(1)
    ar = torch.arange(3, device=DEV)
    N[:, 0, 1 + ar] = Q[:, 3:6]; N[:, 1 + ar, 0] = Q[:, 3:6]
    N[:, 1 + ar, 1 + ar] = Q[:, 6:9]
    r = torch.cat([Q[:, 9:12].sum(1, keepdim=True), Q[:, 12:15]], 1)
    yy = Q[:, 15:18].sum(1)
    lev = w * Wd3 ** 2 / den[t_]
    return N, r, yy, (Xb, yb, Xr, yr, lev)


_MB_PRIOR = (torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float64), 1e6)    # m, b nearly free (as before)
_PAT = None


def _mb_exact(N, r, yy, sc2, mmax, need_var=False):
    """theta = (m, b_rgb) at a fixed F0 by the exact bounded least squares: minimise theta' A theta - 2 c' theta
    (A = N / sc2 + the weak priors of m and b; sc2 each unit's residual variance) subject to 0 <= m <= mmax,
    0 <= b <= m. The b block of A is diagonal (a channel's photos carry only their own b), so for a given m each b is
    its unconstrained value clipped to [0, m], and the profile over m is a convex piecewise quadratic: its minimum is
    at an end, a breakpoint of a clip, or the stationary point of one piece (27 clip patterns). All are evaluated and
    the lowest kept, so the solution is exact. Returns theta (nu, 4), the loss (weighted squares / sc2 / 2 + priors)
    and, if need_var, the variances (diagonal of A^-1)."""
    global _PAT
    nu = len(r)
    pm = _MB_PRIOR[0].to(DEV); pv = _MB_PRIOR[1]
    s2 = sc2.double()
    A = N.double() / s2[:, None, None] + torch.eye(4, dtype=torch.float64, device=DEV) / pv
    c = r.double() / s2[:, None] + pm / pv
    Amm, bm = A[:, 0, 0], c[:, 0]
    Acc = torch.stack([A[:, 1, 1], A[:, 2, 2], A[:, 3, 3]], 1); Acm = A[:, 1:, 0]; bc = c[:, 1:]
    hi = mmax.double().clamp(0, 1)
    tiny = torch.full_like(Acm, 1e-300)
    if _PAT is None:                                          # per channel: b free (0), at 0 (1), at m (2)
        import itertools
        p_ = torch.tensor(list(itertools.product((0, 1, 2), repeat=3)), device=DEV)
        _PAT = ((p_ == 0).double(), (p_ == 2).double())
    Pf, Pu = _PAT
    q2 = Amm[:, None] + (-Acm ** 2 / Acc) @ Pf.T + (Acc + 2 * Acm) @ Pu.T          # (nu, 27)
    q1 = -2 * bm[:, None] + (2 * bc * Acm / Acc) @ Pf.T + (-2 * bc) @ Pu.T
    cand = torch.cat([torch.zeros_like(hi)[:, None], hi[:, None],
                      bc / torch.where(Acm.abs() > 1e-300, Acm, tiny),                 # b = 0 starts / stops binding
                      bc / torch.where((Acc + Acm).abs() > 1e-300, Acc + Acm, tiny),   # b = m
                      torch.where(q2 > 0, -q1 / (2 * q2.clamp(min=1e-300)), torch.zeros_like(q2))], 1)
    M = torch.minimum(cand.nan_to_num(0.0, 0.0, 0.0).clamp(min=0), hi[:, None])
    free = (bc[:, None] - Acm[:, None] * M[..., None]) / Acc[:, None]
    x = torch.minimum(free.clamp(min=0), M[..., None])
    val = Amm[:, None] * M * M - 2 * bm[:, None] * M + (Acc[:, None] * x * x - 2 * (bc[:, None] - Acm[:, None] * M[..., None]) * x).sum(-1)
    j = val.argmin(1)
    ar = torch.arange(nu, device=DEV)
    th = torch.cat([M[ar, j][:, None], x[ar, j]], 1)
    q = (yy.double() - 2 * (th * r.double()).sum(1) + torch.einsum('uj,ujk,uk->u', th, N.double(), th)) / s2
    loss = 0.5 * q + 0.5 * (((th - pm) ** 2) / pv).sum(1)
    var = _spd_inv(A).diagonal(dim1=1, dim2=2).float() if need_var else None
    return th.float(), loss.float(), var


def _unit_chunks(units, cap):
    """consecutive units (rows sorted by unit) in chunks of about cap texels; a larger unit is a chunk of its own"""
    _, start, cnt = np.unique(units, return_index=True, return_counts=True)
    chunks, cur, n = [], [], 0
    for s_, c_ in zip(start, cnt):
        if n and n + c_ > cap:
            chunks.append((cur[0], cur[-1])); cur, n = [], 0
        cur.append((s_, s_ + c_)); n += c_
        if n >= cap:
            chunks.append((cur[0], cur[-1])); cur, n = [], 0
    if cur:
        chunks.append((cur[0], cur[-1]))
    return [(a[0], b[1]) for a, b in chunks]


GOLDEN_F0_STEPS = 10      # golden steps between the best node's neighbours: bracket 0.618^10 ~ 1% of a node spacing
ALPHA_SCAN = 9            # points of the roughness scan before its golden section (amount of computation)


def fit_unit_chunk(model, rows, units, stage, la_c=None, la_prior=None, F0_start=None, n_env=32, n_light=32, emit_x=None,
                   seed=31, E=None):
    """the texels of whole units (rows sorted by unit): rays once; per unit the roughness (golden section on log alpha,
    stage 1, each unit until its bracket is narrower than its own error), the dielectric's F0 and theta = (m, b) with
    their errors; per texel the diffuse value (eliminated).
    - F0 by its profile: the highlight integrals with the exact Fresnel at the F0 nodes (node_integrals), the node values
      scanned, then a golden section in sqrt(F0) between the best node's neighbours; at each F0 theta is solved exactly
      (_mb_exact). Both models get their own F0: the metal model (m, b free) and the dielectric alone (m = b = 0).
      The two are then fitted with the exact Fresnel at their F0 and compared (BIC, with the unit's own residual scale).
    - alternating: F0 at the starting roughness, the roughness at that F0 (and model), F0 again at the final roughness.
    - each unit's own residual variance (_unit_variance: its mean square over its residual degrees of freedom,
      moderated by empirical Bayes toward the common one as far as the measured spread between units allows; a
      plain per-unit scale from a handful of residuals came out ~0 and gave evidence of 3e11); the robust weights
      from it. The residuals are those of the model with the most parameters that is physical (the metal model unless
      its colour is below METAL_F0_MIN), so a true metal's scale is not inflated by the dielectric's misfit."""
    S = model.S
    G = _obs(S, rows)
    nt = G.nt; t_ = G.t_t
    uu, uinv = np.unique(units, return_inverse=True)
    nu = len(uu)
    unit_t = torch.as_tensor(uinv, device=DEV)
    uo = unit_t[t_]
    valid = ~G.sat_t
    vw = valid.float() * G.wf_t                    # usable observations, weighted by their footprint
    I = G.I_t
    mo = G.cos_o
    F0c, kvar, kmax = f0_prior()
    nd = f0_nodes(); J = len(nd['F0'])
    la_unit0 = torch.zeros(nu, device=DEV) if la_c is None else la_c
    a_c = la_unit0.exp()[unit_t]
    a0 = torch.full((nt,), 1e-3, device=DEV)
    beta = 0.0 if stage == 1 else 0.5
    R = trace(model, G, a_c, beta, a0, n_env, n_light, seed + 7 * stage, emit_x=emit_x)
    # angular resolution per unit: the median of its observations' (hit texel size / distance), at least the camera pixel
    res_u = _seg_median(R['res_hit'], uo, nu).nan_to_num(0.0)
    res_u = torch.maximum(res_u, torch.full_like(res_u, 1.0 / float(S.f)))
    lo_u = torch.log((0.5 * res_u).clamp(1e-3, 0.5))
    c_cur = torch.full((nu, 3), 0.9, device=DEV)
    w = vw[:, None].expand(-1, 3).clone()
    Eg = None if E is None else torch.as_tensor(E, dtype=torch.float32, device=DEV).mean(1).clamp(min=1e-9)
    nobs_u = torch.zeros(nu, device=DEV).index_add_(0, uo, 3 * (vw > 0).float())
    st = {'sc2': None}
    prior0 = 0.5 * float(((_MB_PRIOR[0]) ** 2).sum()) / _MB_PRIOR[1]          # the weak priors of m, b at m = b = 0
    one = torch.ones(nu, device=DEV)

    def highlight(F0u, la_u, Sdn=None, S01=None, ex=None):
        """per observation at the units' F0 and roughness: Sd (exact Fresnel, or interpolated between the node
        integrals Sdn, or given: ex = (Sd, S0, S1) exact), S0, S1, W_d, s_d, s_m"""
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
        sm_ = ms_scale(E_[:, None], Ea[:, None], (c_cur + (1 - c_cur) / 21)[uo])
        Wd = 1 - lobe_Fbar(mo, alo, F0o)
        return Sd, S0, S1, Wd, sd_, sm_, alo

    def kprior(F0u):
        return 0.5 * (F0u / F0c - 1) ** 2 / kvar

    def solve_at(F0u, la_u, Sdn=None, S01=None, full=False, which=(0, 1), ex=None):
        """both models at the units' F0 (losses include the F0 prior): 1 the metal model (m, b free; m capped by the
        diffuse it implies: a metal has no diffuse part, the base colour (1 - m) leaves carries the diffuse value and is
        at most 1 for the bulk (median) of the unit's texels), 0 the dielectric alone"""
        Sd, S0, S1, Wd, sd_, sm_, alo = highlight(F0u, la_u, Sdn, S01, ex)
        Hd = sd_[:, None] * Sd
        sc2 = st['sc2']
        kp = kprior(F0u)
        out = {}
        if 1 not in which:
            _, _, yy, _ = _reduce_f0(G, unit_t, nu, I, w, Wd, Hd, S0, S1, sm_, only_yy=True)
            out['loss0'] = 0.5 * yy / sc2 + prior0 + kp
            return out
        N, r, yy, proj = _reduce_f0(G, unit_t, nu, I, w, Wd, Hd, S0, S1, sm_)
        th1, loss1, var1 = _mb_exact(N, r, yy, sc2, one, need_var=full)
        mmax = one
        if Eg is not None:
            Xb, yb = proj[0], proj[1]
            tht = th1[unit_t]
            a_m = (yb - Xb[..., 0] * tht[:, :1] - Xb[..., 1] * tht[:, 1:]).clamp(min=0)
            mmax = (1 - _seg_median(a_m.mean(1) / Eg, unit_t, nu)).clamp(0, 1).nan_to_num(1.0)
            over = th1[:, 0] > mmax + 1e-6
            if over.any():
                thc, lossc, varc = _mb_exact(N, r, yy, sc2, mmax, need_var=full)
                th1 = torch.where(over[:, None], thc, th1); loss1 = torch.where(over, lossc, loss1)
                if full:
                    var1 = torch.where(over[:, None], varc, var1)
        out.update({'loss1': loss1 + kp, 'th1': th1, 'loss0': 0.5 * yy / sc2 + prior0 + kp, 'mmax': mmax})
        if full:
            out.update({'var1': var1, 'proj': proj, 'parts': (Sd, S0, S1, Wd, sd_, sm_, alo)})
        return out

    def profile(la_u, Sdn, S01):
        """per unit and model the F0 of the lowest loss: the nodes scanned (the interpolation is exact there), then a
        golden section in sqrt(F0) between the best node's neighbours"""
        sn = nd['s']
        L = {0: torch.zeros((nu, J), device=DEV), 1: torch.zeros((nu, J), device=DEV)}
        for j in range(J):
            o = solve_at(torch.full((nu,), float(nd['F0'][j]), device=DEV), la_u, Sdn, S01)
            L[0][:, j] = o['loss0']; L[1][:, j] = o['loss1']
        best = {}
        gr = (math.sqrt(5) - 1) / 2
        for mdl in (0, 1):
            key = 'loss%d' % mdl
            jb = L[mdl].argmin(1)
            fbest = L[mdl].min(1).values; sbest = sn[jb]
            lo = sn[(jb - 1).clamp(min=0)]; hi = sn[(jb + 1).clamp(max=J - 1)]
            f = lambda s_: solve_at(s_ * s_, la_u, Sdn, S01, which=(mdl,))[key]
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
            best[mdl] = (torch.where(u, sg, sbest) ** 2, torch.where(u, fg, fbest))
        if os.environ.get('MAT4_DEBUG'):
            st['profile_nodes'] = (L[0].cpu(), L[1].cpu())
        return best

    def k_var(la_u, Sdn, S01, F0s, use0):
        """variance of k = F0 / F0c from the curvature of the chosen model's profile, three points h apart (h half the
        physical prior's sd; one-sided at the bounds)"""
        h = 0.5 * math.sqrt(kvar)
        k0 = F0s / F0c
        kc = k0.clamp(h, kmax - h)
        pts = [kc - h, kc, kc + h]
        fs = []
        for kq in pts:
            o = solve_at(kq * F0c, la_u, Sdn, S01)
            fs.append(torch.where(use0, o['loss0'], o['loss1']))
        kap = (fs[0] + fs[2] - 2 * fs[1]) / (h * h)
        return torch.where(kap > 0, 1 / kap.clamp(min=1e-12), torch.full_like(kap, float('inf')))

    def decide(la_u, best):
        """the two models with the exact Fresnel at their own F0; metal or not by the evidence (BIC: four more
        parameters, m and the metal colour, cost 2 ln n each), and only a physical metal: conductors reflect at least
        about half the light at normal incidence (METAL_F0_MIN, physical data like the dielectric IOR range); a "black
        metal" is a misfit the extra parameters absorb, not a metal"""
        F0_0, F0_1 = best[0][0], best[1][0]
        e1 = solve_at(F0_1, la_u, full=True)
        e0 = solve_at(F0_0, la_u, full=True)
        th1, loss1, loss0 = e1['th1'], e1['loss1'], e0['loss0']
        phys = th1[:, 1:4].mean(1) >= METAL_F0_MIN * th1[:, 0]
        evid = 2 * (loss0 - loss1); pen = 4 * torch.log(nobs_u.clamp(min=2))
        use0 = (evid < pen) | ~phys
        F0s = torch.where(use0, F0_0, F0_1)
        th = torch.where(use0[:, None], torch.zeros_like(th1), th1)
        var = torch.where(use0[:, None], torch.full_like(e1['var1'], 1e-12), e1['var1'])
        loss = torch.where(use0, loss0, loss1)
        sel = use0[uo]
        parts = tuple(torch.where(sel.view(-1, *([1] * (p1.dim() - 1))), p0, p1) for p0, p1 in zip(e0['parts'], e1['parts']))
        diag = {'evidence': evid, 'penalty': pen, 'physical': phys, 'mmax': e1['mmax'], 'm_free': th1[:, 0],
                'colour_free': (th1[:, 1:4] / th1[:, :1].clamp(min=1e-6)).clamp(0, 1), 'F0_metal_model': F0_1,
                'F0_dielectric_model': F0_0}
        return {'use0': use0, 'F0': F0s, 'th': th, 'var': var, 'loss': loss, 'parts': parts, 'e0': e0, 'e1': e1,
                'phys': phys, 'diag': diag}

    def rescale(d):
        """each unit's own residual variance (moderated, _unit_variance) and the robust weights from it, from the
        residuals of the physical model with the most parameters; the metal colour of the metal model for its
        multiple scattering"""
        nonlocal w, c_cur
        e0, e1 = d['e0'], d['e1']
        Xr1, yr1, lev1 = e1['proj'][2], e1['proj'][3], e1['proj'][4]
        tho = e1['th1'][uo]
        r1 = yr1 - Xr1[..., 0] * tho[:, :1] - Xr1[..., 1] * tho[:, 1:]
        m1 = d['phys'][uo][:, None]
        rr = torch.where(m1, r1, e0['proj'][3])
        lev = torch.where(m1, lev1, e0['proj'][4])
        h = torch.where(vw[:, None] > 0, w / vw.clamp(min=1e-12)[:, None], torch.zeros_like(w))     # the Huber part of the weights
        ok = valid[:, None] & (vw[:, None] > 0)
        st['sc2'], st['scale_prior'] = _unit_variance(rr, lev, h, ok, uo, nu, p=6)
        u_ = rr / st['sc2'].sqrt()[uo][:, None]
        w = torch.where(u_.abs() <= 1.345, torch.ones_like(u_), 1.345 / u_.abs().clamp(min=1e-12)) * vw[:, None]
        mm = e1['th1'][:, :1]
        c_cur = torch.where(mm > 1e-6, (e1['th1'][:, 1:4] / mm.clamp(min=1e-6)).clamp(0, 1), c_cur)

    # starting point: roughness, F0; a first scale from the residuals with no highlight
    la_start = torch.maximum(la_unit0, lo_u) if la_c is not None else torch.full((nu,), math.log(0.25), device=DEV)
    F0_init = torch.full((nu,), F0c, device=DEV) if F0_start is None else F0_start.clamp(0, F0_MAX)
    st['sc2'] = one.clone()
    o = solve_at(F0_init, la_start, which=(0,))
    st['sc2'] = (2 * (o['loss0'] - prior0 - kprior(F0_init)) / nobs_u.clamp(min=1)).clamp(min=1e-12)
    Sd0, S00, S10, _ = integrals(G, R, la_start.exp()[uo], F0_init[uo])
    Sdn = node_integrals(G, R, la_start.exp()[uo])
    S01 = (S00, S10)
    # robust weights, residual scales, F0 and the model at the starting roughness
    for _ in range(3):
        best = profile(la_start, Sdn, S01)
        d = decide(la_start, best)
        rescale(d)
    la = la_start
    it = 0
    if stage == 1:
        # golden section per unit on log alpha; both models at their own F0, metal or not decided at each alpha (a
        # model fixed from the starting roughness made a mirror's search depend on a borderline first choice)
        F0_0, F0_1 = d['diag']['F0_dielectric_model'], d['diag']['F0_metal_model']

        def ev(la_u):
            alo_ = la_u.exp()[uo]
            Sd1, S0_, S1_, Sd0 = integrals(G, R, alo_, F0_1[uo], F0_0[uo])
            o = solve_at(F0_1, la_u, ex=(Sd1, S0_, S1_))
            o0 = solve_at(F0_0, la_u, ex=(Sd0, S0_, S1_), which=(0,))
            phys = o['th1'][:, 1:4].mean(1) >= METAL_F0_MIN * o['th1'][:, 0]
            pen_ = 4 * torch.log(nobs_u.clamp(min=2))
            u0 = (2 * (o0['loss0'] - o['loss1']) < pen_) | ~phys
            # compared across roughness with its BIC penalty (half of it in loss units): without it an alpha where the
            # metal model wins got its four extra parameters for free against one where the dielectric wins
            loss = torch.where(u0, o0['loss0'], o['loss1'] + 0.5 * pen_)
            if la_prior is not None:
                mu, v = la_prior
                loss = loss + 0.5 * (la_u - mu) ** 2 / v
            return loss
        # a scan first (the profile can have two basins, e.g. a mirror's sharp one at the resolution bound and a broad
        # one; a golden section alone took either, by rounding), then a golden section between the best point's
        # neighbours
        tq = torch.linspace(0, 1, ALPHA_SCAN, device=DEV)
        grid = lo_u[:, None] * (1 - tq[None])                            # lo_u .. 0 in log alpha
        fg = torch.stack([ev(grid[:, j]) for j in range(ALPHA_SCAN)], 1)
        jb = fg.argmin(1); ar = torch.arange(nu, device=DEV)
        lo = grid[ar, (jb - 1).clamp(min=0)]; hi = grid[ar, (jb + 1).clamp(max=ALPHA_SCAN - 1)]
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
            h = (xb - xa).abs().clamp(min=1e-6)
            bst = torch.minimum(fa, fb)
            kappa = ((fa + fb - 2 * bst) / (0.25 * h * h)).clamp(min=0) + 1e-12
            active = active & ((hi - lo) > 1 / kappa.sqrt()) & ((hi - lo) > 1e-3)
        la = torch.where(fa < fb, xa, xb)
        la = torch.where(f_scan < torch.minimum(fa, fb), x_scan, la)     # a scan point (e.g. the bound itself) may be best
        h = ((hi - lo) / 2).clamp(min=0.02)
        # one-sided error for a minimum at the bound or a flat bottom (a mirror below the resolution: every smaller
        # roughness fits alike, larger ones do not): the distance above la at which the scanned loss has risen by 1/2
        fbest = torch.minimum(torch.minimum(fa, fb), f_scan)
        rise = fg - fbest[:, None]
        above = grid > la[:, None] + 1e-6
        xp = la.clone(); rp = torch.zeros_like(la); d_up = torch.full_like(la, float('inf'))
        for j in range(ALPHA_SCAN):
            hit = above[:, j] & (rise[:, j] >= 0.5) & ~torch.isfinite(d_up)
            dj = (xp - la) + (0.5 - rp) / (rise[:, j] - rp).clamp(min=1e-12) * (grid[:, j] - xp)
            d_up = torch.where(hit, dj, d_up)
            mv = above[:, j] & ~torch.isfinite(d_up)
            xp = torch.where(mv, grid[:, j], xp); rp = torch.where(mv, rise[:, j].clamp(min=0), rp)
        # F0 and the model again at the final roughness
        Sd0, S00, S10, _ = integrals(G, R, la.exp()[uo], d['F0'][uo])
        Sdn = node_integrals(G, R, la.exp()[uo])
        S01 = (S00, S10)
    else:
        h = torch.full((nu,), 0.05, device=DEV)
        d_up = torch.full((nu,), float('inf'), device=DEV)
    best = profile(la, Sdn, S01)
    d = decide(la, best)
    th4, var4, parts = d['th'], d['var'], d['parts']
    F0s, use0 = d['F0'], d['use0']
    kv = k_var(la, Sdn, S01, F0s, use0)
    # the roughness's error: curvature of its profile at the units' F0 and model, central differences of width h

    def ev2(la_u):
        o = solve_at(F0s, la_u)
        loss = torch.where(use0, o['loss0'], o['loss1'])
        if la_prior is not None:
            mu, v = la_prior
            loss = loss + 0.5 * (la_u - mu) ** 2 / v
        return loss
    f0_ = ev2(la); fp = ev2((la + h).clamp(max=0)); fm = ev2(la - h)
    kap = (fp + fm - 2 * f0_) / (h * h)
    below = la <= lo_u + 1e-3
    # at the resolution bound (a mirror) or with no positive curvature: the one-sided 1/2-rise distance as the
    # standard error (the curvature's equivalent); from the scan, else from the local rise over h
    slope = (fp - f0_) / h
    one = below | ~(kap > 0)
    la_var = torch.where(kap > 0, 1 / kap.clamp(min=1e-12), torch.full_like(kap, float('inf')))
    la_var = torch.where(one & (slope > 0), (0.5 / slope.clamp(min=1e-12)) ** 2, la_var)
    la_var = torch.where(one & torch.isfinite(d_up), torch.minimum(la_var, d_up ** 2), la_var)
    th = torch.cat([th4, (F0s / F0c)[:, None]], 1)                       # (m, b_rgb, k = F0 / F0c)
    var = torch.cat([var4, kv[:, None]], 1)
    if os.environ.get('MAT4_DEBUG'):
        bad = [nm for nm, x in zip(('Sd', 'S0', 'S1', 'Wd', 'sd', 'sm', 'al'), parts) if not bool(torch.isfinite(x).all())]
        if bad:
            print('   [debug] stage %d chunk of %d texels / %d units: non-finite %s' % (stage, nt, nu, bad))
    bad = ~(torch.isfinite(th).all(1) & torch.isfinite(th4).all(1))
    if bad.any():           # a singular unit: no evidence here, the shrinkage toward its object decides
        th = torch.where(bad[:, None], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], device=DEV), th)
        var = torch.where(bad[:, None], torch.full_like(var, 1e12), var)
    var = torch.where(torch.isfinite(var), var, torch.full_like(var, 1e12))
    badl = ~torch.isfinite(la)          # a found roughness is kept even when its error is not finite (STEP19: such
    la = torch.where(badl, la_unit0 if la_c is not None else torch.full_like(la, math.log(0.25)), la)   # mirrors went back to 0.25)
    la_var = torch.where(badl | ~torch.isfinite(la_var), torch.full_like(la_var, float('inf')), la_var)
    diag = dict(d['diag'], scale=st['sc2'].sqrt(), nobs=nobs_u, metal=~use0)
    return {'G': G, 'units': uu, 'unit_t': unit_t, 'la': la, 'la_var': la_var, 'theta': th, 'theta_var': var,
            'below': below, 'lo': lo_u, 'parts': parts, 'Sdn': Sdn, 'F0': F0s, 'w': w, 'sc2': st['sc2'], 'iters': it,
            'diag': diag, 'scale_prior': st['scale_prior'], 'debug': {'profile_nodes': st.get('profile_nodes'), 'k_var': kv}}


def _shrink(x, v, grp, ngrp, level=None):
    """empirical Bayes: units' estimates x (n,) with variances v toward their group's mean (precision weights
    1 / (v + tau^2), tau^2 between units of a group by DerSimonian-Laird over all groups with two or more units);
    groups toward the level (mean, var) or the scene's own. Returns the posterior means and variances."""
    ok = torch.isfinite(x) & torch.isfinite(v) & (v > 0)
    vv = torch.where(ok, v, torch.full_like(v, 1e12))
    xx = torch.where(ok, x, torch.zeros_like(x))
    cnt = torch.zeros(ngrp, device=DEV).index_add_(0, grp, ok.float())

    def gmean(t2):
        wt = 1 / (vv + t2)
        sw = torch.zeros(ngrp, device=DEV).index_add_(0, grp, wt)
        return torch.zeros(ngrp, device=DEV).index_add_(0, grp, wt * xx) / sw.clamp(min=1e-30), 1 / sw.clamp(min=1e-30)
    t2 = torch.tensor(0.0, device=DEV)
    multi = (cnt[grp] >= 2) & ok
    for _ in range(4):
        gm, gv = gmean(t2)
        if multi.any():
            d2 = (xx[multi] - gm[grp[multi]]) ** 2
            t2n, se = _dl(d2, vv[multi])
            t2 = torch.maximum(t2n, se)
    gm, gv = gmean(t2)
    # groups toward the level
    gok = torch.isfinite(gv) & (gv < 1e11)
    if level is None:
        lm, lv = _level(gm, gv, gok)
    else:
        lm, lv = level
    gpost_v = 1 / (1 / gv + 1 / lv)
    gpost_m = gpost_v * (gm / gv + lm / lv)
    pv = 1 / (1 / vv + 1 / (t2 + gpost_v[grp]))
    pm = pv * (xx / vv + gpost_m[grp] / (t2 + gpost_v[grp]))
    return pm, pv, float(t2)


def fit_materials_parts(model, rows, E, emit_x=None, quiet=False, chunk_texels=60_000, n1=32, n2=64, n_light=32, seed=31):
    """every texel's material with the highlight shared by each connected part (the unit the photos can decide):
    1. stage 1 per unit: rays from the log-uniform mixture; alpha by golden section, F0 by its profile (exact Fresnel),
       theta = (m, b = m c) exactly at that F0, with the per-texel diffuse values eliminated; their errors;
    2. log alpha shrunk toward the unit's object (empirical Bayes, measured spread between parts of an object), the
       object toward the scene;
    3. stage 2: rays half centred on that alpha; F0 (from stage 1's) and theta again;
    4. theta = (m, b, k = F0 / F0c) shrunk the same way (k's level the physical IOR prior; m's and b's their physical
       domain [0, 1], among the metal parts only);
    5. per texel the diffuse value with W_d and the dielectric highlight at the final F0 (exact Fresnel at the unit's
       own F0 plus the interpolated change to the shrunk F0). Returns per-texel arrays (numpy) and a report."""
    t0 = time.time()
    S = model.S
    rows = np.asarray(rows); k = len(rows)
    _tables()
    F0c, kvar, kmax = f0_prior()
    part = S.part_row[rows].astype(np.int64)
    order = np.argsort(part, kind='stable')
    rs, ps = rows[order], part[order]
    Es = np.asarray(E)[order]
    chunks = _unit_chunks(ps, chunk_texels)
    up, uinv = np.unique(ps, return_inverse=True)
    nU = len(up)
    obj_of_part = np.zeros(S.npart, np.int64); obj_of_part[S.part_f] = S.obj
    uo_, grp = np.unique(obj_of_part[up], return_inverse=True)
    grp_t = torch.as_tensor(grp, device=DEV); ngrp = len(uo_)
    uinv_t = torch.as_tensor(uinv, device=DEV)
    # 1. stage 1
    la1 = torch.zeros(nU, device=DEV); lv1 = torch.full((nU,), float('inf'), device=DEV)
    th = torch.zeros((nU, 5), device=DEV); thv = torch.zeros((nU, 5), device=DEV)
    below = torch.zeros(nU, dtype=torch.bool, device=DEV)
    store = {}
    t1 = time.time()

    F0s1 = torch.full((nU,), F0c, device=DEV)
    diag = {}

    def keep(out, pos, ui):
        Sd, S0, S1, Fb, sd_, sm_, alo = out['parts']
        G = out['G']
        F0o = out['F0'][out['unit_t'][G.t_t]]
        # the node integrals in float16 (memory), each observation scaled by its largest: a sharp lobe on a point light
        # can exceed float16's range, and inf * 0 made the texel's diffuse value NaN
        Sdn = out['Sdn']; nsc = Sdn.abs().amax(dim=(1, 2)).clamp(min=1e-30)
        store[len(store)] = {'pos': pos, 't': G.t_t.cpu(), 'I': G.I_t.cpu(), 'w': out['w'].cpu(), 'mo': G.cos_o.cpu(), 'al': alo.cpu(),
                           'Sd': Sd.cpu(), 'S0': S0.cpu(), 'S1': S1.cpu(), 'sm': sm_.cpu(), 'Sdn': (Sdn / nsc[:, None, None]).half().cpu(),
                           'Sdn_sc': nsc.cpu(), 'F0own': F0o.cpu()}
        th[ui] = out['theta']; thv[ui] = out['theta_var']; below[ui] = out['below']; F0s1[ui] = out['F0']
        for k_, v_ in out['diag'].items():
            if k_ not in diag:
                diag[k_] = torch.zeros((nU,) + tuple(v_.shape[1:]), dtype=v_.dtype, device=DEV)
            diag[k_][ui] = v_

    for a_, b_ in chunks:
        out = fit_unit_chunk(model, rs[a_:b_], ps[a_:b_], 1, n_env=n1, n_light=n_light, emit_x=emit_x, seed=seed, E=Es[a_:b_])
        ui = torch.as_tensor(np.searchsorted(up, out['units']), device=DEV)
        la1[ui] = out['la']; lv1[ui] = out['la_var']
        keep(out, np.arange(a_, b_), ui)
    if not quiet:
        print('  materials stage 1 (%d texels, %d parts, %d rays per observation): %.0fs' % (k, nU, n1, time.time() - t1))
    # 2. alpha shrunk toward the object, objects toward the scene
    la_p, la_pv, t2a = _shrink(la1, lv1, grp_t, ngrp)
    la2 = la1.clone(); lv2 = lv1.clone()
    # 3. stage 2, only where there is a highlight layer: with m = 0 and k = 0 the integrals do not enter the result
    spec = (th[:, 0] > 0) | (th[:, 4] > 0)
    sel = spec[uinv_t].cpu().numpy()
    t2 = time.time()
    n2t = 0
    if sel.any():
        idx = np.nonzero(sel)[0]
        rs2, ps2 = rs[idx], ps[idx]
        for a2, b2 in _unit_chunks(ps2, chunk_texels):
            pos = idx[a2:b2]
            uu = np.unique(ps[pos]); ui = torch.as_tensor(np.searchsorted(up, uu), device=DEV)
            out = fit_unit_chunk(model, rs[pos], ps[pos], 2, la_c=la_p[ui], la_prior=(la_p[ui], la_pv[ui]), F0_start=F0s1[ui],
                                 n_env=n2, n_light=n_light, emit_x=emit_x, seed=seed, E=Es[pos])
            la2[ui] = out['la']; lv2[ui] = out['la_var']
            keep(out, pos, ui)                        # later entries replace the stage-1 integrals of these texels
            n2t += len(pos)
    if not quiet:
        print('  materials stage 2 (%d rays per observation, %d texels of %d parts with a highlight layer): %.0fs'
              % (n2, n2t, int(spec.sum()), time.time() - t2))
    # 4. theta shrunk
    if os.environ.get('MAT4_DUMP'):
        torch.save({'th': th, 'thv': thv, 'la1': la1, 'lv1': lv1, 'grp': grp_t, 'ngrp': ngrp}, os.environ['MAT4_DUMP'])
    # m and b only among the parts the evidence made metal: the others keep m = b = 0 and stay out. A choice by
    # evidence is no measurement of m with zero error (entered so, variance 1e-12, it pulled every metal part of an
    # object with a few dielectric parts to m = 0, STEP19)
    levels = [(0.5, 1 / 12)] * 4 + [(1.0, kvar)]
    ths = torch.zeros_like(th); thsv = torch.full_like(th, 1e-12); t2s = []
    metal = th[:, 0] > 0
    mi_ = metal.nonzero().squeeze(1)
    if len(mi_):
        _, gm_ = torch.unique(grp_t[mi_], return_inverse=True)
        for j in range(4):
            ths[mi_, j], thsv[mi_, j], t2_ = _shrink(th[mi_, j], thv[mi_, j], gm_, int(gm_.max()) + 1, level=levels[j])
            t2s.append(t2_)
    ths[:, 4], thsv[:, 4], t2_ = _shrink(th[:, 4], thv[:, 4], grp_t, ngrp, level=levels[4])
    t2s.append(t2_)
    m = ths[:, 0].clamp(0, 1); bq = torch.minimum(ths[:, 1:4].clamp(min=0), m[:, None])
    kk = ths[:, 4].clamp(0, kmax)
    F0u = kk * F0c
    # 5. per texel the diffuse value (from the newest integrals of every texel: stage 2 where it ran)
    a = torch.zeros((k, 3), device=DEV)
    for _, q in sorted(store.items()):
        pos = torch.as_tensor(q['pos'], device=DEV)
        G = type('G', (), {})(); G.nt = len(pos); G.t_t = q['t'].to(DEV)
        ui_t = uinv_t[pos]
        dv = lambda n_: q[n_].to(DEV)
        F0o = F0u[ui_t][G.t_t]; mo_, al_ = dv('mo'), dv('al')
        Wd = 1 - lobe_Fbar(mo_, al_, F0o)
        Sdn = dv('Sdn').float() * dv('Sdn_sc')[:, None, None]
        Sd = dv('Sd') + torch.einsum('ocj,oj->oc', Sdn, f0_weights(F0o) - f0_weights(dv('F0own')))
        E_, Ea = lobe_E(mo_, al_)
        sd_ = ms_scale(E_, Ea, favg_diel(F0u)[ui_t][G.t_t])
        a[pos], _ = _a_given(G, dv('I'), dv('w'), Wd, Sd, dv('S0'), dv('S1'), sd_, dv('sm'), m[ui_t], bq[ui_t], torch.ones_like(m[ui_t]))
    # back to the caller's order
    inv = np.empty(k, np.int64); inv[order] = np.arange(k)
    ut = uinv_t[torch.as_tensor(inv, device=DEV)]
    a = a[torch.as_tensor(inv, device=DEV)]
    a = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    Et = torch.as_tensor(np.asarray(E), dtype=torch.float32, device=DEV).clamp(min=1e-9)
    mt = m[ut]
    alb = (a / ((1 - mt)[:, None].clamp(min=1e-3) * Et)).cpu().numpy()
    c = (bq / m[:, None].clamp(min=1e-6)).clamp(0, 1)[ut].cpu().numpy()
    res = {'rows': rows, 'albedo': alb, 'diffuse': a.cpu().numpy(), 'metallic': mt.cpu().numpy(), 'metal_colour': c,
           'roughness': la2.exp().sqrt()[ut].cpu().numpy(), 'log_alpha_var': lv2[ut].cpu().numpy(), 'F0': F0u[ut].cpu().numpy(),
           'alpha_below_resolution': below[ut].cpu().numpy(), 'part': part,
           'units': {'parts': up, 'roughness': la2.exp().sqrt().cpu().numpy(), 'metallic': m.cpu().numpy(), 'F0': F0u.cpu().numpy(),
                     'metal_colour': (bq / m[:, None].clamp(min=1e-6)).clamp(0, 1).cpu().numpy(), 'theta_var': thv.cpu().numpy(),
                     'roughness_shrunk': la_p.exp().sqrt().cpu().numpy(), 'F0_unshrunk': F0s1.cpu().numpy(),
                     'diagnostics': {k_: v_.cpu().numpy() for k_, v_ in diag.items()}},
           'spread_between_parts': {'log_alpha': t2a, 'theta': t2s}, 'seconds': time.time() - t0}
    if not quiet:
        print('  materials: %d texels, %d parts in %.0fs; metallic > 0.5 on %.1f%% of texels; roughness median %.2f; F0 median %.3f'
              % (k, nU, res['seconds'], 100 * float((mt > 0.5).float().mean()), float(np.median(res['roughness'])), float(np.median(res['F0']))))
    return res
