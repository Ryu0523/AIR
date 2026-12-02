"""lptk6 mirrors (STEP26). The agent says a region is a mirror (a fact, like clear glass): metallic 1, no diffuse layer,
perfectly smooth. The photos resolve a roughness only down to their pixel size, so "perfectly smooth" is the agent's
statement; with it the only number left is the reflectance of the mirror, and the photos measure it directly:

    photo of a mirror texel in a view  =  reflectance x radiance of what that view sees in the mirror

The geometry and the cameras are exact, so the view ray reflected at the texel meets the surface it shows. Where that
surface was photographed directly and is not clipped, both sides are measured, and the reflectance is the median of
their ratio (in log, so that noise on either side does not pull it). A surface with a highlight layer sends another
radiance toward the mirror than toward the cameras, by the highlight's part of it: its observations count with the
weight 1 - (the share of its region's photos that the highlight makes), 1 for a matte surface. No threshold, no model
of the mirror's surroundings. (Before, every region with any highlight layer was left out: a wall whose fit reported
F0 = 1e-5 against its matte fact took 99% of a mirror's observations with it, bedroom agent run.)
"""
import time
import numpy as np
import torch

DEV = 'cuda'


def _wmedian(v, w):
    """weighted median of the columns of v (n, 3) with weights w (n,)"""
    out = []
    for c in range(v.shape[1]):
        x, o = torch.sort(v[:, c])
        cw = torch.cumsum(w[o], 0)
        out.append(x[torch.searchsorted(cw, 0.5 * cw[-1]).clamp(max=len(x) - 1)])
    return torch.stack(out)


def measure(model, rows, highlight_share=None, quiet=False):
    """reflectance (3,) of the mirror whose observed texel rows are given, with its spread and how many observations
    carry it. highlight_share (regions,): the share of each region's photos that its highlight layer makes (0: matte or
    not fitted): the weight of its observations is 1 - share. Translucent sheets, other mirrors' photos and lamp patches
    are left out. With no usable observation: 1, reported as not measured."""
    import gloss4
    t0 = time.time()
    S = model.S
    G = gloss4.GroupObs(S, np.asarray(rows), None)
    P = G.P[G.t_t]; N = G.N[G.t_t]; o = G.o
    dr = 2 * (o * N).sum(-1, keepdim=True) * N - o               # the view ray, reflected at the texel
    O = P + N * (4 * S.offset_t(P))
    th, pid = S.cast_t(O, dr)
    hit = torch.isfinite(th)
    m = len(th)
    L = torch.zeros((m, 3), device=DEV); ok = torch.zeros(m, dtype=torch.bool, device=DEV)
    wgt = torch.ones(m, device=DEV)
    if hit.any():
        Hp = O[hit] + dr[hit] * th[hit, None]
        Lh, st, row, fid = S.lookup_t(pid[hit], Hp, with_row=True, with_fid=True, D=dr[hit])
        reg = S.obj_t[fid]
        good = (st == 0) & (row >= 0)
        good = good & ~torch.as_tensor(S.cens, device=DEV)[row.clamp(min=0)]          # the surface shown: no clipped view
        if getattr(S, 'translucent_obj_t', None) is not None:
            good = good & ~S.translucent_obj_t[reg]
        if getattr(S, 'mirror_face_t', None) is not None:
            good = good & ~S.mirror_face_t[fid]
        L[hit] = Lh; ok[hit] = good
        if highlight_share is not None:
            hs = torch.as_tensor(np.clip(np.asarray(highlight_share, np.float32), 0, 1), device=DEV)
            wgt[hit] = 1 - hs[reg]
    Y = G.I_t
    ok = ok & ~G.sat_t & (Y > 0).all(1) & (L > 0).all(1) & (wgt > 0)
    n = int(ok.sum())
    if n == 0:
        res = {'reflectance': [1.0, 1.0, 1.0], 'measured': False, 'observations': 0, 'of': int(m),
               'note': 'no view of this mirror shows a directly photographed surface: reflectance taken as 1'}
    else:
        lr = torch.log(Y[ok]) - torch.log(L[ok])
        med = _wmedian(lr, wgt[ok])
        mad = 1.4826 * _wmedian((lr - med).abs(), wgt[ok])
        nt = int(torch.unique(G.t_t[ok]).numel())
        res = {'reflectance': [float(v) for v in torch.exp(med).clamp(max=1.0)], 'measured': True,
               'ratio_median': [float(v) for v in torch.exp(med)], 'log_spread': [float(v) for v in mad],
               'error_factor': [float(v) for v in torch.exp(mad / max(nt, 1) ** 0.5)],
               'observations': n, 'of': int(m), 'texels': nt, 'weight_sum': float(wgt[ok].sum())}
    res['seconds'] = time.time() - t0
    if not quiet:
        print('mirror: reflectance %s (%s; %d of %d observations show a photographed surface; spread of the log ratio %s; %.1fs)'
              % (np.round(res['reflectance'], 3).tolist(), 'measured' if res['measured'] else 'not measured', res['observations'], res['of'],
                 np.round(res.get('log_spread', [0, 0, 0]), 3).tolist(), res['seconds']))
    return res
