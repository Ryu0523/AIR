"""lptk4 imprint (STEP14 3.3): the agent marks a light imprint on the baked albedo; the tool re-fits the related light.
Replaces attribute4.py, whose neighbour-ratio evidence the user dropped.

The agent gives:
- an area: a pixel box in a training view (rows_in_box), objects (rows_of_objects), or texel rows;
- its judgement: "this area should be one albedo; what I see is light" (a shadow imprint, a light-pool imprint, a
  gradient on paint);
- how sure it is: sure=True: the area's texels that are in no step-2 group join the evidence as one more group;
  sure=False ("maybe"): nothing joins, the result is only compared;
- optionally the lights it suspects.
The tool measures and reports; it decides nothing:
1. measure(): how strong the imprint is: the robust spread of log(photo / E) in the area around its median (log).
2. candidates(): every light and the world, with the share of the imprint that a small change of that light alone
   (its strength and its shape) could explain, to first order (least squares of the imprint on the light's derivative
   patterns inside the area, the area's own albedo constant free). Ordered, not cut.
3. try_light(): that light alone (shape and strength; everything else held) fitted on the step-2 groups (+ the area
   if sure), not kept. Reports the imprint after, the parameter changes with the noise error and the spread over the
   groups, every group's misfit before and after (support or contradiction), and the side effects: the change of E
   outside the area (the albedo there changes the other way), overall and on the objects where it is largest.
4. apply(): the agent's choice.
"""
import numpy as np
import torch

import adjust4
import fitlights4
import viewmap

DEV = 'cuda'


def rows_in_box(S, view, box):
    """texel rows seen in a pixel box (x0, y0, x1, y1) of a training view"""
    rm = viewmap.rows_of_view(S, S.vnames.index(view))
    x0, y0, x1, y1 = box
    r = rm[y0:y1, x0:x1]
    return np.unique(r[r >= 0])


def rows_of_objects(S, names):
    ids = [S.names.index(n) for n in names]
    return np.nonzero(np.isin(S.obj[S.fo], ids))[0]


def shape_params(L):
    """the parameters that shape a light's pattern (its strength 'x' aside); an area light's facing is left to the
    agent (pass params= to free it)"""
    return {'sun': ['direction', 'angle'], 'area': ['location', 'size'], 'point': ['location'],
            'spot': ['location', 'direction', 'spot_size'], 'tube': ['location', 'axis', 'length']}.get(L['type'], [])


def _usable(S, rows):
    rows = np.asarray(rows)
    ok = ~S.cens[rows] & np.isfinite(S.fvar[rows]).all(1) & (S.fL[rows] > 0).all(1)
    return rows[ok]


def _photo_log(S, rows_t):
    L = torch.as_tensor(S.fL[rows_t.cpu().numpy()], dtype=torch.float32, device=DEV)
    return torch.log(L.clamp(min=1e-9)).mean(1)


def _logE(model, rows_t, over=None, world=None, free=()):
    tr = {}
    for nm, L in (over or {}).items():
        geo = any(p in adjust4.GEOM for n2, p in free if n2 == nm)
        tr[nm] = (L, model.unit(L, rows_t, cache=not geo))
    return torch.log(model.E(rows_t, tr, world).clamp(min=1e-9)).mean(1)


def _spread(d):
    m = d.median()
    return float(1.4826 * (d - m).abs().median()), float(m)


def measure(model, area_rows):
    rows = _usable(model.S, area_rows)
    rt = torch.as_tensor(rows, device=DEV)
    s, m = _spread(_photo_log(model.S, rt) - _logE(model, rt))
    return {'texels': int(len(rows)), 'spread': s, 'median': m}


def candidates(model, area_rows, names=None, quiet=False):
    """every light (and the world): how much of the imprint a small change of it alone could explain, first order"""
    S = model.S
    rows = _usable(S, area_rows)
    rt = torch.as_tensor(rows, device=DEV)
    d = _photo_log(S, rt) - _logE(model, rt)
    d = d - d.mean()
    out = []
    for nm in (names or [L['name'] for L in model.lights] + ['world']):
        free = [(nm, 'x')] + ([] if nm == 'world' else [(nm, p) for p in shape_params(model.light(nm))])
        P = adjust4.Params(model, free, rt)
        cols = []
        for q in range(P.n):
            e = np.zeros(P.n); e[q] = P.h[q]
            o1, w1 = P.apply(e); o0, w0 = P.apply(-e)
            cols.append((_logE(model, rt, o1, w1, free) - _logE(model, rt, o0, w0, free)) / (2 * P.h[q]))
        J = torch.stack(cols, 1)
        J = J - J.mean(0)                                  # the area's own albedo constant is free
        JtJ = J.T @ J
        sol = -torch.linalg.pinv(JtJ) @ (J.T @ d)          # the imprint moves by -J dp
        res = d + J @ sol
        out.append({'light': nm, 'explains': 1 - float((res ** 2).sum() / (d ** 2).sum().clamp(min=1e-30)),
                    'params': [p for _, p in free]})
    out.sort(key=lambda c: -c['explains'])
    if not quiet:
        print('imprint candidates (%d texels): ' % len(rows) + ', '.join('%s %.0f%%' % (c['light'], 100 * c['explains']) for c in out))
    return out


def try_light(model, name, groups, area_rows, sure=True, params=None, side_rows=None, quiet=False, lamp_views=None):
    """fit one light alone (shape + strength) on the step-2 groups (+ the area if sure); not kept"""
    S = model.S
    area_rows = np.asarray(area_rows)
    if params is None:
        params = [] if name == 'world' else shape_params(model.light(name))
    free = [(name, p) for p in params] + [(name, 'x')]
    g2 = dict(groups)
    if sure:
        ing = np.zeros(S.nobs, bool)
        for r in groups.values():
            ing[np.asarray(r)] = True
        extra = area_rows[~ing[area_rows]]
        if len(extra):
            g2['marked area'] = extra
    before = measure(model, area_rows)
    rep = fitlights4.fit_lights(model, free, g2, bounds=False, apply=False, quiet=True, lamp_views=lamp_views)
    world = np.asarray(rep['world'])
    over = {} if name == 'world' else {name: rep['lights'][name]}
    rows = _usable(S, area_rows); rt = torch.as_tensor(rows, device=DEV)
    after, _ = _spread(_photo_log(S, rt) - _logE(model, rt, over, world, free))
    # side effects: E outside the area (the albedo there changes the other way)
    if side_rows is None:
        rng = np.random.default_rng(0)
        rest = np.setdiff1d(_usable(S, np.arange(S.nobs)), area_rows)
        side_rows = np.sort(rng.choice(rest, min(200000, len(rest)), replace=False))
    st = torch.as_tensor(side_rows, device=DEV)
    dl = (_logE(model, st, over, world, free) - _logE(model, st)).cpu().numpy()
    ob = S.obj[S.fo[side_rows]]
    objs = []
    for o in np.unique(ob):
        m = ob == o
        objs.append((S.names[o], float(dl[m].mean()), int(m.sum())))
    objs.sort(key=lambda t: -abs(t[1]))
    Fg = rep['F_per_group']
    other = [k for k in Fg if k != 'marked area']
    res = {'light': name, 'free': free, 'sure': sure, 'imprint_before': before['spread'], 'imprint_after': after,
           'params': rep['params'], 'F_per_group': Fg,
           'F_other_start': float(sum(Fg[k][0] for k in other)), 'F_other_end': float(sum(Fg[k][1] for k in other)),
           'side': {'median_abs': float(np.median(np.abs(dl))), 'p90_abs': float(np.quantile(np.abs(dl), 0.9)),
                    'objects': objs[:5]},
           'trial': over.get(name), 'world': world.tolist(), 'seconds': rep['seconds']}
    if not quiet:
        print('try %s (%s): imprint %.4f -> %.4f; other groups F %.4g -> %.4g; outside: |dlogE| median %.4f, 90%% %.4f; most on %s (%.0fs)'
              % (name, 'sure' if sure else 'maybe', res['imprint_before'], after, res['F_other_start'], res['F_other_end'],
                 res['side']['median_abs'], res['side']['p90_abs'],
                 ', '.join('%s %+.3f' % (n, v) for n, v, _ in objs[:3]), rep['seconds']))
        for q in rep['params']:
            print('   %-10s change %s (noise +- %s, over groups +- %s)' % (q['param'], np.round(q['delta'], 4).tolist(),
                  np.round(q['se_delta'], 4).tolist(), np.round(q['se_groups'], 4).tolist()))
    return res


def apply(model, res):
    """keep a tried change (the agent's choice)"""
    if res['light'] == 'world':
        model.world = np.asarray(res['world'], float)
    else:
        i = next(k for k, L in enumerate(model.lights) if L['name'] == res['light'])
        model.lights[i] = dict(res['trial'])
