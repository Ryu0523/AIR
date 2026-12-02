"""lptk6 regions: outlines the agent draws on photos -> observed texels (lptk5 session5's rule on lptk4's texels).

An outline is {'view': v, 'polygon': [[x, y], ...]} or {'view': v, 'box': [x0, y0, x1, y1]} in photo pixels (x right,
y down, origin at the top-left corner; pixel (i, j) covers [i, i+1) x [j, j+1)). Its texels are those the view sees
inside it:
  - the texel at the centre of every pixel whose centre is inside (the photo's own observation);
  - every texel whose centre projects inside, faces the camera and is seen by it (the camera ray toward the centre
    first meets the texel's own face, at the centre): catches texels smaller than a pixel, which pixel centres miss.
A region holds only what its outlines' views see; the same surface seen from other views is added by more outlines.

A third kind needs no view: {'space': [[x0, y0, z0], [x1, y1, z1]]}, a box in room coordinates: every observed texel
whose centre lies inside it. For many small parts of one material that fill a volume and show in many views (the legs
under rows of chairs, the bars of a window): outlined view by view they stay mostly in whatever region is behind them
(STEP26 section 18: a classroom's metal chair legs and window frames, a tenth of the pixels, carried half of the
relighting error, outlined in two views each).
"""
import math
import numpy as np

import viewmap


def check_shape(o):
    """validated outline {'view', 'polygon' | 'box'} or {'space'}"""
    if isinstance(o, dict) and o.get('space') is not None:
        if any(o.get(k) is not None for k in ('view', 'polygon', 'box')) or set(o) - {'view', 'polygon', 'box', 'space'}:
            raise ValueError("a box in the room is {'space': [[x0,y0,z0],[x1,y1,z1]]} alone (no view), got %r" % (o,))
        try:
            b = np.asarray(o['space'], float)
        except (TypeError, ValueError):
            b = np.zeros(0)
        if b.shape != (2, 3) or not np.isfinite(b).all() or not (b[0] < b[1]).all():
            raise ValueError('space must be [[x0, y0, z0], [x1, y1, z1]] with every first value below the second, got %r' % (o['space'],))
        return {'space': b.tolist()}
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if not (k == 'space' and v is None)}
    if not isinstance(o, dict) or 'view' not in o or (('polygon' in o) == ('box' in o)):
        raise ValueError("an outline is {'view': v, 'polygon': [[x,y],...]}, {'view': v, 'box': [x0,y0,x1,y1]} or "
                         "{'space': [[x0,y0,z0],[x1,y1,z1]]}, got %r" % (o,))
    extra = set(o) - {'view', 'polygon', 'box'}
    if extra:
        raise ValueError('unknown outline keys %s' % sorted(extra))
    if 'box' in o:
        b = [float(v) for v in o['box']]
        if len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]):
            raise ValueError('box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1, got %r' % (o['box'],))
        return {'view': o['view'], 'box': b}
    p = o['polygon']
    if isinstance(p, (str, bytes, dict)) or not hasattr(p, '__len__') or len(p) < 3:
        raise ValueError('polygon must be a list of at least 3 [x, y] points, got %r' % (p,))
    pts = [[float(q[0]), float(q[1])] for q in p]
    return {'view': o['view'], 'polygon': pts}


def inside(x, y, shape):
    """points (x, y) inside the outline (even-odd rule for polygons)"""
    if 'box' in shape:
        x0, y0, x1, y1 = shape['box']
        return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    P = shape['polygon']
    ins = np.zeros(np.shape(x), bool)
    for i in range(len(P)):
        (xi, yi), (xj, yj) = P[i], P[i - 1]
        if yi == yj:
            continue
        cr = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
        ins ^= cr
    return ins


def bbox(shape):
    if 'box' in shape:
        return shape['box']
    a = np.asarray(shape['polygon'])
    return [a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()]


def view_index(S, v):
    if isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.isdigit()):
        k = int(v)
        if not 0 <= k < len(S.vnames):
            raise ValueError('view %r: there are %d views (0..%d)' % (v, len(S.vnames), len(S.vnames) - 1))
        return k
    if v not in S.vnames:
        raise ValueError('unknown view %r' % (v,))
    return S.vnames.index(v)


def outline_rows(S, shape, rowmap=None):
    """sorted observed-texel rows inside one outline (see the module text)"""
    if 'space' in shape:
        import torch
        b = torch.as_tensor(shape['space'], dtype=S.C_t.dtype, device=S.C_t.device)
        return ((S.C_t >= b[0]) & (S.C_t <= b[1])).all(1).nonzero().squeeze(1).cpu().numpy().astype(np.int64)
    k = view_index(S, shape['view'])
    rm = viewmap.rows_of_view(S, k) if rowmap is None else rowmap
    H, W = rm.shape
    x0, y0, x1, y1 = bbox(shape)
    ix0, iy0, ix1, iy1 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0))), min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
    out = []
    if ix1 > ix0 and iy1 > iy0:
        yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
        m = inside(xx + 0.5, yy + 0.5, shape)
        r = rm[iy0:iy1, ix0:ix1][m]
        out.append(r[r >= 0])
    # texel centres projected into the view (GPU)
    import torch
    M = torch.as_tensor(S.c2w[k], dtype=torch.float64, device=S.C_t.device)
    Cc = M[:3, 3]
    pc = (S.C_t.double() - Cc) @ M[:3, :3]
    z = -pc[:, 2]
    zz = torch.where(z > 0, z, torch.ones_like(z))
    x = W / 2 + S.f * pc[:, 0] / zz
    y = H / 2 - S.f * pc[:, 1] / zz
    cand = ((z > 0) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)).nonzero().squeeze(1)
    if len(cand):
        q = S.C_t[cand].double() - Cc
        face = (q * S.Nt_row[cand].double()).sum(1) < 0
        cand, q = cand[face], q[face]
    if len(cand):
        xi, yi = x[cand].cpu().numpy(), y[cand].cpu().numpy()
        ins = torch.as_tensor(inside(xi, yi, shape), device=cand.device)
        cand, q = cand[ins], q[ins]
    if len(cand):
        dist = q.norm(dim=1)
        d = (q / dist[:, None]).float()
        th, fid = S.cast_t(Cc.float().expand(len(cand), 3).contiguous(), d)
        vis = torch.isfinite(th) & (fid == S.fo_t[cand]) & ((th - dist.float()).abs() <= S.cell_t[cand])
        out.append(cand[vis].cpu().numpy())
    if not out:
        return np.zeros(0, np.int64)
    return np.unique(np.concatenate(out)).astype(np.int64)
