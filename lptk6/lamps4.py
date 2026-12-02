"""lptk4 lamps (STEP15 section 4): the agent points at a lamp it sees in a photo; the tool returns the patch.

patch(S, view, x, y): the texel under that pixel and every clipped texel connected to it through neighbouring
clipped texels of the same region (the photos' own saturation decides the extent, no brightness threshold).
patch(S, view, box=(x0, y0, x1, y1)): every texel seen in the box that is clipped, plus their connected clipped
regions; for a lamp that is not clipped, every texel in the box.
The agent then says which light it is: the rows go to Scene4.set_emitter_rows (kept out of the measured light) and
to fit_lights(..., lamp_views={light: rows}) as direct-view evidence. The patch's extent never sets a light's
position or size.
"""
import math
import numpy as np

import viewmap

_cache = {}


def _labels(S):
    """connected components of the clipped texels (neighbour pairs of one region, both clipped)"""
    key = (id(S), S.reg_gen)
    if key not in _cache:
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        m = S.cens[S.pi] & S.cens[S.pj] & S.same_region(S.pi, S.pj)
        i, j = S.pi[m].astype(np.int64), S.pj[m].astype(np.int64)
        A = sp.coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(S.nobs, S.nobs)).tocsr()
        _, lab = connected_components(A, directed=False)
        lab = np.where(S.cens, lab, -1)
        _cache[key] = lab
    return _cache[key]


def patch(S, view, x=None, y=None, box=None):
    rm = viewmap.rows_of_view(S, S.vnames.index(view))
    if box is not None:
        x0, y0, x1, y1 = box
        r = np.unique(rm[y0:y1, x0:x1]); r = r[r >= 0]
    else:
        r = np.array([rm[int(y), int(x)]]); r = r[r >= 0]
    if not len(r):
        return {'rows': np.zeros(0, np.int64), 'texels': 0, 'note': 'no surface under that pixel'}
    lab = _labels(S)
    cl = r[S.cens[r]]
    if len(cl):
        comps = np.unique(lab[cl])
        rows = np.nonzero(np.isin(lab, comps))[0]
        if box is not None:
            rows = np.union1d(rows, cl)
    else:
        rows = r                       # not clipped: the agent's box itself
    # where the patch is and how large (extent): the lamp as the photos show it, semantic evidence for the agent, and
    # a light may start from it (user, 11-10: a fixture can be a source of semantic evidence or the start of the
    # optimisation). The light fit itself never reads it: there the patch counts only as radiance
    ob, cnt = np.unique(S.obj[S.fo[rows]], return_counts=True)
    o = np.argsort(-cnt)
    out = {'rows': rows, 'texels': int(len(rows)), 'clipped_share': float(S.cens[rows].mean()),
           'objects': [(S.names[ob[k]], int(cnt[k])) for k in o[:5]],
           'photo_median': np.median(np.where(S.cens[rows][:, None], S.cbound[rows], S.fL[rows]), 0).tolist()}
    out.update(by_direction(S, rows))
    out['extent'] = extent(S, rows)
    return out


def extent(S, rows):
    """where a patch of texels is and how large: its centre, its normal (area-weighted, facing the cameras; flatness:
    the length of that mean normal, 1 for a flat patch), the two main axes in its plane with the patch's size along
    each (the spread of the texel centres plus one texel), its thickness along the normal, and its box in room
    coordinates"""
    rows = np.asarray(rows, np.int64)
    if not len(rows):
        return None
    C = S.texel_centres(rows).astype(np.float64); cell = S.cell[rows].astype(np.float64)
    w = cell ** 2
    cen = (C * w[:, None]).sum(0) / w.sum()
    nm = ((S.Nf[S.fo[rows]] * S.side[rows][:, None]) * w[:, None]).sum(0) / w.sum()
    flat = float(np.linalg.norm(nm))
    D = C - cen
    ev, U = np.linalg.eigh((D * w[:, None]).T @ D / w.sum())
    n = nm / flat if flat > 0 else U[:, 0]
    u = U[:, 2] - (U[:, 2] @ n) * n
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 0 else U[:, 1]
    v = np.cross(n, u)
    c1 = float(np.median(cell))
    span = lambda ax: float((D @ ax).max() - (D @ ax).min())
    mid = lambda ax: 0.5 * float((D @ ax).max() + (D @ ax).min())
    centre = cen + mid(u) * u + mid(v) * v
    r_ = lambda q: np.round(np.asarray(q, float), 4).tolist()
    return {'centre': r_(centre), 'normal': r_(n), 'flatness': round(flat, 4), 'axis_u': r_(u), 'axis_v': r_(v),
            'size_u': round(span(u) + c1, 4), 'size_v': round(span(v) + c1, 4), 'thickness': round(span(n), 4),
            'bbox_min': r_(C.min(0)), 'bbox_max': r_(C.max(0))}


def by_direction(S, rows):
    """is the patch clipped from every direction that sees it? A surface that emits is; a reflection of a light on a
    glossy surface is clipped in some views and darker in the others. Measured from the views of the patch's texels:
    the share of texels clipped in every view, the share clipped in some views only, and for those the median of their
    unclipped views (photo units, grey; the clip level is 1). No threshold: the agent reads the numbers."""
    rows = np.asarray(rows, np.int64)
    if not len(rows):
        return {}
    a, b = S.row_ptr[rows], S.row_ptr[rows + 1]
    cnt = b - a
    idx = np.repeat(a, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    tex = np.repeat(np.arange(len(rows)), cnt)
    sat = np.asarray(S.obs_sat[idx], bool); uns = (np.asarray(S.obs_n[idx]) > 0) & ~sat
    ns = np.bincount(tex, sat, len(rows)); nu = np.bincount(tex, uns, len(rows))
    every = (ns > 0) & (nu == 0); some = (ns > 0) & (nu > 0)
    m = uns & some[tex]
    return {'clipped_in_every_view': round(float(every.mean()), 3), 'clipped_in_some_views_only': round(float(some.mean()), 3),
            'unclipped_views_of_those_median': round(float(np.median(np.asarray(S.obs_L[idx][m], np.float64).mean(1))), 3) if m.any() else None,
            'clipped_views_share': round(float(sat.sum() / max(sat.sum() + uns.sum(), 1)), 3),
            'direction_note': 'a surface that emits is clipped from every direction that sees it; a patch clipped in some views '
                              'and darker in the others is a reflection (a highlight), not a lamp'}


def surface_views(S, L, n=8):
    """what the photos show where the cameras look at an area light's own surface. The scene is exported with the light
    as a surface that shines with its radiance, so a camera that looks at it from its emitting side with nothing in
    between must see that radiance (or be clipped). n x n points on the light, every view: the point is used when the
    view lies on the emitting side, the point projects into the photo and the camera ray reaches it before any
    geometry (a sheet in between: not used, the sheet's own evidence holds it; glass is not in the way). Returns
    {'points': samples used, 'clipped_share': share of them whose pixel is clipped, 'photo_median': per channel the
    median of the unclipped pixels (None: none)}; None for a light without a surface. Measured and reported only: the
    fit does not use it (the agent's rectangle is rarely exactly the emitter's outline, see lamp patches above)."""
    import torch, lights4, adjust4
    if L.get('type') != 'area':
        return None
    # the same for the same geometry (the photos and the scene stay): kept per light (STEP26 notes 2026-11-20 item C)
    memo = S.__dict__.setdefault('_surface_views', {})
    key = (adjust4.lkey(L), n)
    if key in memo:
        return memo[key]
    out = _surface_views(S, L, n)
    if len(memo) > 256:
        memo.clear()
    memo[key] = out
    return out


def _surface_views(S, L, n):
    import torch, lights4
    dev = S.C_t.device
    x, y, z = lights4.frame(L['direction'], L.get('xaxis'))
    c = torch.as_tensor(L['location'], dtype=torch.float32, device=dev)
    sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
    g = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n - 0.5
    u, v = torch.meshgrid(g, g, indexing='ij')
    u, v = u.reshape(-1), v.reshape(-1)
    if L.get('shape', 'rect') == 'disk':
        keep = u * u + v * v <= 0.25
        u, v = u[keep], v[keep]
    P = c[None] + u[:, None] * float(sz[0]) * x[None] + v[:, None] * float(sz[1]) * y[None]
    W, H, f = S.W, S.H, S.f
    vals, sats = [], []
    for k in range(len(S.vnames)):
        M = torch.as_tensor(S.c2w[k], dtype=torch.float32, device=dev)
        Cc = M[:3, 3]
        q = P - Cc
        dist = q.norm(dim=1)
        front = (-(q * z[None]).sum(1)) > 0                    # the camera is on the emitting side
        pc = q @ M[:3, :3]
        zc = -pc[:, 2]
        zz = torch.where(zc > 0, zc, torch.ones_like(zc))
        px = torch.floor(W / 2 + f * pc[:, 0] / zz).long(); py = torch.floor(H / 2 - f * pc[:, 1] / zz).long()
        ok = front & (zc > 0) & (px >= 0) & (px < W) & (py >= 0) & (py < H) & (dist > 0)
        if not ok.any():
            continue
        i = ok.nonzero().squeeze(1)
        d = q[i] / dist[i, None]
        th, _ = S.cast_t(Cc.expand(len(i), 3).contiguous(), d)
        i = i[~(th < dist[i])]                                 # nothing before the point
        if not len(i):
            continue
        xi, yi = px[i].cpu().numpy(), py[i].cpu().numpy()
        lo = np.asarray(S.z['lo'][k]); hi = np.asarray(S.z['hi'][k]); st = np.asarray(S.z['sat'][k])
        vals.append(0.5 * (lo[yi, xi].astype(np.float64) + hi[yi, xi].astype(np.float64))); sats.append(st[yi, xi])
    if not vals:
        return {'points': 0, 'clipped_share': None, 'photo_median': None}
    vals = np.concatenate(vals).reshape(-1, 3); sats = np.concatenate(sats).astype(bool)
    return {'points': int(len(sats)), 'clipped_share': float(sats.mean()),
            'photo_median': np.median(vals[~sats], 0).tolist() if (~sats).any() else None}


def behind_face(S, L, show=4):
    """what the photos show behind an area light's face. In the model and in the export an area light is an opaque
    surface that shines to one side: a ray that meets its face from that side reads the light and nothing behind it
    (core4 gather, trans4.lights_in_front; the export's black sheet behind every area light). The photos were taken
    without such a surface: a pixel whose camera ray meets the face from its shining side before it reaches the
    surface the pixel shows is a picture of what lies behind the face, and the export shows the light there instead.
    Those pixels, over all views, read from the views' own per-pixel geometry (no ray is cast; the same test as
    lights_in_front: the shining side, in front of the camera, inside the outline, before the pixel's surface):
      'pixels', 'views'; 'shows': the shares of the pixels that show nothing (the ray leaves the scene), a texel
      marked as this lamp, a texel marked as another lamp, a clipped pixel, a pixel that is not clipped;
      'marked_metres_behind': the median distance behind the face of the texels marked as this lamp;
      'marked_in_front': of the texels marked as this lamp, those on the shining side of the face's plane and inside its
      outline: how many, of how many, and how far in front of the face (5 / 50 / 95 %);
      'not_clipped': for the pixels that are not clipped (and not marked as a lamp): the photos' median, the distance
      of their surfaces behind the face along its normal at 5 / 25 / 50 / 75 / 95 % of those pixels, and the regions
      they are in (the `show` largest; the shares are of all the pixels).
    The percentages and the number of regions listed are for display. Measured and reported only: no threshold says
    what is near or bright, nothing is judged, and no fit reads it. None for a light without a face."""
    import lights4
    if L.get('type') != 'area':
        return None
    x, y, z = [np.asarray(q.detach().cpu().numpy(), np.float64) for q in lights4.frame(L['direction'], L.get('xaxis'))]
    c = np.asarray(L['location'], np.float64)
    sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
    hx, hy = 0.5 * float(sz[0]), 0.5 * float(sz[1])
    disk = L.get('shape', 'rect') == 'disk'
    corners = c + np.array([[a * hx, b * hy] for a in (-1, 1) for b in (-1, 1)]) @ np.stack([x, y])
    W, H, f = int(S.W), int(S.H), float(S.f)
    lam = S.emit_lamp_t.cpu().numpy() if getattr(S, 'emit_lamp_t', None) is not None else None
    enames = list(getattr(S, 'emit_names', []) or [])
    me = enames.index(L['name']) if L.get('name') in enames else -2
    # the texels marked as this lamp that lie on the shining side of the face's plane, inside its outline (from their
    # centres; 2026-12-01): the face hides what is behind it, these stand in front of it, between the light and the room
    front = None
    if lam is not None and me >= 0:
        mrows = np.nonzero(lam == me)[0]
        if len(mrows):
            pm = S.texel_centres(mrows).astype(np.float64) - c
            um, vm, hm = pm @ x, pm @ y, pm @ z
            inm = ((um / hx) ** 2 + (vm / hy) ** 2 <= 1) if disk else ((np.abs(um) <= hx) & (np.abs(vm) <= hy))
            fr = inm & (hm > 0)
            front = {'texels': int(fr.sum()), 'marked': int(len(mrows)), 'share': float(fr.mean()),
                     'metres_in_front': np.round(np.percentile(hm[fr], [5, 50, 95]), 4).tolist() if fr.any() else None}
    acc = []; nv = 0
    for k in range(len(S.vnames)):
        M = np.asarray(S.c2w[k], np.float64); C = M[:3, 3]; R = M[:3, :3]
        h = float((c - C) @ z)
        if h >= 0:                                       # the camera is not on the shining side of the face's plane
            continue
        pc = (corners - C) @ R; dep = -pc[:, 2]
        if (dep <= 0).all():
            continue
        if (dep <= 1e-6 * abs(h)).any():                 # the face reaches behind the camera: every pixel is tried
            i0, i1, j0, j1 = 0, W, 0, H
        else:
            px, py = W / 2 + f * pc[:, 0] / dep, H / 2 - f * pc[:, 1] / dep
            i0, i1 = max(int(np.floor(px.min())), 0), min(int(np.ceil(px.max())) + 1, W)
            j0, j1 = max(int(np.floor(py.min())), 0), min(int(np.ceil(py.max())) + 1, H)
            if i0 >= i1 or j0 >= j1:
                continue
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
        ii, jj = ii.ravel(), jj.ravel()
        D = np.stack([(ii + 0.5 - W / 2) / f, -(jj + 0.5 - H / 2) / f, -np.ones(len(ii))], 1) @ R.T
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        dz = D @ z
        t = h / np.where(dz < 0, dz, -1e-30)
        p = C + t[:, None] * D - c
        u, v = p @ x, p @ y
        inside = ((u / hx) ** 2 + (v / hy) ** 2 <= 1) if disk else ((np.abs(u) <= hx) & (np.abs(v) <= hy))
        fid = np.asarray(S.z['fid'][k])[jj, ii]
        has = fid >= 0
        tg = np.where(has, np.linalg.norm(np.asarray(S.z['pos'][k])[jj, ii].astype(np.float64) - C, axis=1), np.inf)
        ok = (dz < 0) & (t > 0) & (t < tg) & inside
        if not ok.any():
            continue
        nv += 1
        ii, jj, has, fid = ii[ok], jj[ok], has[ok], fid[ok]
        row = viewmap.rows_of_pixels(S, k, jj, ii)
        reg = np.where(row >= 0, S.reg_row[np.maximum(row, 0)], np.where(has, S.reg_face[np.maximum(fid, 0)], -1))
        mark = np.where(row >= 0, lam[np.maximum(row, 0)], -1) if lam is not None else np.full(len(row), -1)
        val = 0.5 * (np.asarray(S.z['lo'][k])[jj, ii].astype(np.float64) + np.asarray(S.z['hi'][k])[jj, ii].astype(np.float64))
        acc.append(np.column_stack([has, reg, np.where(has, (tg[ok] - t[ok]) * np.abs(dz[ok]), np.inf), mark,
                                    np.asarray(S.z['sat'][k])[jj, ii].astype(bool), val.reshape(len(ii), -1)]))
    if not acc:
        return {'pixels': 0, 'views': 0, 'marked_in_front': front}
    A = np.concatenate(acc); n = len(A)
    has, reg, dep, mark, sat, val = A[:, 0] > 0, A[:, 1].astype(np.int64), A[:, 2], A[:, 3].astype(np.int64), A[:, 4] > 0, A[:, 5:]
    own = mark == me
    oth = (mark >= 0) & ~own
    rest = has & ~own & ~oth
    clip, free = rest & sat, rest & ~sat
    r_ = lambda q, d=3: np.round(np.asarray(q, float), d).tolist()
    out = {'pixels': int(n), 'views': int(nv),
           'shows': {'nothing': float((~has).mean()), 'marked_as_this_lamp': float(own.mean()), 'marked_as_another_lamp': float(oth.mean()),
                     'clipped': float(clip.mean()), 'not_clipped': float(free.mean())},
           'marked_metres_behind': round(float(np.median(dep[own])), 4) if own.any() else None, 'not_clipped': None,
           'marked_in_front': front}
    if free.any():
        rr, cnt = np.unique(reg[free], return_counts=True); o = np.argsort(-cnt)
        out['not_clipped'] = {'pixels': int(free.sum()), 'photo_median': r_(np.median(val[free], 0)), 'metres_behind': r_(np.percentile(dep[free], [5, 25, 50, 75, 95]), 4),
                              'regions': [{'region': S.names[rr[q]] if rr[q] >= 0 else None, 'share': float(cnt[q] / n),
                                           'metres_behind_median': round(float(np.median(dep[free & (reg == rr[q])])), 4),
                                           'photo_median': r_(np.median(val[free & (reg == rr[q])], 0))} for q in o[:show]],
                              'regions_in_all': int(len(rr))}
    return out


def behind_face_text(nm, q):
    """the report's lines for one light's behind_face (q with 'radiance' added)"""
    if not q:
        return []
    if not q.get('pixels'):
        mf = q.get('marked_in_front')
        return [] if not (mf and mf.get('texels')) else [
            '   light %-14s no photo looks through its face; of the %d texels marked as this lamp, %d (%.0f%%) lie on the shining side of the face, %s m in '
            'front of it (5 / 50 / 95%%): they stand between the light and the room' % (nm, mf['marked'], mf['texels'], 100 * mf['share'], mf['metres_in_front'])]
    s = q['shows']
    out = ['   light %-14s behind its face: %d pixels of %d photos look at it. They show: nothing %.0f%%, a texel marked as this lamp %.0f%%, '
           'as another lamp %.0f%%, a clipped pixel %.0f%%, a pixel that is not clipped %.0f%%'
           % (nm, q['pixels'], q['views'], 100 * s['nothing'], 100 * s['marked_as_this_lamp'], 100 * s['marked_as_another_lamp'],
              100 * s['clipped'], 100 * s['not_clipped'])]
    mf = q.get('marked_in_front')
    if mf and mf.get('texels'):
        out.append('      of the %d texels marked as this lamp, %d (%.0f%%) lie on the shining side of the face, %s m in front of it (5 / 50 / 95%%): the '
                   'face hides only what is behind it, so these stand out of it in the export and stand between the light and the room'
                   % (mf['marked'], mf['texels'], 100 * mf['share'], mf['metres_in_front']))
    f = q.get('not_clipped')
    if f:
        out.append('      where not clipped (%d pixels) the photos show %s (its radiance is %s) on surfaces %s m behind the face (5 / 25 / 50 / 75 / 95%% of '
                   'those pixels), in %s. In the export these pixels show the light\'s face (under its own lights with the photos\' picture of that '
                   'place, flat on the face; under any other light black): what is not the shining surface itself is hidden by it'
                   % (f['pixels'], f['photo_median'], None if q.get('radiance') is None else np.round(q['radiance'], 3).tolist(), f['metres_behind'],
                      ', '.join('%s %.0f%% (%.3g m)' % (g['region'], 100 * g['share'], g['metres_behind_median'])
                                for g in f['regions'] if round(100 * g['share']) >= 1) or 'regions under 1% each'))
    return out


FACE_CELLS = 1024            # most cells along a side of a light's face picture (work bound)


def face_picture(S, L, radiance, cap=None, panes=None):
    """what the photos show at an area light's face, as a picture on the face (for the export). A light's radiance is
    fitted from the light it throws into the room: the average over the directions toward the room. Toward the
    cameras the photos measure it directly, and for a source that is not the same in every direction (a window onto
    the sky) the two differ: one uniform surface cannot be both. So the export keeps the fitted light for the room and
    shows the cameras what they saw.
    The face is cut into cells no finer than the photos' own pixels there: the cell size is the median, over the views
    on the shining side that have the face's centre in front of them, of one pixel's size at that centre (distance /
    focal length); at most `cap` cells a side (work). Every such view gives each cell centre the pixel it projects to,
    when the view line reaches the face before any surface (the test of behind_face) and the eight pixels around that
    pixel see the face too (a pixel on the outline of a frame in front of the face is a mixture of frame and face in
    the photo). A cell's colour is that of the middle one of its pixels by brightness (the views that pass close to an
    outline still give a mixed pixel now and then; the middle one is a real pixel that most views agree with): a pixel
    that is not clipped counts with the photo's value, a clipped one with the light's radiance (there the photos only
    say "at least the clip level").
    A cell no view saw directly (behind a frame or a bar for every camera, behind a sheet, outside every photo) takes
    the nearest cell that one did, and the light's radiance when none did. The picture is for rays that meet the face
    directly: a view of the face through a sheer sheet reads the light's radiance, as the sheet's own fit took it
    (export_blend4 tells the two apart by the transparent surfaces a camera ray has passed).
    Returns {'image': (nv, nu, 3) float32 with row 0 at the -y edge, 'origin', 'x', 'y', 'half': (hx, hy), 'cells',
    'cell_size', 'radiance', 'seen': share of the cells some view saw directly, 'filled': share that took a
    neighbour's value, 'not_clipped': share of the pixels used that are not clipped}; None for a light without a
    face. No threshold, nothing is fitted, the light's geometry is not touched.
    panes (2026-12-01): the panes of clear glass that were taken out of the scene, as an open3d RaycastingScene. Then
    also 'glass' (nv, nu) bool: the cells behind which every view that sees them passes a pane before its line reaches
    a surface (geometry only). What a pixel shows through a pane - the pane's tint, its dirt, the room's reflection in
    it - belongs to the pane's place, which the face stands at, and differs from one part of the pane to another (an
    apartment: the same far point three to four times darker through the tinted lower pane than through the clear
    upper one); the surfaces far behind cannot carry it. The export shows the picture on those cells and lets the
    cameras look through the others. A cell no view saw takes the nearest seen cell's answer, as it takes its value.
    Clipping is per channel (2026-11-30): a channel at the photos' top code is at least that bright and takes the
    light's radiance where that is more; the other channels are measured. Taking the light's radiance for all three
    showed the orange strips of an apartment (red clipped, green and blue not) as white ones."""
    import lights4
    if L.get('type') != 'area':
        return None
    cap = FACE_CELLS if cap is None else cap
    x, y, z = [np.asarray(q.detach().cpu().numpy(), np.float64) for q in lights4.frame(L['direction'], L.get('xaxis'))]
    c = np.asarray(L['location'], np.float64)
    sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
    hx, hy = 0.5 * float(sz[0]), 0.5 * float(sz[1])
    Rl = np.asarray(radiance, np.float64).reshape(3)
    W, H, f = int(S.W), int(S.H), float(S.f)
    views, fp = [], []
    for k in range(len(S.vnames)):
        M = np.asarray(S.c2w[k], np.float64); C = M[:3, 3]
        if float((c - C) @ z) >= 0:                      # not on the shining side
            continue
        views.append(k)
        if float(-((c - C) @ M[:3, :3])[2]) > 0:         # the centre lies in front of the camera
            fp.append(float(np.linalg.norm(c - C)) / f)
    cell = float(np.median(fp)) if fp else max(hx, hy) * 2
    nu = int(min(cap, max(1, math.ceil(2 * hx / cell)))); nv = int(min(cap, max(1, math.ceil(2 * hy / cell))))
    u = ((np.arange(nu) + 0.5) / nu * 2 - 1) * hx; v = ((np.arange(nv) + 0.5) / nv * 2 - 1) * hy
    P = c + (np.tile(u, nv)[:, None] * x + np.repeat(v, nu)[:, None] * y)
    n = np.zeros(nu * nv); ncl = np.zeros(nu * nv); ng = np.zeros(nu * nv)
    cells_, vals_ = [], []
    for k in views:
        M = np.asarray(S.c2w[k], np.float64); C = M[:3, 3]
        q = P - C
        pc = q @ M[:3, :3]; dep = -pc[:, 2]
        ok = dep > 0
        d1 = np.where(ok, dep, 1.0)
        px = np.floor(W / 2 + f * pc[:, 0] / d1).astype(np.int64); py = np.floor(H / 2 - f * pc[:, 1] / d1).astype(np.int64)
        ok &= (px >= 0) & (px < W) & (py >= 0) & (py < H)
        i = np.nonzero(ok)[0]
        if not len(i):
            continue
        fmap = np.asarray(S.z['fid'][k])
        tmap = np.where(fmap >= 0, np.linalg.norm(np.asarray(S.z['pos'][k]).astype(np.float64) - C, axis=-1), np.inf)
        tP = np.linalg.norm(q[i], axis=1)
        see = tP < tmap[py[i], px[i]]                    # the view line reaches the face before the pixel's surface
        for dy in (-1, 0, 1):                            # and so do the pixels around it (no mixed pixel at an outline)
            for dx in (-1, 0, 1):
                if dy or dx:
                    see &= tP < tmap[np.clip(py[i] + dy, 0, H - 1), np.clip(px[i] + dx, 0, W - 1)]
        i = i[see]
        if not len(i):
            continue
        sat = np.asarray(S.z['sat'][k])[py[i], px[i]].astype(bool)
        n[i] += 1; ncl[i] += sat
        if panes is not None:       # does the line pass a pane before the surface its pixel shows (or the open sky)
            import open3d as o3d
            tq = np.linalg.norm(q[i], axis=1)
            rays = np.concatenate([np.broadcast_to(C, (len(i), 3)), q[i] / tq[:, None]], 1).astype(np.float32)
            ng[i] += panes.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy() < tmap[py[i], px[i]]
        cells_.append(i); vals_.append(_pixel_value(S, k, py[i], px[i], Rl).astype(np.float32))
    seen = n > 0
    img = np.tile(Rl, (nu * nv, 1))
    if cells_:
        ci = np.concatenate(cells_); cv = np.concatenate(vals_).astype(np.float64)
        o = np.lexsort((cv @ np.array([0.2126, 0.7152, 0.0722]), ci))        # by cell, then by brightness
        ci, cv = ci[o], cv[o]
        first = np.searchsorted(ci, np.nonzero(seen)[0]); cnt = n[seen].astype(np.int64)
        img[seen] = cv[first + (cnt - 1) // 2]
    gl = seen & (ng == n) if panes is not None else np.zeros(nu * nv, bool)
    if seen.any() and not seen.all():
        from scipy import ndimage
        j = ndimage.distance_transform_edt(~seen.reshape(nv, nu), return_distances=False, return_indices=True)
        img = img.reshape(nv, nu, 3)[j[0], j[1]].reshape(-1, 3)
        gl = gl.reshape(nv, nu)[j[0], j[1]].reshape(-1)
    return {'image': img.reshape(nv, nu, 3).astype(np.float32), 'glass': gl.reshape(nv, nu), 'origin': c.tolist(), 'x': x.tolist(), 'y': y.tolist(), 'half': [hx, hy],
            'cells': [nu, nv], 'cell_size': cell, 'radiance': Rl.tolist(), 'seen': float(seen.mean()),
            'filled': float((~seen).mean()) if seen.any() else 0.0,
            'not_clipped': float(1 - ncl.sum() / max(n.sum(), 1))}


def _pixel_value(S, k, py, px, radiance):
    """the photo's value of pixels of view k, per channel: the middle of its code's interval; a channel at the top
    code (its interval has no upper end) at least its lower end, or `radiance` where that is more"""
    lo = np.asarray(S.z['lo'][k])[py, px].astype(np.float64).reshape(len(py), -1)
    hi = np.asarray(S.z['hi'][k])[py, px].astype(np.float64).reshape(len(py), -1)
    return np.where(hi > 1, np.maximum(lo, radiance), 0.5 * (lo + hi))


def marked_value(S, rows, radiance, lights=()):
    """what the photos show at texels marked as a lamp (rows, sorted), as for the light faces: per texel the middle one
    by brightness of what its views show there. A view with clipped pixels on it shows their lower bounds (in a channel
    that is not clipped that is the photo's value), any other view the mean of its pixels. (Not "clipped if any view
    is": a tube that hangs below its fixture is seen against other surface points from every view, and the ceiling
    beside it, clipped in the one view where the tube is in front of it, would shine.) For the same reason a view
    counts only when its line to the texel does not pass the shining face of one of the area lights first: what such a
    view shows is that face. A channel at the top code takes radiance (k, 3) where that is more (0: the lamp has no
    surface of its own); above the middle of code 254 only the top code's lower end lies. Returns the values and
    shown (k,): some view counts (else the texel is not the lamp: 0)."""
    import lights4
    rows = np.asarray(rows, np.int64)
    m = np.zeros(S.nobs, bool); m[rows] = True
    i = np.nonzero(m[S.obs_row])[0]
    r = S.obs_row[i].astype(np.int64)
    if len(r) and len(lights):
        Pt = S.texel_centres(rows)[np.searchsorted(rows, r)]
        Cv = np.asarray(S.c2w, np.float64)[S.obs_view[i].astype(np.int64)][:, :3, 3]
        use = np.ones(len(r), bool)
        for L in lights:
            if L.get('type') != 'area':
                continue
            x, y, z = [np.asarray(q.detach().cpu().numpy(), np.float64) for q in lights4.frame(L['direction'], L.get('xaxis'))]
            c = np.asarray(L['location'], np.float64)
            a, b = (Cv - c) @ z, (Pt - c) @ z                       # the camera on the shining side, the texel behind it
            k = np.nonzero((a > 0) & (b < 0))[0]
            if not len(k):
                continue
            q = Cv[k] + (a[k] / (a[k] - b[k]))[:, None] * (Pt[k] - Cv[k]) - c
            sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
            u, v = q @ x / (0.5 * float(sz[0])), q @ y / (0.5 * float(sz[1]))
            use[k[(u ** 2 + v ** 2 <= 1) if L.get('shape', 'rect') == 'disk' else ((np.abs(u) <= 1) & (np.abs(v) <= 1))]] = False
        i, r = i[use], r[use]
    v = np.where(S.obs_sat[i][:, None], S.obs_lb[i], S.obs_L[i]).astype(np.float64)
    o = np.lexsort((v @ np.array([0.2126, 0.7152, 0.0722]), r)); r, v = r[o], v[o]
    first = np.searchsorted(r, rows); cnt = np.searchsorted(r, rows, side='right') - first
    v = np.where((cnt > 0)[:, None], v[np.minimum(first + np.maximum(cnt - 1, 0) // 2, max(len(r) - 1, 0))], 0.0) if len(r) else np.zeros((len(rows), 3))
    top = v > ((254 / 255 + 0.055) / 1.055) ** 2.4
    return np.where(top, np.maximum(v, radiance), v), cnt > 0


def through_faces(S, lights, chunk=4_000_000):
    """for every observation (texel x view): its view line passes the shining face of an area light before it reaches
    the texel (the test marked_value makes for marked texels); and per texel (S.nobs, 3) the largest radiance of the
    faces its views pass. Geometry only: the camera on the shining side of the face's plane, the texel's point behind
    it, the line between them inside the face's outline."""
    import lights4, fitlights4
    n = len(S.obs_row)
    thr = np.zeros(n, bool); rad = np.zeros((S.nobs, 3))
    area = [L for L in lights if L.get('type') == 'area']
    if not area or not n:
        return thr, rad
    Ct = S.texel_centres()
    Cam = np.asarray(S.c2w, np.float64)[:, :3, 3]
    for L in area:
        x, y, z = [np.asarray(q.detach().cpu().numpy(), np.float64) for q in lights4.frame(L['direction'], L.get('xaxis'))]
        c = np.asarray(L['location'], np.float64)
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        hx, hy = 0.5 * float(sz[0]), 0.5 * float(sz[1])
        Rl = np.asarray(fitlights4.lamp_radiance(L), np.float64).reshape(3)
        bt = (Ct - c) @ z; av = (Cam - c) @ z
        if not (bt < 0).any() or not (av > 0).any():
            continue
        for s in range(0, n, chunk):
            r = S.obs_row[s:s + chunk].astype(np.int64); v = S.obs_view[s:s + chunk].astype(np.int64)
            k = np.nonzero((bt[r] < 0) & (av[v] > 0))[0]
            if not len(k):
                continue
            a, b = av[v[k]], bt[r[k]]
            q = Cam[v[k]] + (a / (a - b))[:, None] * (Ct[r[k]] - Cam[v[k]]) - c
            u, w = q @ x / hx, q @ y / hy
            k = k[(u ** 2 + w ** 2 <= 1) if L.get('shape', 'rect') == 'disk' else ((np.abs(u) <= 1) & (np.abs(w) <= 1))]
            if len(k):
                thr[s + k] = True
                rr = np.unique(r[k]); rad[rr] = np.maximum(rad[rr], Rl)
    return thr, rad


def marked_lights(S, lights, rows):
    """for texels marked as a lamp: (on, radiance). on: the texel lies on its light's own face, that is, inside the
    outline of the area light it was marked as, seen along the light's direction (in front of the face or behind it:
    the mark says the two are one surface); radiance (k, 3): that of its light's surface, 0 for a light without one
    or a mark whose light is gone"""
    import lights4, fitlights4
    rows = np.asarray(rows, np.int64)
    on = np.zeros(len(rows), bool); rad = np.zeros((len(rows), 3))
    if not len(rows) or getattr(S, 'emit_lamp_t', None) is None:
        return on, rad
    lamp = S.emit_lamp_t.cpu().numpy()[rows]
    C = S.texel_centres(rows)
    by = {L['name']: L for L in lights}
    for i, nm in enumerate(S.emit_names):
        m = lamp == i
        L = by.get(nm)
        if L is None or not m.any():
            continue
        r = fitlights4.lamp_radiance(L)
        if r is not None:
            rad[m] = np.asarray(r, np.float64).reshape(3)
        if L['type'] != 'area':
            continue
        x, y, _ = [np.asarray(q.detach().cpu().numpy(), np.float64) for q in lights4.frame(L['direction'], L.get('xaxis'))]
        sz = L['size'] if hasattr(L['size'], '__len__') else (L['size'], L['size'])
        q = C[m] - np.asarray(L['location'], np.float64)
        u, v = q @ x / (0.5 * float(sz[0])), q @ y / (0.5 * float(sz[1]))
        on[m] = (u ** 2 + v ** 2 <= 1) if L.get('shape', 'rect') == 'disk' else ((np.abs(u) <= 1) & (np.abs(v) <= 1))
    return on, rad


def sky_picture(S, radiance):
    """what the photos show where they meet no surface, as a picture over the directions (the export shows it to the
    cameras; the world's light in the room is the fit's, one radiance for every direction, exactly as for
    face_picture). The picture: equirectangular as Blender reads it (u = 1/2 - atan2(y, x) / 2 pi, v = 1/2 +
    elevation / pi), its cells one photo pixel wide at the image centre (1 / focal length). Every pixel whose ray
    meets no surface, the eight around it included, gives its direction's cell its value (per channel, _pixel_value
    with the world's radiance); a cell takes the middle one by brightness; a cell no photo saw takes the nearest cell
    that one did. Returns {'image': (nv, nu, 3) float32 with row 0 at the bottom, 'pixels', 'seen': share of the cells
    some photo saw, 'median': of the values used}; None when no photo sees past the scene. No threshold, nothing
    fitted."""
    W, H, f = int(S.W), int(S.H), float(S.f)
    nu, nv = int(math.ceil(2 * math.pi * f)), int(math.ceil(math.pi * f))
    Rl = np.asarray(radiance, np.float64).reshape(3)
    jj0, ii0 = np.mgrid[0:H, 0:W]
    cells_, vals_ = [], []
    for k in range(len(S.vnames)):
        e = np.pad(np.asarray(S.z['fid'][k]) < 0, 1, mode='edge')
        free = np.ones((H, W), bool)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                free &= e[dy:dy + H, dx:dx + W]
        if not free.any():
            continue
        py, px = jj0[free], ii0[free]
        M = np.asarray(S.c2w[k], np.float64)
        d = np.stack([(px + 0.5 - W / 2) / f, -(py + 0.5 - H / 2) / f, -np.ones(len(px))], 1) @ M[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        u = 0.5 - np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi)
        v = 0.5 + np.arcsin(np.clip(d[:, 2], -1, 1)) / math.pi
        c = np.minimum((v * nv).astype(np.int64), nv - 1) * nu + np.minimum((u * nu).astype(np.int64), nu - 1)
        cells_.append(c); vals_.append(_pixel_value(S, k, py, px, Rl))
    if not cells_:
        return None
    c = np.concatenate(cells_); x = np.concatenate(vals_)
    o = np.lexsort((x @ np.array([0.2126, 0.7152, 0.0722]), c)); c, x = c[o], x[o]
    uc, first, cnt = np.unique(c, return_index=True, return_counts=True)
    img = np.zeros((nv * nu, 3)); seen = np.zeros(nv * nu, bool)
    img[uc] = x[first + (cnt - 1) // 2]; seen[uc] = True
    from scipy import ndimage
    s3 = np.tile(seen.reshape(nv, nu), (1, 3))                # three turns side by side: nearest across the seam too
    j = ndimage.distance_transform_edt(~s3, return_distances=False, return_indices=True)[:, :, nu:2 * nu]
    img = img.reshape(nv, nu, 3)[j[0], j[1] % nu]
    return {'image': img.astype(np.float32), 'pixels': int(len(c)), 'seen': float(seen.mean()), 'median': np.round(np.median(x, 0), 4).tolist()}
