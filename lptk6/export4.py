"""lptk4 export (STEP15 section 6): a Blender scene from a session: the geometry with the last bake's per-texel albedo
on an atlas (every triangle with a fitted texel at the bake's own grid, two triangles to a rectangle; STEP21 A1), the
gloss parameters of every glossy / metal group, clear glass, translucent groups (alpha from the straight-through
share), the lights and the world. Strengths are in photo units (exposure 0).
STEP19: faces with no fitted texel take the values of the nearest fitted texel of their part / object (not constants);
translucent sheets keep a + tau_s + tau_d <= 1 on every face and have no highlight layer.
STEP20 E: export_state writes the fitted material model exactly: a mix by metallic of the dielectric layer (albedo
atlas) and the metal layer (metal colour atlas, same layout); the roughness is the fit's estimate, not clamped.
Except: an albedo above 1 is clipped to 1 on the atlas (a reflectance); what that removes is reported.
STEP21 A3: the objects with faces seen only through a translucent sheet (a window frame behind a curtain) take the
albedo of every face with no fitted texel from their observed faces by a face-level borrowing (borrow_faces), not
from the part median."""
import os, sys, json, math, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = (os.environ.get('LP_BLENDER') or __import__('shutil').which('blender')
           or r'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')      # the Blender program: set LP_BLENDER


def _pack(w, h, width):
    """shelf packing of rectangles (w, h) in rows of the given width, tallest first: (x, y) per rectangle, height used"""
    order = np.lexsort((-w, -h))
    xy = np.zeros((len(w), 2), np.int64)
    x = y = rh = 0
    for i in order:
        a, b = int(w[i]), int(h[i])
        if x + a > width:
            y += rh; x = 0; rh = 0
        xy[i] = (x, y); x += a; rh = max(rh, b)
    return xy, y + rh


def atlas_layout(S, ids):
    """the atlas layout of texel ids (S's grid, core4.Scene4._texels): a face with a texel gets a rectangle of its own
    nu x nv cells, a face with none one cell (its one fill value); every rectangle has a ring of one more cell around
    it that repeats its outermost cells, so that a renderer that interpolates between cells never reads another
    face's. The face's grid coordinates (x, y) of core4.grid_frame map to the atlas position (x0 + 1 + x wu,
    y0 + 1 + y wv), columns and rows from the top-left corner. The layout depends only on the ids, so the atlases of
    all per-texel values of an export share it.
    (Until 2026-12-01 a face's cells were its n x n barycentric ones, two faces to a rectangle, read with the nearest
    cell: STEP21 A1.)"""
    nF = len(S.F)
    fo = np.searchsorted(S.tex_off, ids, side='right') - 1
    cnt = np.bincount(fo, None, nF)
    wu = np.where(cnt > 0, S.tex_nu, 1).astype(np.int64); wv = np.where(cnt > 0, S.tex_nv, 1).astype(np.int64)
    pw, ph = wu + 2, wv + 2
    width = int(min(16384, max(1024, 2 ** math.ceil(math.log2(math.sqrt(float((pw * ph).sum()) * 1.15))))))
    width = max(width, int(2 ** math.ceil(math.log2(max(int(pw.max()), 1)))))
    xy, height = _pack(pw, ph, width)
    return {'fo': fo, 'cnt': cnt, 'wu': wu, 'wv': wv, 'width': width, 'xy': xy, 'height': height}


def cell_sources(S, L, ids, block=4_000_000):
    """for every atlas cell of the faces with a texel, the ring included, the texel (index into ids) whose value it
    shows: its own, where it holds one; else the nearest texel of its face, by the distance on the face between the
    cells' middles (the same rule as the model's reading of a cell no pixel landed on: the nearest observed texel,
    core4._near_levels); a ring cell: that of the cell it repeats. Returns (flat atlas pixel, index into ids, whether
    the cell holds that texel itself), int64 / int32 / bool. block: cells per query (memory)."""
    from scipy.spatial import cKDTree
    fo, cnt, wu, wv, xy, width = L['fo'], L['cnt'], L['wu'], L['wv'], L['xy'], int(L['width'])
    loc = ids - S.tex_off[fo]
    ti, tj = loc // S.tex_nv[fo], loc % S.tex_nv[fo]
    su, sv = S.tex_e / S.tex_nu, S.tex_h / S.tex_nv                           # a cell's sides (m), per face
    far = 4.0 * float(S.tex_e.max()) + 1.0                                    # faces apart by more than any face's size
    tree = cKDTree(np.c_[(ti + 0.5) * su[fo], (tj + 0.5) * sv[fo], fo * far])
    faces = np.nonzero(cnt > 0)[0]
    ncell = (wu[faces] + 2) * (wv[faces] + 2)
    start = np.concatenate([[0], np.cumsum(ncell)])
    px = np.zeros(int(start[-1]), np.int64); src = np.zeros(int(start[-1]), np.int32)
    own = np.zeros(int(start[-1]), bool)              # the cell shown holds a texel itself (a ring cell: the cell it repeats does)
    a = 0
    while a < len(faces):
        b = min(int(np.searchsorted(start, start[a] + block, side='right')), len(faces))
        b = max(b, a + 1)
        f = np.repeat(faces[a:b], ncell[a:b])
        k = np.arange(int(start[b] - start[a])) - np.repeat(start[a:b] - start[a], ncell[a:b])     # the cell's number in its rectangle
        pw = wu[f] + 2
        ci, cj = k % pw, k // pw                                              # column and row in the rectangle, ring included
        i = np.clip(ci - 1, 0, wu[f] - 1); j = np.clip(cj - 1, 0, wv[f] - 1)  # the cell it shows
        dq, q = tree.query(np.c_[(i + 0.5) * su[f], (j + 0.5) * sv[f], f * far], workers=-1)
        px[start[a]:start[b]] = (xy[f, 1] + cj) * width + xy[f, 0] + ci
        src[start[a]:start[b]] = q
        own[start[a]:start[b]] = (ti[q] == i) & (tj[q] == j)
        a = b
    return px, src, own


def atlas(S, ids, values, work, name='albedo_atlas.png', fill=(0.5, 0.5, 0.5), layout=None, sources=None, own_only=False):
    """an atlas of per-texel values (texel ids of S's grid) in the layout of atlas_layout. A cell without a texel on a
    face that has some shows the nearest texel of its face (cell_sources). fill: the value of the faces with no texel
    at all: one for all, or one per face of S (STEP19: unseen_sources). layout / sources: atlas_layout(S, ids) and
    cell_sources(S, layout, ids), if the caller has them."""
    import cv2
    L = atlas_layout(S, ids) if layout is None else layout
    px, src, own = cell_sources(S, L, ids) if sources is None else sources
    if own_only:      # what was measured at a texel and says nothing about the cells beside it (the lamps' photo picture)
        px, src = px[own], src[own]
    cnt, width, height, xy = L['cnt'], int(L['width']), int(L['height']), L['xy']
    fill = np.asarray(fill, np.float32)
    img = np.zeros((height, width, 3), np.float32) + (fill if fill.ndim == 1 else 0)
    flat = img.reshape(-1, 3)
    if fill.ndim == 2:                                   # a face with no texel: its 3 x 3 block (one cell and its ring)
        f0 = np.nonzero(cnt == 0)[0]
        v0 = np.clip(fill[f0], 0, 1)
        for dy in range(3):
            for dx in range(3):
                flat[(xy[f0, 1] + dy) * width + xy[f0, 0] + dx] = v0
    values = np.clip(np.asarray(values, np.float32), 0, 1)
    for c_ in range(3):
        flat[px, c_] = values[src, c_]
    p = os.path.join(work, name)
    cv2.imwrite(p, (np.clip(img[..., ::-1], 0, 1) * 65535 + 0.5).astype(np.uint16))
    cells = os.path.join(work, 'atlas_cells.npz')
    ar = np.arange(len(S.F)); pm = S.tex_perm.astype(np.int64)
    gx = np.zeros((len(S.F), 3)); gy = np.zeros((len(S.F), 3))          # grid coordinates of every face's three vertices
    gx[ar, pm[:, 1]] = 1.0; gx[ar, pm[:, 2]] = S.tex_kappa; gy[ar, pm[:, 2]] = 1.0
    np.savez(cells, xy=xy, wu=L['wu'], wv=L['wv'], gx=gx.astype(np.float32), gy=gy.astype(np.float32), width=width, height=height)
    return {'mesh': os.path.join(S.dir, 'mesh.npz'), 'cells': cells, 'image': p}


def unseen_sources(S, rows, workers=-1):
    """STEP19 A: for every face with no texel in rows (no photo saw it, or it was not fitted), the row whose values it
    takes: the nearest one (texel centre to face centroid) of the same connected part, else of the same object. This is
    the borrowing the measured light already does (nearest observed texel of the same surface), not a new rule.
    Returns src (per face, the index into rows, -1 where there is none) and how (per face: 0 has texels of its own,
    1 from its part, 2 from its object, 3 none: the caller takes the scene median).
    workers: the threads of the nearest-neighbour query (-1: all; the answer does not depend on it. With one thread the
    query was 240 s of a 325 s export on the apartment once its window panes were out and the far backdrop's faces had
    to look for donors)."""
    from scipy.spatial import cKDTree
    rows = np.asarray(rows)
    nF = len(S.F)
    how = np.full(nF, 3, np.int8); src = np.full(nF, -1, np.int64)
    how[S.fo[rows]] = 0
    if not len(rows) or not (how == 3).any():
        return src, how
    ct = S.texel_centres(rows)
    # the group label as a 4th coordinate, spaced by more than the scene's size: a neighbour closer than half the
    # spacing is always of the same group (every spacing above twice the scene size gives the same answer)
    far = 4.0 * float(np.linalg.norm(S.V.max(0) - S.V.min(0))) + 1.0
    for code, lab_r, lab_f in ((1, S.part_row[rows], S.part_f), (2, S.obj[S.fo[rows]], S.obj)):
        todo = np.nonzero(how == 3)[0]
        if not len(todo):
            break
        need = np.zeros(int(max(lab_r.max(), lab_f.max())) + 1, bool); need[lab_f[todo]] = True
        don = np.nonzero(need[lab_r])[0]           # only the donors of groups that have faces to fill
        if not len(don):
            continue
        tree = cKDTree(np.c_[ct[don], lab_r[don] * far])
        d, i = tree.query(np.c_[S.V[S.F[todo]].mean(1), lab_f[todo] * far], distance_upper_bound=far / 2, workers=workers)
        ok = np.isfinite(d)
        src[todo[ok]] = don[i[ok]]; how[todo[ok]] = code
    return src, how


Q75 = 0.6744897501960817          # median of |z| for a standard normal z (a property of the normal, not a setting)


def _huber_w(u):
    """the toolkit's Huber weights (as core4._fused, trans4.fit_sheet: 1.345, 95% efficiency at the normal)"""
    au = np.abs(u)
    return np.where(au <= 1.345, 1.0, 1.345 / np.maximum(au, 1e-300))


def _wmedian(y, w):
    s = np.argsort(y, kind='stable'); cw = np.cumsum(w[s])
    return float(y[s][min(np.searchsorted(cw, 0.5 * cw[-1]), len(y) - 1)])


def _extra_var(r, v, d=None):
    """the variance beyond the stated noise v of the values r (per unit d, if d is given), robustly: s2 >= 0 with
    median(|r| / sqrt(v + s2 d)) = Q75; at least its own standard error, sqrt(2 / n) median(v / d) (below that the
    data cannot tell it from 0)"""
    d = np.ones_like(r) if d is None else d
    f = lambda s2: np.median(np.abs(r) / np.sqrt(v + s2 * d))
    s2 = 0.0
    if f(0.0) > Q75:
        lo, hi = 0.0, float(np.median(r ** 2 / d)) / Q75 ** 2 + 1e-300
        while f(hi) > Q75:
            hi *= 4
        while hi - lo > 1e-9 * hi:                   # bisection to the float resolution that matters
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > Q75 else (lo, mid)
        s2 = 0.5 * (lo + hi)
    return max(s2, math.sqrt(2.0 / len(r)) * float(np.median(v / d)))


def _face_edges(S, faces):
    """pairs (a, b) of faces (indices into faces) that share an edge, the vertices taken by position (a mesh exported
    in pieces shares the pieces' edges), and their centroid distances"""
    Fv = S.F[faces]
    uv = np.unique(Fv)
    _, wid = np.unique(S.V[uv], axis=0, return_inverse=True)
    wmap = np.full(len(S.V), -1, np.int64); wmap[uv] = wid.ravel()
    Fw = wmap[Fv]
    e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [0, 2]]]), 1)
    fe = np.tile(np.arange(len(faces)), 3)
    key = e[:, 0] * (int(wid.max()) + 2) + e[:, 1]
    o = np.argsort(key, kind='stable'); k = key[o]; fe = fe[o]
    same = k[1:] == k[:-1]
    a, b = fe[:-1][same], fe[1:][same]
    keep = a != b
    a, b = a[keep], b[keep]
    C = S.V[Fv].mean(1)
    return a, b, np.linalg.norm(C[a] - C[b], axis=1)


def borrow_faces(S, faces, y, v):
    """STEP21 A3: the albedo of all faces of one object from those with an observation: y (k,3) per face (nan where
    none), v (k,3) its variance. A GMRF on the object's faces:
    - each face is the object's level mu plus a deviation with variance s2 (between faces), and neighbouring faces
      (sharing an edge) differ with variance t2 x their distance (as albedo4's first-order prior);
    - mu, s2 and t2 are measured on the observations, robustly (the stated variances leave out errors that are shared
      by many faces, e.g. a wrong irradiance on the faces next to a light): mu the weighted median, s2 and t2 from the
      median of the observations' and the neighbour pairs' standardised differences (_extra_var);
    - each observation enters with its own variance and the Huber weight of its distance from mu;
    - the values: one sparse solve per channel. A face far from every observation gets mu; an observation with a huge
      variance (undetermined) has no weight.
    Returns x (k,3) and a report, or (None, report) when no face has an observation."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    with np.errstate(over='ignore', invalid='ignore'):
        obs = np.isfinite(y).all(1) & np.isfinite(v).all(1) & (v > 0).all(1)
    rep = {'faces': int(len(faces)), 'observed': int(obs.sum())}
    if not obs.any():
        return None, rep
    io = np.nonzero(obs)[0]
    yo, vo = y[io].mean(1), v[io].mean(1)                # the level and spreads from the mean of the channels
    mu = _wmedian(yo, 1 / np.sqrt(vo))
    for _ in range(len(yo)):                             # until mu moves less than a thousandth of its own error
        s2 = _extra_var(yo - mu, vo)
        mu_new = _wmedian(yo, 1 / np.sqrt(vo + s2))
        done = abs(mu_new - mu) <= 1e-3 * math.sqrt(0.5 * math.pi / (1 / (vo + s2)).sum())
        mu = mu_new
        if done:
            break
    h = _huber_w((yo - mu) / np.sqrt(vo + s2))
    muc = np.array([_wmedian(y[io, c], 1 / np.sqrt(v[io, c] + s2)) for c in range(3)])
    a, b, d = _face_edges(S, faces)
    d = np.maximum(d, 1e-12)
    both = obs[a] & obs[b]
    t2 = _extra_var(y[a[both]].mean(1) - y[b[both]].mean(1), v[a[both]].mean(1) + v[b[both]].mean(1), d[both]) if both.any() else np.inf
    k = len(faces)
    wl = 1.0 / (t2 * d) if np.isfinite(t2) else np.zeros(len(a))     # no observed pair: the faces borrow only from mu
    A0 = coo_matrix((np.r_[-wl, -wl, wl, wl], (np.r_[a, b, a, b], np.r_[b, a, a, b])), shape=(k, k)).tocsr()
    x = np.zeros((k, 3))
    for c in range(3):
        prec = np.zeros(k); prec[io] = h / v[io, c]
        rhs = muc[c] / s2 + prec * np.nan_to_num(y[:, c])
        x[:, c] = spsolve((A0 + diags(1.0 / s2 + prec)).tocsc(), rhs)
    rep.update(mu=np.round(muc, 4).tolist(), between_sd=round(float(math.sqrt(s2)), 4),
               neighbour_var_per_m=float(t2) if np.isfinite(t2) else None, observed_pairs=int(both.sum()), edges=int(len(a)),
               downweighted_share=round(float((h < 1).mean()), 3))
    return x, rep


def seen_through_fill(S, mat, rows, alb, how, skip_objs=(), lamp=None, var=None):
    """STEP21 A3: per face, the albedo of the faces with no fitted texel (how > 0) of every object that the cameras saw
    through a translucent sheet (mat['translucent'][sheet]['seen_through']: faces, albedo, rel_sd (or albedo_sd), views;
    trans4._seen_through via bake4), from that object's observed faces (borrow_faces):
    - a face seen through a sheet: its seen-through albedo with its variance (albedo_sd^2 if given: the absolute error,
      sd of the radiance / the irradiance on the seen side; else (rel_sd x albedo)^2, where a channel whose radiance
      was 0 has no scale and no weight); seen through two sheets: the two by inverse variance;
    - a face with fitted texels: the mean of its texels (as the atlas paints them, at most 1) with the photo noise of
      the mean (var: per-texel variance; default: albedo^2 x the fused photo's log variance S.fvar).
    Replaces the part median (STEP19 export), which gave the bedroom's window frames 0.094 median / 0.80 90th
    percentile (GT 0.028): most frame parts had no fitted texel, so they took the scene median or a median that counted
    the undetermined faces. skip_objs: the sheets themselves (their faces keep the sheet's own fit).
    Returns (faces, values (n,3) unclipped, report per object)."""
    trs = mat.get('translucent') or {}
    nF = len(S.F)
    sw = np.zeros((nF, 3)); swy = np.zeros((nF, 3)); seen = np.zeros(nF, bool)
    for tn, tv in trs.items():
        stv = tv.get('seen_through') if isinstance(tv, dict) else None
        if not stv:
            continue
        fs = np.asarray(stv['faces'], np.int64)
        if not len(fs):
            continue
        al = np.asarray(stv['albedo'], float).reshape(-1, 3)
        with np.errstate(over='ignore', invalid='ignore'):
            if stv.get('albedo_sd') is not None:
                sd = np.asarray(stv['albedo_sd'], float).reshape(-1, 3)
            else:
                sd = np.asarray(stv['rel_sd'], float)[:, None] * al
                sd = np.where(al > 0, sd, np.inf)        # radiance 0: rel_sd = sd / 1e-9 carries no scale
            w = 1 / sd ** 2
        keep = (how[fs] > 0) & ~np.isin(S.obj[fs], list(skip_objs))
        fs, al, w = fs[keep], al[keep], w[keep]
        seen[fs] = True
        w = np.where(np.isfinite(w) & np.isfinite(al), w, 0)
        np.add.at(sw, fs, w); np.add.at(swy, fs, w * np.nan_to_num(al))
    # lptk6: a region is not one surface (the default region holds most of the room), so there is no borrowing between
    # its faces (STEP21 A3 borrowed within one GT object): a face seen through a sheet takes its own seen-through
    # albedo (two sheets: by inverse variance); every other face with no fitted texel keeps its region's median, as
    # the model's face fill (adjust4.Model.face_fill) does
    with np.errstate(divide='ignore', invalid='ignore'):
        yst = np.where(sw > 0, swy / sw, np.nan)
    ok = seen & np.isfinite(yst).all(1)
    faces = np.nonzero(ok)[0]
    rep = {}
    for o in np.unique(S.obj[seen]):
        f_o = seen & (S.obj == o)
        rep[S.names[o]] = {'seen_through': int(f_o.sum()), 'filled': int((f_o & ok).sum()),
                           'filled_median': np.round(np.median(np.clip(yst[f_o & ok], 0, 1), 0), 4).tolist() if (f_o & ok).any() else None}
    return faces, yst[faces], rep


def export(session, out_blend):
    s = session; S = s.S
    if s.last_bake is None:
        return {'note': 'bake first (bake(all=True) for the whole scene)'}
    b = s.last_bake
    alb = np.where(np.isfinite(b['albedo']), b['albedo'], 0.5)
    met = b['class'] == 'metal'
    alb[met] = np.nan_to_num(b['base'][met], nan=0.5)            # metals: their base colour on the atlas
    spec = {'atlas': atlas(S, S.tex_id[b['rows']], alb, s.work), 'regions': {}, 'lights': [], 'world': None, 'materials': {},
            'glass': list(s.state['glass']), 'translucent': []}
    for L in s.M.lights:
        d = {k: v for k, v in L.items() if not k.startswith('_')}
        d['rgb'] = list(np.asarray(L['x'], float)); spec['lights'].append(d)
    if np.max(s.M.world) > 0:
        spec['world'] = list(np.asarray(s.M.world, float))
    for n, g in s.state['groups'].items():
        if g['kind'] in ('dielectric', 'metal'):
            p = s.state['gloss'].get(n, {'roughness': 0.5, 'F0': 0.04})
            M = {'type': g['kind'], 'roughness': p['roughness'], 'F0': p.get('F0', 0.04), 'objects': g['objects']}
            if g['kind'] == 'metal':
                M['F0_rgb'] = list(p.get('colour') or [0.8, 0.8, 0.8])
            spec['materials'][n] = M
        elif g['kind'] == 'translucent' and n in b.get('translucent', {}):
            t = b['translucent'][n]
            spec['translucent'].append({'name': n, 'objects': g['objects'], 'a': t['a'], 'tau_s': float(np.mean(t['tau_s']))})
    sj = os.path.join(s.work, 'export_spec.json'); json.dump(spec, open(sj, 'w'), indent=1, default=float)
    r = subprocess.run([BLENDER, '-b', os.path.join(S.sd, 'scene.blend'), '--python', os.path.join(HERE, 'export_blend4.py'),
                        '--', sj, out_blend], capture_output=True, text=True)
    ok = os.path.exists(out_blend)
    print('export ->', out_blend, 'ok' if ok else 'FAILED', [l for l in r.stdout.splitlines() if 'saved' in l or 'Error' in l][:3],
          r.stderr[-500:] if not ok else '')
    return {'path': out_blend, 'ok': ok}


def _guard(a, top):
    """a clipped to at most top; (clipped a, number of texels changed, median and max change over those)"""
    b = np.minimum(a, top)
    d = (a - b).max(1) if len(a) else np.zeros(0)
    ch = d > 0
    return b, int(ch.sum()), (float(np.median(d[ch])) if ch.any() else 0.0), (float(d.max()) if ch.any() else 0.0)


FACE_MODE = os.environ.get('EXPORT_FACE', 'through')    # what the cameras see at an area light's face: 'through' it (the real
                                                        # surfaces behind), '1' the photos' picture laid on it, '0' its fitted radiance


def export_state(S, state, mat, work, out_blend, glass_hidden=True, translucent_emit=False, emitter_rows=None, excess_emit=False,
                 face_pictures=None, emitter_E=None, glass_seen=()):
    """STEP17: a Blender scene from a session state (lights, world, clear / translucent marks) and its full-scene
    material fit mat (session4.Session4.mat, or materials.npz + materials.json): the geometry with atlases in one
    layout, the diffuse albedo, the metal colour and the highlight parameters (metallic, roughness, the dielectric
    F0 / 0.16). STEP20 E: the material is the fitted model exactly: a mix by metallic of a dielectric Principled (base
    colour = the albedo, IOR from F0, F0 = 0: IOR 1, no highlight layer) and a metal Principled (metallic 1, base colour
    = the metal colour), both with the texel's roughness. (Before, one Principled had one base colour for both layers:
    the metal colour where metallic > 0.5, else the albedo, so a partial metal had the wrong colour in one layer.)
    The roughness is the fit's estimate as it is, also where the fit says it is below the photos' resolution (there
    only an upper bound is known); nothing here clamps it. Not exact where the fit's albedo is above 1: the atlas holds
    a reflectance, at most 1, so there the export is darker than the fit; the texels and the share of the fitted
    diffuse light this removes are reported per object (summary 'albedo_clipped_by_object').
    Clear objects are hidden from every ray (as in the model); translucent objects are thin sheets: their reflectance
    (the albedo atlas) + straight through (tau_s, Transparent BSDF) + diffusely through (tau_d, Translucent BSDF), so
    the lights behind them (STEP18) light the room through them.
    STEP19: a face with no fitted texel (no photo saw it) takes all its values from the nearest fitted texel of its
    connected part, else of its object, else the scene median (unseen_sources); the texels the agent marked as a lamp
    (no material fit) take the median of their region's fitted texels, black only where it has none; as sources for
    the faces no photo saw they are black. A translucent sheet has no highlight layer
    (the thin-sheet model has no highlight term: F0 = 0, metallic 0 on all its faces), its tau_s and tau_d are scaled
    down by one factor where their sum is above 1, and every face keeps a + tau_s + tau_d <= 1: the bake solves a inside
    that budget; the clip here is only a guard against energy above 1, and what it changes is printed.
    STEP21: the atlas holds every face with a fitted texel at the bake's own grid (A1, atlas_layout); the faces with no
    fitted texel of an object that the cameras saw through a sheet take an albedo borrowed between the object's faces
    from its observed ones, each with its measured variance (A3, seen_through_fill), not the part median.
    translucent_emit: instead, translucent objects are opaque and send into the room what the model takes from them:
    their photo minus their own reflection (reflectance x E / pi), as emission (the model's own accounting: a ray from
    the room that meets a curtain reads its photo, which already holds the light coming through it; the light behind
    it may be a lamp no photo saw).
    excess_emit (STEP26 section 44): a fitted texel whose albedo is above 1 sends more light than a white surface could
    under the model's light: it shines itself, or a light that shines on it is missing. The model's irradiance holds
    that light (it reads the texel's photo), the atlas cannot (a reflectance is at most 1), and the export dropped it:
    the exported scene was darker than the model by it (kitchen 12%, hz_demo2 two thirds of its light). Now the part
    above 1, (1 - metallic) x (albedo - 1) x E, is sent as emission, so the exported scene holds what the model
    holds; under a new light it is switched off like every light and the surface is the white one of the atlas.
    Tested and NOT the default (section 44 part 8; kitchen, one bake exported both ways): the new light is unchanged
    (the emission is off there), under the original light the image goes from 3% too dark to 6% too bright, and the
    light arriving at seven probe points from 1.01 x the true one to 1.08 x. Without the emission the walls of the
    exported scene are already as bright as the model reads them: where a white wall's albedo comes out above 1, it is
    mostly the model's light that is locally too low (the renderer's is not), and the clip at 1 is right there. In a
    nearly white room every percent of added light is multiplied by the room. Kept as an option."""
    rows = np.asarray(mat['rows'])
    refl = np.asarray(mat['albedo'], np.float64)                     # the diffuse albedo (a translucent sheet's reflectance)
    par = np.stack([np.asarray(mat['metallic'], float), np.asarray(mat['roughness'], float), np.asarray(mat['F0'], float) / 0.16], 1)
    alb = refl.copy()
    mcol = np.asarray(mat['metal_colour'], float).copy() if 'metal_colour' in mat else np.zeros_like(refl)
    Er = np.asarray(mat['E'], float) if 'E' in mat else None
    # a texel with no finite fit counts as not fitted; a layer with weight 0 (albedo at metallic 1, metal colour at
    # metallic 0) does not need a value
    m_ = par[:, 0]
    fit = (np.isfinite(par).all(1) & (np.isfinite(alb).all(1) | (m_ >= 1)) & (np.isfinite(mcol).all(1) | (m_ <= 0)))
    alb = np.nan_to_num(alb, nan=0.0, posinf=0.0, neginf=0.0); mcol = np.nan_to_num(mcol, nan=0.0, posinf=0.0, neginf=0.0)
    if not fit.all():
        rows, refl, par, alb, mcol = rows[fit], refl[fit], par[fit], alb[fit], mcol[fit]
        Er = None if Er is None else Er[fit]
    trans, tobj, guard = [], {}, {}
    emit = np.zeros((len(rows), 3), np.float32)
    orow = S.obj[S.fo[rows]]
    for name, t in (mat.get('translucent') or {}).items():
        if 'tau_s' not in t or name not in S.names:
            continue
        oi = S.names.index(name)
        r_ = np.nonzero(orow == oi)[0]
        alb[r_] = refl[r_]; par[r_, 0] = 0; par[r_, 2] = 0           # a thin sheet: no highlight layer, no metal
        mcol[r_] = 0
        if translucent_emit:
            ph = np.where(S.cens[rows[r_]][:, None], S.cbound[rows[r_]], S.fL[rows[r_]])
            alb[r_] = np.minimum(alb[r_], 1.0)          # a reflectance is at most 1 (a fit with no light behind can say more)
            emit[r_] = np.maximum(ph - alb[r_] * Er[r_], 0)
            tobj[oi] = np.ones(3)
            continue
        # STEP18: a thin sheet: reflection (the atlas) + straight through (Transparent) + diffusely through (Translucent),
        # with energy conserved (a + tau_s + tau_d <= 1 per channel): with more, light gains energy at every pass and a
        # closed sheet (a lamp glass) or two sheets facing each other make it run away in a renderer with many bounces
        ts = np.clip(np.asarray(t['tau_s'], float), 0, None); td = np.clip(np.asarray(t.get('tau_d', [0, 0, 0]), float), 0, None)
        tot = ts + td
        k = np.where(tot > 1, 1 / np.maximum(tot, 1e-9), 1.0)       # both scaled by one factor, never a alone
        ts, td = ts * k, td * k
        top = np.maximum(1 - ts - td, 0)
        alb[r_], n_, med_, max_ = _guard(np.maximum(alb[r_], 0), top[None])
        guard[name] = {'texels': int(len(r_)), 'changed': n_, 'median_change': med_, 'max_change': max_, 'budget': top.tolist(),
                       'tau_scaled_by': k.tolist()}
        tobj[oi] = top
        trans.append({'name': name, 'objects': [name], 'tau_s': list(ts), 'tau_d': list(td)})
    nfit = len(rows)
    # STEP20 E review: the atlas holds a reflectance, at most 1; where the fit's albedo is above 1 (its diffuse value
    # needs more light than its irradiance E gives) the atlas clips it and the export renders darker than the fit.
    # Measured (bedroom, STEP19 run): on partial metals, where albedo = diffuse / ((1 - m) E), the clip removes 30-70%
    # of the fitted diffuse light (geo_052, geo_051, geo_060). Not silent: per object, the texels and the share of the
    # fitted diffuse light (1 - metallic) x albedo x E that the clip removes.
    wd = (1 - par[:, 0])[:, None] * (np.maximum(Er, 0) if Er is not None else 1.0)
    lost_o = np.bincount(orow, (wd * np.maximum(alb - 1, 0)).sum(1), len(S.names))
    all_o = np.bincount(orow, (wd * np.maximum(alb, 0)).sum(1), len(S.names))
    nov_o = np.bincount(orow, (alb > 1).any(1), len(S.names)).astype(np.int64)
    clip_by = {S.names[o]: {'texels': int(nov_o[o]), 'diffuse_light_removed': round(float(lost_o[o] / max(all_o[o], 1e-12)), 4)}
               for o in np.argsort(-lost_o) if nov_o[o] > 0}
    clip_rep = {'albedo_clipped_texels': int(nov_o.sum()),
                'albedo_clipped_light_share': float(lost_o.sum() / max(all_o.sum(), 1e-12)), 'albedo_clipped_by_object': clip_by,
                'excess_sent_as_emission': bool(excess_emit and Er is not None)}
    if clip_by:
        top = list(clip_by.items())[:6]          # display only: the objects that lose the most light
        print('export: %d fitted texels have albedo > 1, clipped to 1 on the atlas (%.1f%% of the fitted diffuse light%s; %s); most light '
              'above white: %s' % (clip_rep['albedo_clipped_texels'], 100 * clip_rep['albedo_clipped_light_share'],
                               '' if Er is not None else ', weighted by 1 - metallic only: no E in the fit',
                               'sent as emission, off under a new light' if clip_rep['excess_sent_as_emission'] else 'dropped',
                               ', '.join('%s %d texels %.0f%%' % (k, v['texels'], 100 * v['diffuse_light_removed']) for k, v in top)))
    # the part above a white surface, as emission (added after the faces no photo saw took their values: they send none)
    ex = np.zeros((len(rows), 3), np.float32)
    if excess_emit and Er is not None:
        ex = np.nan_to_num(wd * np.maximum(alb - 1, 0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if tobj:
            ex[np.isin(orow, list(tobj.keys()))] = 0                 # a sheet's reflectance is held by its own budget
    clip_rep['excess_emission_power_share'] = float(ex.sum() / max((wd * np.maximum(alb, 0)).sum(), 1e-12))
    med_alb, med_par = np.median(alb, 0), np.median(par, 0)          # the scene median over the fitted texels
    med_mcol = np.median(mcol, 0)
    # the texels marked as a lamp itself have no material fit (the explicit light carries their light); added with
    # albedo 0 here, and given their region's median material below (2026-11-30)
    if emitter_rows is not None and len(emitter_rows):
        er = np.setdiff1d(np.asarray(emitter_rows), rows)
        rows = np.concatenate([rows, er]); alb = np.concatenate([alb, np.zeros((len(er), 3))])
        emit = np.concatenate([emit, np.zeros((len(er), 3), np.float32)])
        ex = np.concatenate([ex, np.zeros((len(er), 3), np.float32)])
        par = np.concatenate([par, np.tile([0.0, 1.0, 0.0], (len(er), 1))])
        mcol = np.concatenate([mcol, np.zeros((len(er), 3))])
    o_ = np.argsort(rows, kind='stable'); rows, alb, emit, par, mcol = rows[o_], alb[o_], emit[o_], par[o_], mcol[o_]
    ex = ex[o_]
    # faces with no fitted texel: the median of the fitted texels of the same part / object, else the scene median
    src, how = unseen_sources(S, rows)
    # STEP19 review: the value of a face no photo saw is the MEDIAN of the fitted texels of its part (else of its
    # object), as in the model's face fill (adjust4.Model.face_fill), not the nearest texel: the nearest ones are often
    # edge texels from the bright tail (carpet: 0.077 nearest vs 0.038 part median). Lamp texels count only where a
    # part has nothing else (the surface of a light).
    lamp_r = np.isin(rows, er) if (emitter_rows is not None and len(emitter_rows)) else np.zeros(len(rows), bool)
    vals = np.concatenate([alb, par, emit, mcol], 1)

    def gmed(lab, n_lab, lamps=True):
        out = np.full((n_lab, vals.shape[1]), np.nan)
        for use in ((~lamp_r, lamp_r) if lamps else (~lamp_r,)):   # fitted texels first; lamp texels only where a group has no other
            if not use.any():
                continue
            l_ = lab[use]; v_ = vals[use]
            o2 = np.argsort(l_, kind='stable'); l_, v_ = l_[o2], v_[o2]
            u_, st_ = np.unique(l_, return_index=True)
            u_ = u_[np.isnan(out[u_, 0])]
            if not len(u_):
                continue
            keep_ = np.isin(l_, u_); l_, v_ = l_[keep_], v_[keep_]
            u_, st_ = np.unique(l_, return_index=True)
            segs = np.split(v_, st_[1:])
            out[u_] = np.array([np.median(sg, 0) for sg in segs])
        return out
    pmed = gmed(S.part_row[rows], S.npart)
    # the lamp texels take the median of their region's fitted texels (pmed, component by component). They were black
    # (STEP18: as a GT emitter turned off), which assumed that the light's own face covers them. A mark holds the
    # whole clipped patches its box touches (lamps4.patch), so it also holds surfaces that a lamp lights until the
    # photos clip (the wood and the profiles around a cove light 6 cm wide): those showed as black patches. Where the
    # face does cover them nothing changes: the light's black sheet is in front of them. Black only where their region
    # has no fitted texel (pmed then holds the lamp texels' own zeros). Only their own cells change, and in their faces
    # the cells with no texel (the atlas fills them with the face's mean): vals, which the fills below read, keeps the
    # zeros, so the faces no photo saw that borrow from a face with only lamp texels are black as before.
    # What the cameras see there under the scene's own lights is what the photos show (2026-11-30): the mark says the
    # texel is the lamp, so the photos measured its radiance toward them directly, as for an area light's face
    # (lamps4.face_picture). It is sent to camera rays only, as what the photos show beyond the light its material
    # reflects (emitter_E: the model's irradiance / pi there), by an Emission node, which a relighting switches off.
    # Without it a lamp whose light has no face, or whose face does not cover it, was shown as a plain, unlit surface
    # (downlights made spots; a window's panes that its slightly tilted light left in front of its face). Under every
    # other ray and light a texel on its light's own face (lamps4.marked_lights) is black, as the face is. A texel that
    # every photo sees only through the face of an area light (lamps4.marked_value: not shown) is not the lamp but
    # what lies behind it (the fixture over a hanging tube): an ordinary surface with its region's median material.
    lamp_black = lamp_on = 0
    lamp_pic = np.zeros((len(rows), 3), np.float32)
    if lamp_r.any():
        import lamps4
        rl = S.part_row[rows[lamp_r]]
        v_ = pmed[rl]
        alb[lamp_r], par[lamp_r], mcol[lamp_r] = v_[:, 0:3], v_[:, 3:6], v_[:, 9:12]
        on_, rad_ = lamps4.marked_lights(S, state['lights'], rows[lamp_r])
        # FACE_MODE 'through' (2026-12-01): the cameras look through a light's face, so a view whose line passes the
        # face shows the texel like any other view (the photo has no face in it)
        val_, shown_ = lamps4.marked_value(S, rows[lamp_r], rad_, () if FACE_MODE == 'through' else state['lights'])
        on_ &= shown_
        i_on = np.nonzero(lamp_r)[0][on_]
        alb[i_on] = 0; par[i_on] = (0.0, 1.0, 0.0); mcol[i_on] = 0
        lamp_on = int(on_.sum())
        refl_ = 0.0
        if emitter_E is not None:
            k_ = np.searchsorted(np.asarray(emitter_rows), rows[lamp_r])          # emitter_rows is sorted
            refl_ = (1 - par[lamp_r, 0])[:, None] * np.clip(alb[lamp_r], 0, 1) * np.nan_to_num(np.asarray(emitter_E, float)[k_])
        lamp_pic[lamp_r] = np.maximum(val_ - refl_, 0)
        lamp_black = int((~np.isin(rl, np.unique(S.part_row[rows[~lamp_r]]))).sum())
        print('export: of %d texels marked as a lamp %d show the cameras their photo under the scene\'s own lights (the others lie '
              'behind a light\'s face in every photo); otherwise %d on their light\'s face are black, the rest take the median '
              'material of their region\'s fitted texels%s' % (lamp_r.sum(), shown_.sum(), lamp_on, '' if not lamp_black else '; %d of them stay black (no fitted texel in their region)' % lamp_black))
    # a texel that is not marked as a lamp but that every view sees only through the shining face of an area light (a
    # blind in front of which a light was put, the inside of a fixture, the bars of a window): in the model the face
    # is an opaque emitter, so the model's lights do not light it as the photos show it. The cameras look through the
    # face (export_blend4: the sheet behind a light is transparent to them) and see the texel with its own fitted
    # material plus, by the same Emission the marked texels use, what the photos show beyond what that material
    # reflects under the model's lights (its irradiance / pi from the fit). A flat picture of the photos on the face
    # (lamps4.face_picture, until 2026-12-01) cannot agree between views: what the photos show there lies at other
    # depths behind the face, and the lamps' and blinds' outlines came out torn.
    behind_n = 0
    if FACE_MODE == 'through' and len(rows):
        import lamps4
        thr_, radb_ = lamps4.through_faces(S, state['lights'])
        nall_ = np.bincount(S.obs_row, minlength=S.nobs); nthr_ = np.bincount(S.obs_row[thr_], minlength=S.nobs)
        beh_ = (nall_[rows] > 0) & (nthr_[rows] == nall_[rows]) & ~lamp_r
        if beh_.any():
            vb_, _ = lamps4.marked_value(S, rows[beh_], radb_[rows[beh_]])
            mr_ = np.asarray(mat['rows']); k_ = np.minimum(np.searchsorted(mr_, rows[beh_]), max(len(mr_) - 1, 0))
            has_ = (mr_[k_] == rows[beh_]) if len(mr_) else np.zeros(int(beh_.sum()), bool)
            Eb_ = np.where(has_[:, None], np.nan_to_num(np.asarray(mat['E'], float)[k_]), 0.0) if len(mr_) else 0.0
            lamp_pic[beh_] = np.maximum(vb_ - (1 - par[beh_, 0])[:, None] * np.clip(alb[beh_], 0, 1) * Eb_, 0)
            behind_n = int(beh_.sum())
        print('export: the cameras look through the area lights\' faces: %d texels that every view sees only through a face show them '
              'what the photos show beyond their own material\'s reflection' % behind_n)
    if os.environ.get('EXPORT_DEBUG') and FACE_MODE == 'through' and len(rows):      # a look at this block's numbers (tests)
        np.savez(os.path.join(work, 'export_debug.npz'), rows=rows, lamp_r=lamp_r, beh=beh_, lamp_pic=lamp_pic, alb=alb, par=par, nall=nall_, nthr=nthr_)
    omed = gmed(S.obj[S.fo[rows]], len(S.names))
    smed = np.concatenate([med_alb, med_par, np.zeros(3), med_mcol])
    fv = np.tile(smed, (len(S.F), 1))
    m1 = how == 1; fv[m1] = pmed[S.part_f[m1]]
    m2 = how == 2; fv[m2] = omed[S.obj[m2]]
    # lptk6: a face with no fitted texel takes the median of the nearest face along the mesh that has fitted texels
    # (core4.nearest_seen, as the model's face fill), else its region's median: a region is not one surface (bedroom
    # agent run: a rug outlined in part, its unobserved pile faces took the default region's 0.8)
    if hasattr(S, 'nearest_seen'):
        # As the model's face fill (adjust4.Model.face_fill): a face with only lamp texels gives nothing (they have no
        # fit; before, their zeros went to the unseen faces around them), nor does a sheet's face to a face that is
        # not part of the sheet (a sheet's reflectance is not the albedo of what lies behind it)
        fmed = gmed(S.fo[rows], len(S.F), lamps=False)
        near = S.nearest_seen()
        sheet_f = np.isin(S.obj, list(tobj.keys()))
        nb = (how > 0) & (near >= 0)
        nb[nb] = np.isfinite(fmed[near[nb], 0]) & ~(sheet_f[near[nb]] & ~sheet_f[nb])
        fv[nb] = fmed[near[nb]]
        how = np.where(nb, 5, how)                      # 5: from the nearest fitted face
    fv = np.where(np.isfinite(fv), fv, smed[None])
    falb, fpar, femit, fmcol = fv[:, 0:3], fv[:, 3:6], fv[:, 6:9].astype(np.float32), fv[:, 9:12]
    emit = emit + ex
    # STEP21 A3: the objects the cameras saw through a translucent sheet (trans4._seen_through): the albedo of all their
    # faces with no fitted texel from the object's observed faces (seen-through and fitted), each with its measured
    # variance, borrowed between neighbouring faces (seen_through_fill / borrow_faces); not the part median
    st_f, st_x, st_rep = seen_through_fill(S, mat, rows, alb, how, skip_objs=tobj.keys(), lamp=lamp_r)
    falb[st_f] = np.clip(st_x, 0, 1)
    for on_, r_ in st_rep.items():
        print('export: %s: %d faces with no fitted texel seen through a sheet, %d take their seen-through albedo (median %s)'
              % (on_, r_['seen_through'], r_['filled'], r_['filled_median']))
    for oi, top in tobj.items():                                     # filled faces of a sheet: the same budget, no highlight
        f_ = np.nonzero((S.obj == oi) & (how > 0))[0]
        fpar[f_, 0] = 0; fpar[f_, 2] = 0; fmcol[f_] = 0
        falb[f_], n_, med_, max_ = _guard(np.maximum(falb[f_], 0), top[None])
        if S.names[oi] in guard:
            guard[S.names[oi]].update(unseen_faces=int(len(f_)), unseen_changed=n_, unseen_max_change=max_)
    un = how > 0
    area = getattr(S, 'Af', np.ones(len(S.F)))
    how_ = how.copy(); how_[st_f] = 4                                 # 4: its own seen-through albedo
    by = [int((how_ == c).sum()) for c in (1, 2, 3, 4, 5)]
    med_objs = sorted({S.names[o] for o in np.unique(S.obj[how_ == 3])})
    summary = {'faces': int(len(S.F)), 'unseen_faces': int(un.sum()), 'unseen_area_share': float(area[un].sum() / max(area.sum(), 1e-12)),
               'from_part': by[0], 'from_object': by[1], 'scene_median': by[2], 'scene_median_objects': med_objs,
               'seen_through_borrowed_faces': by[3], 'from_nearest_face': by[4], 'fitted_texels': int(nfit), 'lamp_texels': int(len(rows) - nfit),
               'lamp_texels_black': lamp_black, 'lamp_texels_on_their_face': lamp_on}
    print('export: %d of %d faces have no fitted texel (%.0f%% of the area); their values: the nearest fitted face along the mesh %d, '
          'median of the region %d, scene median %d%s; their own seen-through albedo %d'
          % (un.sum(), len(S.F), 100 * summary['unseen_area_share'], by[4], by[0] + by[1], by[2],
             ' (objects %s)' % ', '.join(med_objs) if med_objs else '', by[3]))
    for n_, g in guard.items():
        print('export: translucent %s: budget 1 - tau_s - tau_d %s%s; the guard a <= budget changed %d of %d texels (median %.3f, max %.3f)%s'
              % (n_, np.round(g['budget'], 3).tolist(),
                 '' if min(g['tau_scaled_by']) >= 1 else ' (tau_s, tau_d scaled by %s)' % np.round(g['tau_scaled_by'], 3).tolist(),
                 g['changed'], g['texels'], g['median_change'], g['max_change'],
                 ' and %d of %d filled faces (max %.3f)' % (g['unseen_changed'], g['unseen_faces'], g['unseen_max_change'])
                 if g.get('unseen_faces') else ''))
    # marked translucent but with no sheet fit (e.g. the bake's translucent fit failed): said, not silently opaque
    tf_ = mat.get('translucent') or {}
    nofit = {n: str(tf_.get(n, {}).get('note', 'no translucent fit in the material fit'))
             for n in state.get('translucent', []) if n in S.names and 'tau_s' not in tf_.get(n, {})}
    for n_, why in nofit.items():
        print('export: %s is marked translucent but has no sheet fit (%s); exported opaque with its general-model values' % (n_, why))
    summary['translucent_not_fitted'] = nofit
    summary['seen_through'] = st_rep
    # STEP20 E: what the mix by metallic changes against a single base colour (counts only), and the roughness written
    # as the fit's estimate where only an upper bound is known
    mf = par[~lamp_r, 0]
    summary['partial_metal_texels'] = int(((mf > 0) & (mf < 1)).sum())
    br = mat.get('below_resolution', mat.get('alpha_below_resolution'))
    if br is not None and len(np.asarray(br)) == len(fit):
        summary['roughness_below_resolution_texels'] = int(np.asarray(br, bool)[fit].sum())
    print('export: %d fitted texels with 0 < metallic < 1 (a mix of the dielectric layer, albedo, and the metal layer, metal colour)%s'
          % (summary['partial_metal_texels'], '' if 'roughness_below_resolution_texels' not in summary else
             "; %d texels with the roughness below the photos' resolution, written as the fit's estimate (only an upper bound is known)"
             % summary['roughness_below_resolution_texels']))
    summary.update(clip_rep)
    ids = S.tex_id[rows]
    lay = atlas_layout(S, ids)                                       # one layout for all atlases
    don = cell_sources(S, lay, ids)
    has = lay['cnt'] > 0
    summary['atlas'] = {'width': int(lay['width']), 'height': int(lay['height']), 'texels': int(len(ids)),
                        'cells_of_faces_with_texels': int((lay['wu'][has] * lay['wv'][has]).sum()),
                        'fitted_face_cells': int((lay['wu'][has] * lay['wv'][has]).sum()), 'faces_one_cell': int((~has).sum())}
    print('export: atlas %d x %d (%.1f M pixels; %.1f M texels in %.1f M cells of the rectangles of their faces: the cells without a texel show '
          'the nearest one of their face; %d faces of one cell)'
          % (lay['width'], lay['height'], lay['width'] * lay['height'] / 1e6, len(ids) / 1e6, summary['atlas']['fitted_face_cells'] / 1e6,
             summary['atlas']['faces_one_cell']))
    # a layer with weight 0 has no value of its own (the albedo at metallic 1, the metal colour at metallic 0; stored as
    # 0 so far). The renderer interpolates between cells, each atlas by itself: between a metal cell and a dielectric
    # one the albedo went x -> 0 and the metal colour 0 -> c while the metallic went 0 -> 1, half as bright as either
    # side in the middle: a dark line along every border of a metal. The unused layer takes the used one's colour, so
    # the mix goes from the one colour to the other; at the cells themselves nothing changes (weight 0).
    alb_w = np.where((par[:, 0] >= 1)[:, None], mcol, alb); mcol_w = np.where((par[:, 0] <= 0)[:, None], alb, mcol)
    falb_w = np.where((fpar[:, 0] >= 1)[:, None], fmcol, falb); fmcol_w = np.where((fpar[:, 0] <= 0)[:, None], falb, fmcol)
    A = atlas(S, ids, np.clip(alb_w, 0, 1), work, 'albedo_atlas.png', fill=falb_w, layout=lay, sources=don)
    P = atlas(S, ids, np.clip(par, 0, 1), work, 'params_atlas.png', fill=fpar, layout=lay, sources=don)
    Mc = atlas(S, ids, np.clip(mcol_w, 0, 1), work, 'metal_atlas.png', fill=fmcol_w, layout=lay, sources=don)
    escale = float(max(emit.max(), 1e-6))
    # stored as a square root (the Blender side squares it): 8 bits of the plain value lose everything below 1/255 of the
    # brightest texel, and the excess of a wall is dim next to that of a lamp
    Em = atlas(S, ids, np.sqrt(np.maximum(emit, 0) / escale), work, 'emission_atlas.png', fill=np.sqrt(np.maximum(femit, 0) / escale),
               layout=lay, sources=don) if emit.max() > 0 else None
    lscale = float(max(lamp_pic.max(), 1e-6)) if len(lamp_pic) else 1e-6
    Lm = (atlas(S, ids, np.sqrt(lamp_pic / lscale), work, 'lamp_atlas.png', fill=(0.0, 0.0, 0.0), layout=lay, sources=don)
          if lamp_r.any() and lamp_pic.max() > 0 else None)
    # lptk6: the export mesh: the current geometry with every face's region as its object (export_blend4 makes one
    # Blender object per region); clear glass faces are not in the geometry, so there is nothing to hide
    em_path = os.path.join(work, 'export_mesh.npz')
    import normals6
    Nc_ = normals6.corner_normals(S.sd, verbose=False)          # the mesh's shading normals, per corner (None: flat)
    np.savez(em_path, V=S.V, F=S.F, obj=np.asarray(S.obj, np.int64), names=np.array(S.names), Nf=S.Nf.astype(np.float32), Af=S.Af,
             **({} if Nc_ is None else {'Nc': Nc_[S.base_face].astype(np.float32)}))
    A = dict(A, mesh=em_path)
    spec = {'regions_as_objects': True, 'atlas': A, 'params_atlas': P['image'], 'metal_atlas': Mc['image'], 'regions': {}, 'lights': [], 'world': None, 'materials': {},
            'emission_atlas': None if Em is None else Em['image'], 'emission_scale': escale, 'emission_gamma': 2.0,
            'lamp_atlas': None if Lm is None else Lm['image'], 'lamp_scale': lscale,
            'glass': [], 'glass_hidden': bool(glass_hidden), 'translucent_physical': trans,
            'unseen': summary, 'translucent_guard': guard}
    if Nc_ is not None:
        spec['normals'] = os.path.join(S.sd, 'lptk3', 'normals.npz')        # the mesh's shading normals, for the exported mesh
    # Clear glass whose own surface the photos show (fact glass='seen': a drinking glass, a vase, a lamp's globe) is
    # out of every ray in the model, as a pane is, and stays so here; but a glass that is not drawn at all is a missing
    # object. Its faces come back for what the cameras see: real glass on the camera's specular paths, nothing to the
    # light (export_blend4).
    glass_seen = [(n_, np.asarray(f_, np.int64)) for n_, f_ in glass_seen if len(f_)]
    if glass_seen:
        m0 = np.load(os.path.join(S.sd, 'lptk3', 'mesh.npz'))
        gp = os.path.join(work, 'export_glass.npz')
        np.savez(gp, V=m0['V'], F=np.concatenate([m0['F'][f_] for _, f_ in glass_seen]),
                 obj=np.concatenate([np.full(len(f_), i_) for i_, (_, f_) in enumerate(glass_seen)]), names=np.array([n_ for n_, _ in glass_seen]))
        spec['glass_seen'] = gp
        summary['glass_seen_faces'] = {n_: int(len(f_)) for n_, f_ in glass_seen}
        print('export: clear glass drawn for the cameras: %s' % summary['glass_seen_faces'])
    # an area light's face as the cameras see it: the photos' own picture of that place (lamps4.face_picture; user,
    # 2026-11-19: "最终效果要让之前出错的紫色区域看起来自然"). The light itself is unchanged: what it sends into the room
    # is the fit's. EXPORT_FACE=0 (or face_pictures=False): the face shows the fitted radiance, as before
    if face_pictures is None:
        face_pictures = os.environ.get('EXPORT_FACE', '1') != '0'
    faces = {}
    # the panes of clear glass that were taken out of the scene (not the glass objects the export draws itself): where
    # the cameras' lines through a light's face pass one of them before any surface, the face shows the photos'
    # picture (lamps4.face_picture, 'glass'); elsewhere the cameras look through it
    panes_rc = None; shown_ = []
    if FACE_MODE == 'through' and len(getattr(S, 'glass', ())) and any(L.get('type') == 'area' for L in state['lights']):
        gs_ = np.concatenate([f_ for _, f_ in glass_seen]) if len(glass_seen) else np.zeros(0, np.int64)
        pf_ = np.setdiff1d(np.asarray(S.glass, np.int64), gs_)
        if len(pf_):
            import open3d as o3d
            m0_ = np.load(os.path.join(S.sd, 'lptk3', 'mesh.npz'))
            panes_rc = o3d.t.geometry.RaycastingScene()
            panes_rc.add_triangles(o3d.core.Tensor(np.asarray(m0_['V'], np.float32)), o3d.core.Tensor(np.asarray(m0_['F'][pf_], np.uint32)))
    for L in state['lights']:
        d = {k: v for k, v in L.items() if not k.startswith('_')}
        d['rgb'] = list(np.asarray(L['x'], float))
        if FACE_MODE == 'through' and L.get('type') == 'area':
            import fitlights4       # no picture: the cameras look through the face (the sheet behind it is transparent to them)
            d['face_through'] = {'radiance': [float(q) for q in np.asarray(fitlights4.lamp_radiance(L), float).reshape(3)]}
            if panes_rc is not None:
                import lamps4
                pic = lamps4.face_picture(S, L, fitlights4.lamp_radiance(L), panes=panes_rc)
                if pic is not None and pic['glass'].any():
                    nm_ = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in str(L['name']))
                    pp = os.path.join(work, 'light_face_%s.exr' % nm_); pg = os.path.join(work, 'light_face_%s_shown.exr' % nm_)
                    import OpenEXR       # linear float values; the picture's row 0 (the -y edge) is the file's last row
                    hd_ = {'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}
                    OpenEXR.File(hd_, {'RGB': np.ascontiguousarray(pic['image'][::-1], np.float32)}).write(pp)
                    OpenEXR.File(hd_, {'RGB': np.ascontiguousarray(np.repeat(pic['glass'][::-1, :, None], 3, 2), np.float32)}).write(pg)
                    d['face_picture'] = {k: pic[k] for k in ('origin', 'x', 'y', 'half', 'cells', 'radiance')}
                    d['face_picture']['path'] = pp; d['face_picture']['shown'] = pg
                    faces[L['name']] = dict({k: pic[k] for k in ('cells', 'seen', 'filled', 'not_clipped')}, shown=float(pic['glass'].mean()))
                    shown_.append('%s %.0f%%' % (L['name'], 100 * float(pic['glass'].mean())))
        elif face_pictures and L.get('type') == 'area':
            import lamps4, fitlights4
            pic = lamps4.face_picture(S, L, fitlights4.lamp_radiance(L))
            pp = os.path.join(work, 'light_face_%s.exr' % ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in str(L['name'])))
            import OpenEXR       # linear float values, written here: the picture's row 0 (the -y edge) is the file's last row
            OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage},
                         {'RGB': np.ascontiguousarray(pic['image'][::-1], np.float32)}).write(pp)
            d['face_picture'] = {k: pic[k] for k in ('origin', 'x', 'y', 'half', 'cells', 'radiance')}
            d['face_picture']['path'] = pp
            faces[L['name']] = {k: pic[k] for k in ('cells', 'seen', 'filled', 'not_clipped')}
        spec['lights'].append(d)
    if shown_:
        print('export: behind these area lights\' faces the cameras\' lines pass a pane of clear glass before any surface; that part of the '
              'face shows them the photos\' picture (share of the face): %s' % ', '.join(shown_))
    if np.max(state['world']) > 0:
        spec['world'] = list(np.asarray(state['world'], float))
        # the cameras see the sky as the photos show it (lamps4.sky_picture), as they see an area light's face
        import lamps4
        sky = lamps4.sky_picture(S, state['world']) if face_pictures else None
        if sky is not None:
            import OpenEXR
            sp_ = os.path.join(work, 'sky.exr')
            OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage},
                         {'RGB': np.ascontiguousarray(sky['image'][::-1], np.float32)}).write(sp_)
            spec['sky_picture'] = sp_
            summary['sky'] = {k: sky[k] for k in ('pixels', 'seen', 'median')}
            print('export: the cameras see the photos\' sky (%d pixels, median %s); the world\'s light stays %s'
                  % (sky['pixels'], sky['median'], np.round(state['world'], 4).tolist()))
    sj = os.path.join(work, 'export_spec.json'); json.dump(spec, open(sj, 'w'), indent=1, default=float)
    r = subprocess.run([BLENDER, '-b', os.path.join(S.sd, 'scene.blend'), '--python', os.path.join(HERE, 'export_blend4.py'),
                        '--', sj, out_blend], capture_output=True, text=True)
    ok = os.path.exists(out_blend)
    print('export ->', out_blend, 'ok' if ok else 'FAILED', [l for l in r.stdout.splitlines() if 'saved' in l or 'Error' in l][:3],
          r.stderr[-800:] if not ok else '')
    return {'path': out_blend, 'ok': ok, 'unseen': summary, 'translucent_guard': guard, 'light_faces': faces}
