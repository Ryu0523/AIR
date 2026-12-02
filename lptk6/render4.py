"""lptk4 render check (STEP20 F): the exported scene (export4.export_state: exactly what export writes) rendered with
Cycles from the training cameras under the photos' settings (bitterli_agent/blsettings: no denoiser, no clamps, 64
bounces, exposure 0) and compared with the training photos the session uses. It measures where the exported model
(lights + materials) and the photos disagree; it decides nothing and changes nothing.

Python side (session4 calls these):
    visible_counts  texels seen per view and label (object): what the default views are chosen from
    cover_views     a small set of views in which every label is seen (greedy cover by visible texel counts)
    cover_rows      views that together see most of some texels (greedy cover; one part or object)
    render          views of an exported .blend rendered into a folder (one Blender process for all views); with
                    passes=True also the Cycles light passes (load_passes reads them; rcorr4 uses them)
    photo           the photo of a view as the session reads it (linear RGB, clipped pixels)
    Tally           render / photo per label (object; or target / the rest) per view and pooled
Blender side (this file is also the script Blender runs):
    blender -b X.blend --python render4.py -- JOB_JSON
"""
import os, sys, json, time, math, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = (os.environ.get('LP_BLENDER') or __import__('shutil').which('blender')
           or r'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')      # the Blender program: set LP_BLENDER
BLSETTINGS = HERE                         # blsettings.py lies beside this file
LUM = (0.2126, 0.7152, 0.0722)            # Rec.709 luminance (the photos' primaries)
BLOCK = 8                                 # block size (pixels) of the block statistics, as in the STEP19 checks
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)   # which block quantiles are reported (display only)
SEED0 = 7000                              # Cycles seed of view k is SEED0 + k: the same view has the same noise in every render
# STEP21 R: the passes a render with passes=True keeps, in this order (each H x W x 3, linear, exposure 0): combined;
# the diffuse light, direct and indirect, each times the diffuse colour (Cycles stores them divided by it); the
# diffuse colour; glossy and transmission (direct + indirect, times their colour); emission
PASSES = ('combined', 'diffuse_direct', 'diffuse_indirect', 'diffuse_colour', 'glossy', 'transmission', 'emission')


def _srgb_decode(c):
    import numpy as np
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# the smallest step the photos resolve: half an 8-bit code at black, linear (logs of photo and render are floored here)
FLOOR = 0.5 / 255 / 12.92


# ---------------------------------------------------------------------------------------------- choosing views
def visible_counts(S, rows, labels, nlab):
    """C[view, label]: how many of the texel rows `rows` each training view saw, per label (labels: one per texel row
    of S)"""
    import numpy as np
    use = np.zeros(S.nobs, bool); use[np.asarray(rows, np.int64)] = True
    sel = use[S.obs_row]
    v = S.obs_view[sel].astype(np.int64); lab = np.asarray(labels)[S.obs_row[sel]].astype(np.int64)
    nv = len(S.vnames)
    return np.bincount(v * nlab + lab, minlength=nv * nlab).reshape(nv, nlab)


def cover_views(C, n=None):
    """greedy cover: views chosen one at a time, each the one that adds most to the sum over labels of the share of the
    label's best view reached (share = texels seen in the best chosen view / texels seen in the label's best view of
    all). Without n: until every label seen anywhere is seen in a chosen view. n: that many views (n only sets the cost:
    more views, shares nearer 1). Returns the chosen view indices and the share per label."""
    import numpy as np
    C = np.asarray(C, float); best = C.max(0); need = best > 0
    R = np.where(need[None], C / np.maximum(best, 1)[None], 0.0)
    share = np.zeros(C.shape[1]); chosen = []
    while True:
        if n is None and (share[need] > 0).all():
            break
        if n is not None and len(chosen) >= n:
            break
        gain = (np.maximum(R, share[None]) - share[None]).sum(1)
        gain[chosen] = -1
        v = int(np.argmax(gain))
        if gain[v] <= 0:
            break
        chosen.append(v); share = np.maximum(share, R[v])
    return chosen, share


def cover_rows(S, rows, n):
    """views that together see most of the texel rows `rows`: greedy, each view adds the most rows no chosen view saw;
    at most n views (n only sets the cost). Returns the view indices, the rows each saw, and the share of rows seen."""
    import numpy as np
    use = np.zeros(S.nobs, bool); use[np.asarray(rows, np.int64)] = True
    sel = np.nonzero(use[S.obs_row])[0]
    r = S.obs_row[sel].astype(np.int64); v = S.obs_view[sel].astype(np.int64)
    seen = np.zeros(S.nobs, bool); chosen, counts = [], []
    for _ in range(int(n)):
        m = ~seen[r]
        if not m.any():
            break
        cnt = np.bincount(v[m], minlength=len(S.vnames)); cnt[chosen] = 0
        k = int(np.argmax(cnt))
        if cnt[k] == 0:
            break
        chosen.append(k); counts.append(int((v == k).sum())); seen[r[v == k]] = True
    return chosen, counts, float(seen[np.asarray(rows, np.int64)].mean()) if len(rows) else 0.0


def cover_surface(S, n, points=20000):
    """n views that together show the most of the photographed surface: points spread over it by area (how many only
    sets how well the shares are known), each tested from every camera (inside the picture, the side that was
    photographed, nothing in front); greedy, each view adds the most points none before it shows. (The texels a
    photo's pixels hit are no measure of what it shows: the texels are as fine as the closest photo of a place, so a
    view from farther away hits only some of those it sees.) Returns the view indices and the share of the points
    they show."""
    import numpy as np, torch
    area = S.Af[S.fo] / np.maximum(np.bincount(S.fo, minlength=len(S.F)), 1)[S.fo]          # a face's, shared by its texels
    rows = np.random.default_rng(0).choice(S.nobs, points, p=area / area.sum())
    rt = torch.as_tensor(rows, device=S.C_t.device)
    P, N, fo, cell = S.C_t[rt].double(), S.Nt_row[rt].double(), S.fo_t[rt], S.cell_t[rt]
    V = np.zeros((len(S.vnames), points), bool)
    for k in range(len(S.vnames)):
        M = torch.as_tensor(S.c2w[k], dtype=torch.float64, device=P.device)
        q = P - M[:3, 3]
        pc = q @ M[:3, :3]; z = -pc[:, 2]; zz = torch.where(z > 0, z, torch.ones_like(z))
        x, y = S.W / 2 + S.f * pc[:, 0] / zz, S.H / 2 - S.f * pc[:, 1] / zz
        i = ((z > 0) & (x >= 0) & (x < S.W) & (y >= 0) & (y < S.H) & ((q * N).sum(1) < 0)).nonzero().squeeze(1)
        if not len(i):
            continue
        dist = q[i].norm(dim=1)
        th, fid = S.cast_t(M[:3, 3].float().expand(len(i), 3).contiguous(), (q[i] / dist[:, None]).float())
        ok = torch.isfinite(th) & (fid == fo[i]) & ((th - dist.float()).abs() <= cell[i])
        V[k, i[ok].cpu().numpy()] = True
    seen = np.zeros(points, bool); chosen = []
    for _ in range(min(int(n), len(V))):
        gain = (V & ~seen).sum(1); gain[chosen] = -1
        k = int(gain.argmax())
        if gain[k] <= 0:
            break
        chosen.append(k); seen |= V[k]
    return chosen, float(seen.mean())


# ---------------------------------------------------------------------------------------------- render, photo
def render(S, blend, views, out_dir, spp, seed_set=0, passes=False, denoise=False, scale=1):
    """the training views `views` (names) of the exported blend rendered into out_dir as <view>_s<spp>.npy (linear
    RGB, float32, H x W x 3, exposure 0). The folder belongs to one exported state: views already rendered there at this
    spp are reused. One Blender process renders all the others. seed_set: 0 the usual seeds; 1 another set (the same
    state rendered twice measures the render's own noise; files <view>_s<spp>_k1.npy); a list of sets (STEP21 R):
    all of them in the same Blender process, and {view: [file per set]}. Camera: the scene's own c2w, focal length and
    image size (the photos' camera); near / far clip are numerical only (the scene's epsilon; twice the farthest a
    camera is from the scene's box), as the photos' ray caster has none. passes (STEP21 R): the Cycles light passes
    PASSES instead, files <view>_s<spp>_p.npy (_p_k1 for seed set 1), H x W x len(PASSES) x 3 float16 (load_passes
    reads them). denoise: the pictures through the denoiser, for looking only (it is biased: blsettings); files
    <view>_s<spp>_dn.npy. scale: so many times the photos' resolution (files ..._x<scale>.npy; for looking closely).
    Returns {view: file} and a report (seconds)."""
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    tag = ('_p' if passes else '_dn' if denoise else '') + ('_x%d' % scale if scale != 1 else '')
    multi = isinstance(seed_set, (list, tuple))
    sets = [int(k) for k in seed_set] if multi else [int(seed_set)]
    path = lambda v, k: os.path.join(out_dir, ('%s_s%d%s.npy' % (v, spp, tag)) if not k else ('%s_s%d%s_k%d.npy' % (v, spp, tag, k)))
    files = {v: ([path(v, k) for k in sets] if multi else path(v, sets[0])) for v in views}
    todo = [(v, k) for v in views for k in sets if not os.path.exists(path(v, k))]
    tv = {v for v, _ in todo}
    rep = {'spp': int(spp), 'rendered': [v for v in views if v in tv], 'reused': [v for v in views if v not in tv]}
    if not todo:
        return files, rep
    lo, hi = S.V.min(0), S.V.max(0)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    far = 2.0 * float(np.linalg.norm(S.c2w[:, None, :3, 3] - corners[None], axis=-1).max())
    stamp = int(time.time() * 1000)
    meta = os.path.join(out_dir, 'meta_%d.json' % stamp)
    job = {'W': int(S.W) * int(scale), 'H': int(S.H) * int(scale), 'angle_x': 2.0 * math.atan(0.5 * S.W / S.f), 'clip': [float(S.eps), far],
           'spp': int(spp), 'blsettings': BLSETTINGS, 'out': os.path.abspath(out_dir), 'meta': meta, 'passes': bool(passes), 'denoise': bool(denoise),
           'views': [{'name': v if not multi else '%s_k%d' % (v, k), 'file': os.path.basename(path(v, k)),
                      'seed': SEED0 + S.vnames.index(v) + 100003 * k,
                      'c2w': np.asarray(S.c2w[S.vnames.index(v)], float).tolist()} for v, k in todo]}
    jp = os.path.join(out_dir, 'job_%d.json' % stamp if (passes or multi) else 'job.json')
    json.dump(job, open(jp, 'w'))
    t = time.time()
    r = subprocess.run([BLENDER, '-b', os.path.abspath(blend), '--python', os.path.abspath(__file__), '--', jp],
                       capture_output=True, text=True)
    rep['blender_seconds'] = round(time.time() - t, 1)
    if passes:
        # Blender writes one multilayer EXR per view; read here (OpenEXR) into the passes array
        t = time.time()
        for v, k in todo:
            exr = path(v, k)[:-4] + '.exr'
            if os.path.exists(exr):
                np.save(path(v, k), _exr_passes(exr)); os.remove(exr)
        rep['read_seconds'] = round(time.time() - t, 1)
    missing = [v for v, k in todo if not os.path.exists(path(v, k))]
    if missing:
        raise RuntimeError('render failed for %s:\n%s\n%s' % (missing, r.stdout[-2000:], r.stderr[-2000:]))
    m = json.load(open(meta))
    rep['per_view_seconds'] = m['per_view_s']; rep['settings'] = m['settings']
    return files, rep


def _exr_passes(fn):
    """one view's multilayer EXR (Blender side with passes) -> H x W x len(PASSES) x 3 float16. Cycles stores the
    direct / indirect light of a closure divided by its colour: multiplied back here, so that the diffuse, glossy and
    transmission entries are what they add to the combined pass"""
    import numpy as np, OpenEXR
    P = {}
    for part in OpenEXR.File(fn).parts:
        for c, ch in part.channels.items():
            P[c.split('.')[-1]] = np.asarray(ch.pixels, np.float32)[..., :3]
    z = np.zeros_like(P['Combined'])
    g = lambda k: P.get(k, z)
    out = [g('Combined'), g('Diffuse Color') * g('Diffuse Direct'), g('Diffuse Color') * g('Diffuse Indirect'), g('Diffuse Color'),
           g('Glossy Color') * (g('Glossy Direct') + g('Glossy Indirect')),
           g('Transmission Color') * (g('Transmission Direct') + g('Transmission Indirect')), g('Emission')]
    return np.stack(out, 2).astype(np.float16)


def load_passes(fn):
    """{pass name (PASSES): H x W x 3 float32} of a file written by render(..., passes=True)"""
    import numpy as np
    a = np.load(fn)
    return {k: a[:, :, i].astype(np.float32) for i, k in enumerate(PASSES)}


def photo(S, view):
    """the training photo of a view as the session reads it (S.photos if set, else the scene's images): 8-bit RGB,
    linear RGB (sRGB decoded; the photos are exposure 0) and the clipped pixels (any channel at 255)"""
    import numpy as np, imageio.v3 as iio
    d = getattr(S, 'photos', None) or os.path.join(S.sd, 'images')
    im8 = iio.imread(os.path.join(d, view + '.png'))[..., :3]
    return im8, _srgb_decode(im8 / 255.0), (im8 >= 255).any(-1)


# ---------------------------------------------------------------------------------------------- comparison
class Tally:
    """render / photo agreement per label (an object id; or 1 = target, 0 = the rest), per view and pooled over views.
    Only pixels with a label >= 0 count (the caller leaves out clipped photo pixels, lamp patches, unfitted texels)."""

    def __init__(self):
        self.px = {}       # label -> lists of (Yr, Yp) pixel values
        self.rgb = {}      # label -> [sum render RGB, sum photo RGB]
        self.blk = {}      # label -> lists of block means (render, photo)
        self.views = {}    # label -> set of views
        self.per_view = []

    def add(self, view, lab, R, P):
        import numpy as np
        L = np.asarray(LUM)
        Yr, Yp = R @ L, P @ L
        m = lab >= 0
        lv = lab[m]; yr, yp = Yr[m], Yp[m]; Rm, Pm = R[m], P[m]
        o = np.argsort(lv, kind='stable'); lv, yr, yp, Rm, Pm = lv[o], yr[o], yp[o], Rm[o], Pm[o]
        u, st = np.unique(lv, return_index=True)
        en = np.r_[st[1:], len(lv)]
        pv = {}
        for l_, a, b in zip(u.tolist(), st, en):
            self.px.setdefault(l_, ([], []))
            self.px[l_][0].append(yr[a:b]); self.px[l_][1].append(yp[a:b])
            s = self.rgb.setdefault(l_, [np.zeros(3), np.zeros(3)])
            s[0] += Rm[a:b].sum(0); s[1] += Pm[a:b].sum(0)
            self.views.setdefault(l_, set()).add(view)
            pv[l_] = (float(yr[a:b].sum()), float(yp[a:b].sum()), int(b - a))
        # blocks wholly inside one label
        H, W = lab.shape; hb, wb = H // BLOCK, W // BLOCK
        cut = lambda x: x[:hb * BLOCK, :wb * BLOCK].reshape(hb, BLOCK, wb, BLOCK)
        lb = cut(lab)
        one = (lb.min((1, 3)) == lb.max((1, 3))) & (lb.min((1, 3)) >= 0)
        bl = lb[:, 0, :, 0][one]
        br, bp = cut(Yr).mean((1, 3))[one], cut(Yp).mean((1, 3))[one]
        for l_ in np.unique(bl).tolist():
            s = bl == l_
            q = self.blk.setdefault(l_, ([], []))
            q[0].append(br[s]); q[1].append(bp[s])
        self.per_view.append((view, pv))

    def sums(self, l_):
        """sum of the render and of the photo (luminance) over the label's pixels"""
        if l_ not in self.px:
            return 0.0, 0.0
        return float(sum(a.sum() for a in self.px[l_][0])), float(sum(a.sum() for a in self.px[l_][1]))

    def stats(self, l_):
        """the numbers for one label: see SUMMARY_NOTE"""
        import numpy as np
        if l_ not in self.px:
            return {'pixels': 0}
        yr, yp = np.concatenate(self.px[l_][0]), np.concatenate(self.px[l_][1])
        sr, sp = self.rgb[l_]
        out = {'pixels': int(len(yr)), 'views': len(self.views[l_])}
        out['ratio'] = round(float(yr.sum() / yp.sum()), 4) if yp.sum() > 0 else None
        out['ratio_rgb'] = np.round(sr / np.maximum(sp, 1e-12), 4).tolist()
        mr, mp = float(np.median(yr)), float(np.median(yp))
        out['ratio_of_medians'] = round(mr / mp, 4) if mp > 0 else None
        if mr > 0 and mp > 0 and yp.mean() > 0:
            out['bright_tail'] = round(float((yr.mean() / mr) / (yp.mean() / mp)), 3)
        lr, lp = np.log(np.maximum(yr, FLOOR)), np.log(np.maximum(yp, FLOOR))
        if len(yr) > 2 and lr.std() > 0 and lp.std() > 0:
            out['ncc_log'] = round(float(np.corrcoef(lr, lp)[0, 1]), 3)
        if l_ in self.blk:
            br, bp = np.concatenate(self.blk[l_][0]), np.concatenate(self.blk[l_][1])
            lb = np.log(np.maximum(br, FLOOR) / np.maximum(bp, FLOOR))
            out['blocks'] = int(len(lb))
            out['block_ratio_quantiles'] = np.round(np.exp(np.quantile(lb, QUANTILES)), 3).tolist()
            out['block_error'] = round(float(np.median(np.abs(lb))), 4)
            out['block_spread'] = round(float(1.4826 * np.median(np.abs(lb - np.median(lb)))), 4)
        else:
            out['blocks'] = 0
        return out

    def view_ratios(self):
        """per view: {label: (ratio, pixels)} and the ratio over all its labels"""
        out = []
        for v, pv in self.per_view:
            sr = sum(a for a, _, _ in pv.values()); sp = sum(b for _, b, _ in pv.values())
            out.append((v, round(sr / sp, 4) if sp > 0 else None,
                        {l_: (round(a / b, 4) if b > 0 else None, n) for l_, (a, b, n) in pv.items()}))
        return out


SUMMARY_NOTE = ('ratio: sum of the render / sum of the photo (luminance) over the pixels compared (fitted texels, not lamp '
                'patches, not clipped in the photo): 1 = the exported model gives the photo\'s light; excess: (sum of the '
                'render - sum of the photo) over the object / sum of the photo over all pixels compared in these views (how '
                'much of the whole disagreement the object makes; objects are listed by its size); ratio_rgb per channel; '
                'ratio_of_medians: the same with medians (robust to a few bright pixels); bright_tail: (render mean / '
                'median) / (photo mean / median): above 1 the render has bright outliers the photo has not (fireflies, a '
                'highlight too strong or too sharp), below 1 the photo has highlights the render lacks; ncc_log: '
                'correlation of log luminance pixel by pixel (the pattern: a mirror whose reflection matches, a texture '
                'in place); blocks: %dx%d pixel blocks wholly inside the label, block_ratio_quantiles: quantiles %s of '
                'render / photo, block_error: median |log(render / photo)| of the blocks (local disagreement, level '
                'included), block_spread: robust spread of log(render / photo) over the blocks (level removed). The '
                "render's own sampling noise is in every number (the same in every render at the same spp)"
                % (BLOCK, BLOCK, list(QUANTILES)))


# ---------------------------------------------------------------------------------------------- Blender side
def _blender_main(job_path):
    """renders the job's views of the open blend; each saved as linear float32 .npy (read back from an EXR), or with
    passes as a multilayer EXR that the Python side reads"""
    import bpy
    import numpy as np
    from mathutils import Matrix
    job = json.load(open(job_path))
    sys.path.insert(0, job['blsettings'])
    import blsettings
    sc = bpy.context.scene
    blsettings.apply(sc, samples=job['spp'], seed=SEED0, exposure=0.0)
    if job.get('denoise'):
        sc.cycles.use_denoising = True
        for k_, v_ in (('denoiser', 'OPENIMAGEDENOISE'), ('denoising_input_passes', 'RGB_ALBEDO_NORMAL'),
                       ('denoising_prefilter', 'FAST'), ('denoising_use_gpu', True)):
            try:
                setattr(sc.cycles, k_, v_)
            except Exception as e:  # noqa: BLE001
                print('render4: cycles.%s: %s' % (k_, e))
    rd = sc.render
    rd.resolution_x, rd.resolution_y = job['W'], job['H']
    rd.resolution_percentage = 100
    rd.pixel_aspect_x = rd.pixel_aspect_y = 1.0
    rd.use_border = False
    cd = bpy.data.cameras.new('render4_cam'); cd.sensor_fit = 'HORIZONTAL'; cd.angle_x = job['angle_x']
    cd.clip_start, cd.clip_end = job['clip']
    co = bpy.data.objects.new('render4_cam', cd); sc.collection.objects.link(co); sc.camera = co
    im = rd.image_settings
    passes = bool(job.get('passes'))
    if passes:
        vl = sc.view_layers[0]
        for q in ('use_pass_diffuse_direct', 'use_pass_diffuse_indirect', 'use_pass_diffuse_color', 'use_pass_glossy_direct',
                  'use_pass_glossy_indirect', 'use_pass_glossy_color', 'use_pass_transmission_direct',
                  'use_pass_transmission_indirect', 'use_pass_transmission_color', 'use_pass_emit'):
            setattr(vl, q, True)
        if hasattr(im, 'media_type'):
            im.media_type = 'MULTI_LAYER_IMAGE'
        im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '32'; im.exr_codec = 'ZIP'
    else:
        if hasattr(im, 'media_type'):
            im.media_type = 'IMAGE'
        im.file_format = 'OPEN_EXR'; im.color_mode = 'RGB'; im.color_depth = '32'; im.exr_codec = 'ZIP'
    W, H = job['W'], job['H']
    per = {}
    for v in job['views']:
        t = time.time()
        co.matrix_world = Matrix(v['c2w'])
        sc.cycles.seed = v['seed']
        if passes:
            rd.filepath = os.path.join(job['out'], v['file'][:-4] + '.exr')
            bpy.ops.render.render(write_still=True)
        else:
            bpy.ops.render.render(write_still=False)
            exr = os.path.join(job['out'], v['name'] + '_tmp.exr')
            bpy.data.images['Render Result'].save_render(exr, scene=sc)
            img = bpy.data.images.load(exr)
            px = np.empty(W * H * img.channels, np.float32); img.pixels.foreach_get(px)
            a = px.reshape(H, W, img.channels)[::-1, :, :3]          # Blender images are stored bottom row first
            np.save(os.path.join(job['out'], v['file']), np.ascontiguousarray(a))
            bpy.data.images.remove(img); os.remove(exr)
        per[v['name']] = round(time.time() - t, 2)
        print('render4: %s %.2fs' % (v['name'], per[v['name']]), flush=True)
    json.dump({'per_view_s': per, 'settings': blsettings.log(sc)}, open(job['meta'], 'w'))


if __name__ == '__main__' and '--' in sys.argv:
    _blender_main(sys.argv[sys.argv.index('--') + 1])
