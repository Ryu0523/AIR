"""lptk4 maps for the agent (STEP15 section 6). Every function draws one training view and writes a PNG; it returns the
path and a few numbers. They measure and show; they decide nothing.

Views:   contact_sheet (every view, labelled with its name).
Step 1:  saturation, parts (+ legend), crop, crossview (view dependence: highlight evidence), mirror (photo radiance
         read along the mirror direction: reflections).
Step 2:  outlines (each light's shadow edge: where half of the light is blocked, the middle of the penumbra),
         missing_light (where albedo <= 1 needs more light than the model gives), group_residual.
Step 5:  albedo_check (albedo, albedo / local median, outlines on the albedo), side (an imprint try's change of E).
"""
import os, math
import numpy as np
import torch
import imageio.v3 as iio

import viewmap

DEV = 'cuda'
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [170, 110, 40]], np.uint8)


def photo(S, view):
    return iio.imread(os.path.join(S.sd, 'images', view + '.png'))[..., :3]


def _rows(S, view):
    rm = viewmap.rows_of_view(S, S.vnames.index(view))
    r = np.unique(rm[rm >= 0])
    return rm, r


def _full(S, rows, vals, fill=np.nan):
    v = np.asarray(vals)
    out = np.full((S.nobs,) + v.shape[1:], fill, np.float32)
    out[rows] = v
    return out


def _save(img, out):
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    iio.imwrite(out, img)
    return out


def contact_sheet(S, out, thumb=160, cols=12):
    """every view's photo as a thumbnail (thumb pixels wide), row-major, cols per row, each labelled with its view name"""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=max(10, thumb // 11))
    except TypeError:                     # older Pillow: fixed-size bitmap font
        font = ImageFont.load_default()
    ims = []
    for v in S.vnames:
        im = Image.fromarray(photo(S, v))
        w, h = im.size
        im = im.resize((thumb, max(1, round(thumb * h / w))), Image.BOX)
        d = ImageDraw.Draw(im)
        x0, y0, x1, y1 = d.textbbox((3, 2), v, font=font)
        d.rectangle((x0 - 2, y0 - 1, x1 + 2, y1 + 1), fill=(0, 0, 0))
        d.text((3, 2), v, fill=(255, 255, 0), font=font)
        ims.append(np.asarray(im))
    hh = max(i.shape[0] for i in ims); ww = max(i.shape[1] for i in ims)
    rows = []
    for r in range(0, len(ims), cols):
        row = [np.pad(i, ((0, hh - i.shape[0]), (0, ww - i.shape[1]), (0, 0))) for i in ims[r:r + cols]]
        row += [np.zeros((hh, ww, 3), np.uint8)] * (cols - len(row))
        rows.append(np.concatenate(row, 1))
    return _save(np.concatenate(rows, 0), out)


def saturation(S, view, out):
    """the photo with clipped pixels (any channel at 255) in magenta"""
    im = photo(S, view).copy()
    sat = np.asarray(S.z['sat'][S.vnames.index(view)])
    im[sat] = [255, 0, 255]
    return {'path': _save(im, out), 'clipped_pixels_share': float(sat.mean())}


def parts(S, view, out):
    """connected parts in colour over the photo; legend: part id -> object, texels seen in this view"""
    rm, rows = _rows(S, view)
    pid = np.where(rm >= 0, S.part_row[np.maximum(rm, 0)], -1)
    col = PALETTE[(pid * 7919) % len(PALETTE)]
    im = (0.5 * photo(S, view) + 0.5 * np.where((pid >= 0)[..., None], col, 0)).astype(np.uint8)
    u, cnt = np.unique(pid[pid >= 0], return_counts=True)
    obj_of_part = np.zeros(S.npart, np.int64); obj_of_part[S.part_f] = S.obj
    legend = sorted(((int(p), S.names[obj_of_part[p]], int(c)) for p, c in zip(u, cnt)), key=lambda t: -t[2])
    return {'path': _save(im, out), 'parts': legend[:60], 'parts_in_view': len(u)}


def crop(S, view, out, part=None, obj=None):
    """the photo cropped to one part's (or object's) pixels, the rest dimmed"""
    rm, _ = _rows(S, view)
    ok = rm >= 0
    if part is not None:
        m = ok & (S.part_row[np.maximum(rm, 0)] == part)
    else:
        m = ok & (S.obj[S.fo[np.maximum(rm, 0)]] == S.names.index(obj))
    if not m.any():
        return {'path': None, 'note': 'not seen in this view'}
    ys, xs = np.nonzero(m)
    pad = 8
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    im = photo(S, view).astype(np.float32)
    im = np.where(m[..., None], im, 0.35 * im)[y0:y1, x0:x1].astype(np.uint8)
    return {'path': _save(im, out), 'pixels': int(m.sum())}


def crossview(S, view, out):
    """per texel seen in the view: the robust spread (log) of its brightness over the photos that saw it (unclipped);
    a matte surface varies only by noise, a highlight or a reflection moves with the view"""
    rm, rows = _rows(S, view)
    a, b = S.row_ptr[rows], S.row_ptr[rows + 1]
    cnt = b - a
    idx = np.repeat(a, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    t = np.repeat(np.arange(len(rows)), cnt)
    ok = ~S.obs_sat[idx] & (S.obs_n[idx] > 0)
    l = np.log(np.maximum(S.obs_L[idx].mean(1), 1e-6))
    sp = np.full(len(rows), np.nan)
    tt, ll = t[ok], l[ok]
    o = np.argsort(tt, kind='stable'); tt, ll = tt[o], ll[o]
    u, st, n = np.unique(tt, return_index=True, return_counts=True)
    for k, s0, c in zip(u, st, n):
        if c >= 3:
            seg = ll[s0:s0 + c]
            sp[k] = 1.4826 * np.median(np.abs(seg - np.median(seg)))
    v = viewmap.paint(rm, _full(S, rows, sp))
    heat = (np.clip(np.nan_to_num(v) / 0.5, 0, 1) * 255).astype(np.uint8)
    im = np.concatenate([photo(S, view), np.stack([heat, heat // 2, 255 - heat], -1) * (rm >= 0)[..., None]], 1)
    return {'path': _save(im, out), 'median_spread': float(np.nanmedian(sp))}


def mirror(S, view, out, model=None):
    """photo | radiance read from the photos along each pixel's mirror direction (a perfect mirror would show this) |
    their log ratio. Where the photo follows the mirror image, the surface reflects."""
    k = S.vnames.index(view)
    fid = np.asarray(S.z['fid'][k]); ok = fid >= 0
    P = torch.as_tensor(np.asarray(S.z['pos'][k])[ok], dtype=torch.float32, device=DEV)
    N = S.Nft[torch.as_tensor(fid[ok], device=DEV)]
    cam = torch.as_tensor(S.c2w[k][:3, 3], dtype=torch.float32, device=DEV)
    d = P - cam; d = d / d.norm(dim=1, keepdim=True)
    N = torch.where(((N * d).sum(1) > 0)[:, None], -N, N)
    r = d - 2 * (d * N).sum(1, keepdim=True) * N
    O = P + N * S.offset_t(P)
    th, pid = S.cast_t(O, r)
    hit = torch.isfinite(th)
    Lm = torch.zeros((len(P), 3), device=DEV)
    if model is not None:
        Lm[~hit] = torch.as_tensor(model.world, dtype=torch.float32, device=DEV)
    if hit.any():
        Lh, _ = S.lookup_t(pid[hit], O[hit] + r[hit] * th[hit, None], raw=True)
        Lm[hit] = Lh
    img = np.zeros(fid.shape + (3,), np.float32); img[ok] = Lm.cpu().numpy()
    ph = photo(S, view)
    lin = np.where(ph / 255.0 <= 0.04045, ph / 255.0 / 12.92, ((ph / 255.0 + 0.055) / 1.055) ** 2.4)
    lr = np.log(np.maximum(lin.mean(-1), 1e-4)) - np.log(np.maximum(img.mean(-1), 1e-4))
    im = np.concatenate([ph, viewmap.enc(img), np.where(ok[..., None], viewmap.ratio_rgb(-lr, 2.0), 0)], 1)
    return {'path': _save(im, out)}


def outlines(model, view, out, names=None, base=None, n=32):
    """each light's shadow edges on the photo (or on `base`): the line where half of its light at a texel is blocked
    (visible share with / without occlusion = 0.5, the middle of the penumbra), one colour per light"""
    S = model.S
    rm, rows = _rows(S, view)
    im = (photo(S, view) if base is None else base).copy()
    legend = []
    for i, L in enumerate(model.lights):
        if names and L['name'] not in names:
            continue
        e = S.direct_t(L, rows, n=n, seed=5).cpu().numpy()
        e0 = S.direct_t(L, rows, n=n, seed=5, occlusion=False).cpu().numpy()
        vis = np.where(e0 > 1e-6 * max(e0.max(), 1e-30), e / np.maximum(e0, 1e-30), np.nan)
        v = viewmap.paint(rm, _full(S, rows, vis))
        above = np.nan_to_num(v, nan=-1) >= 0.5
        valid = np.isfinite(v)
        edge = np.zeros_like(above)
        for dy, dx in ((0, 1), (1, 0)):
            a, b = above[:above.shape[0] - dy, :above.shape[1] - dx], above[dy:, dx:]
            va, vb = valid[:valid.shape[0] - dy, :valid.shape[1] - dx], valid[dy:, dx:]
            e_ = (a != b) & va & vb
            edge[:edge.shape[0] - dy, :edge.shape[1] - dx] |= e_
        c = PALETTE[i % len(PALETTE)]
        im[edge] = c
        legend.append((L['name'], c.tolist(), float(np.nanmean(vis < 0.5)) if np.isfinite(vis).any() else None))
    return {'path': _save(im, out), 'lights': legend}


def missing_light(model, view, out):
    """where an albedo of at most 1 needs more light than the model gives: log(photo / (E / pi)) where above 0, red;
    with the photo"""
    S = model.S
    rm, rows = _rows(S, view)
    E = model.E(torch.as_tensor(rows, device=DEV)).cpu().numpy()
    L = np.where(S.cens[rows][:, None], S.cbound[rows], S.fL[rows])
    m = np.log(np.maximum(L.mean(1), 1e-6)) - np.log(np.maximum(E.mean(1), 1e-9))
    v = viewmap.paint(rm, _full(S, rows, np.maximum(m, 0)))
    red = (np.clip(np.nan_to_num(v) / 0.5, 0, 1) * 255).astype(np.uint8)
    im = np.concatenate([photo(S, view), np.stack([red, np.zeros_like(red), np.zeros_like(red)], -1)], 1)
    return {'path': _save(im, out), 'share_above_1': float((m > 0).mean()), 'p95': float(np.quantile(m, 0.95))}


def group_residual(model, view, out, group_rows):
    """one 'one material' group: log(photo / (E / pi)) minus its median over the group (blue darker, red brighter
    than the group: what the lights do not explain, or texture)"""
    S = model.S
    rm, rows = _rows(S, view)
    rows = np.intersect1d(rows, group_rows)
    if not len(rows):
        return {'path': None, 'note': 'group not seen in this view'}
    rows = rows[~S.cens[rows]]
    E = model.E(torch.as_tensor(rows, device=DEV)).cpu().numpy()
    d = np.log(np.maximum(S.fL[rows].mean(1), 1e-6)) - np.log(np.maximum(E.mean(1), 1e-9))
    d -= np.median(d)
    v = viewmap.paint(rm, _full(S, rows, d))
    im = np.concatenate([photo(S, view), np.where(np.isfinite(v)[..., None], viewmap.ratio_rgb(np.nan_to_num(v), 0.3), 0)], 1)
    return {'path': _save(im, out), 'spread': float(1.4826 * np.median(np.abs(d)))}


def albedo_check(model, view, out, bake_rows, albedo, with_outlines=True):
    """albedo | albedo / its local median (a printed shadow or light pool stands out, texture mostly not) | outlines
    of every light on the albedo"""
    S = model.S
    rm, rows = _rows(S, view)
    A = viewmap.paint(rm, _full(S, bake_rows, albedo, fill=0))
    a = viewmap.enc(np.clip(A, 0, 1) * 0.8)
    from scipy.ndimage import median_filter
    w = max(3, rm.shape[1] // 32) | 1
    lum = A.mean(-1)
    med = median_filter(np.where(rm >= 0, lum, np.nan), size=w, mode='nearest')
    rel = np.log(np.maximum(lum, 1e-6)) - np.log(np.maximum(np.nan_to_num(med, nan=1e-6), 1e-6))
    r = np.where((rm >= 0)[..., None], viewmap.ratio_rgb(np.nan_to_num(rel), 0.3), 0)
    parts_ = [a, r]
    if with_outlines:
        parts_.append(outlines(model, view, out + '.tmp.png', base=a)['path'] and iio.imread(out + '.tmp.png'))
        os.remove(out + '.tmp.png')
    return {'path': _save(np.concatenate(parts_, 1), out)}


def side(model, view, out, light_name, trial):
    """an imprint try: log(E with the tried light / E now) on the view (the albedo changes the other way)"""
    S = model.S
    rm, rows = _rows(S, view)
    rt = torch.as_tensor(rows, device=DEV)
    E0 = model.E(rt)
    E1 = model.E(rt, {light_name: (trial, model.unit(trial, rt, cache=False))})
    d = (torch.log(E1.clamp(min=1e-9)) - torch.log(E0.clamp(min=1e-9))).mean(1).cpu().numpy()
    v = viewmap.paint(rm, _full(S, rows, d))
    im = np.concatenate([photo(S, view), np.where(np.isfinite(v)[..., None], viewmap.ratio_rgb(np.nan_to_num(v), 0.3), 0)], 1)
    return {'path': _save(im, out), 'median_abs': float(np.median(np.abs(d)))}


RATIO_SPAN = math.log(2)          # colour scale of log ratios: full colour at a factor of 2 (display)
_FLOOR = 0.5 / 255 / 12.92          # half an 8-bit code at black, linear (the photos' smallest step)


def _titled(img, text):
    """img with a strip on top holding text (display)"""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=11)
    except TypeError:
        font = ImageFont.load_default()
    strip = Image.new('RGB', (img.shape[1], 16), (0, 0, 0))
    ImageDraw.Draw(strip).text((3, 2), text, fill=(255, 255, 0), font=font)
    return np.concatenate([np.asarray(strip), img], 0)


def _hcat(ims, gap=4):
    h = max(i.shape[0] for i in ims)
    out = []
    for n, i in enumerate(ims):
        out.append(np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0)), constant_values=255))
        if n < len(ims) - 1:
            out.append(np.full((h, gap, 3), 255, np.uint8))
    return np.concatenate(out, 1)


def _edges(lab):
    e = np.zeros(lab.shape, bool)
    e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    e[1:, :] |= lab[1:, :] != lab[:-1, :]
    return e


def ratio_panel(R, P, lab, span=RATIO_SPAN):
    """log(render / photo) of luminance per pixel, both summed over 5 x 5 compared pixels first (display: less render
    noise); blue = render darker, white = equal, red = render brighter, full colour at exp(+-span); grey: not compared
    (lab < 0: clipped in the photo, lamp patch, not fitted, no surface); black lines: label edges"""
    from scipy.ndimage import uniform_filter
    L = np.array([0.2126, 0.7152, 0.0722])
    m = (lab >= 0).astype(np.float64)
    yr = uniform_filter((R @ L) * m, 5); yp = uniform_filter((P @ L) * m, 5)
    lr = np.log(np.maximum(yr, _FLOOR) / np.maximum(yp, _FLOOR))
    img = viewmap.ratio_rgb(lr, span)
    img[lab < 0] = 128
    img[_edges(lab) & (lab >= 0)] = 0
    return img


def render_panels(photo8, R, P, lab, out, title=''):
    """one training view: the photo | the render (sRGB, exposure 0, clipped at 1 as the photo) | ratio_panel"""
    im = _hcat([_titled(photo8, 'photo %s' % title), _titled(viewmap.enc(R), 'render'),
                _titled(ratio_panel(R, P, lab), 'log(render / photo), +-log 2')])
    return _save(im, out)


def look_panels(panels, out, width):
    """panels side by side, each (title, 8-bit image, smooth) enlarged to the given width in pixels (display; smooth
    False: every pixel as a block)"""
    from PIL import Image
    ims = []
    for title, im, smooth in panels:
        h = max(1, int(round(width * im.shape[0] / im.shape[1])))
        ims.append(_titled(np.asarray(Image.fromarray(im).resize((width, h), Image.LANCZOS if smooth else Image.NEAREST)), title))
    return _save(_hcat(ims), out)
