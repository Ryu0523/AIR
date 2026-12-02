"""Per-view maps of per-texel quantities (photo pixels -> their texel). viewmap.rows_of_view(S, k) gives, for every
pixel of training view k, its observed-texel row (-1: no surface / unobserved texel)."""
import numpy as np


def rows_of_view(S, k):
    fid = np.asarray(S.z['fid'][k]); H, W = fid.shape
    out = np.full(H * W, -1, np.int64)
    ok = (fid >= 0).ravel()
    P = np.asarray(S.z['pos'][k]).reshape(-1, 3)[ok].astype(np.float64); f = fid.ravel()[ok]
    b1, b2 = S.bary(f, P); t = S.texel_of(f, b1, b2)
    i = np.minimum(np.searchsorted(S.tex_id, t), S.nobs - 1)
    good = S.tex_id[i] == t
    idx = np.nonzero(ok)[0]
    out[idx[good]] = i[good]
    return out.reshape(H, W)


def rows_seen(S, k):
    """the sorted rows of every texel that view k observes: those at its pixels' centres and those that its pixels
    observe without landing in them (core4._gather)"""
    rm = rows_of_view(S, k)
    gp, gc, _ = S._gather()
    return np.unique(np.concatenate([rm[rm >= 0], np.searchsorted(S.tex_id, gc[gp[k]:gp[k + 1]])]))


def rows_of_pixels(S, k, jj, ii):
    """the observed-texel rows of the pixels (jj, ii) (row, column) of training view k (-1: no surface / unobserved
    texel): rows_of_view for a few pixels"""
    jj, ii = np.asarray(jj, np.int64), np.asarray(ii, np.int64)
    f = np.asarray(S.z['fid'][k])[jj, ii]
    out = np.full(len(f), -1, np.int64)
    ok = np.nonzero(f >= 0)[0]
    if len(ok):
        P = np.asarray(S.z['pos'][k])[jj[ok], ii[ok]].astype(np.float64)
        b1, b2 = S.bary(f[ok], P); t = S.texel_of(f[ok], b1, b2)
        i = np.minimum(np.searchsorted(S.tex_id, t), S.nobs - 1)
        good = S.tex_id[i] == t
        out[ok[good]] = i[good]
    return out


def enc(x):
    x = np.clip(x, 0, 1)
    return (np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def paint(rowmap, values, fill=0.0):
    """values (nobs, c) or (nobs,) -> image (H, W, c)"""
    v = np.asarray(values)
    sh = rowmap.shape + v.shape[1:]
    img = np.full(sh, fill, np.float32)
    m = rowmap >= 0
    img[m] = v[rowmap[m]]
    return img


def ratio_rgb(lr, span=0.5):
    """log ratio -> blue (low) / white (0) / red (high)"""
    t = np.clip(lr / span, -1, 1)
    return (np.stack([1 - np.maximum(-t, 0), 1 - np.abs(t), 1 - np.maximum(t, 0)], -1) * 255).astype(np.uint8)
