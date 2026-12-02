"""Which photo pixels are observations of the texel their centre ray lands on (2026-12-01).

A photo's pixel is not a point sample: the renderer (or a camera) filters the scene over the pixel and a part of its
neighbours, and a denoiser spreads it a little more. Its value is the radiance of the texel at its centre only if the
whole support shows that surface. Two cases where it does not, both measured on the classroom (STEP26 notes, 12-01):
  * the support crosses an occlusion boundary: the pixel is a mixture, with unknown weights, of two surfaces (a ceiling
    texel behind a lamp's outline took the lamp's brightness: albedo 0.8 - 2.4 against 0.72 around it);
  * the support holds saturated and unsaturated pixels: next to a clipped pixel an unclipped one carries an unknown
    share of a radiance that is itself unknown (only bounded from below), and a clipped pixel at the border of a clipped
    patch may be clipped by its neighbour's light, so its lower bound does not hold for the texel at its centre.
So a pixel counts for its texel only if
  R1  the rays through the pixel and one pixel around it, on a grid of half pixels (5 x 5), all land on one continuous
      piece of the mesh as seen from the camera: from the centre ray every ray is reached through neighbouring rays
      whose hits are continuous (the same face, faces with a common vertex, or one plane: faces that meet without
      sharing vertices). Two neighbouring rays on unconnected faces are not a break yet when the mesh is finer than
      half a pixel: the ray between them is cast and each half is tested, a half that fails is halved again, LEVELS
      times in all (a fine mesh passes once the pieces are finer than its faces; a jump in depth never does);
  R2  the pixel and its 8 neighbours are all unsaturated, or all saturated.
Nothing here is a tolerance on brightness or a distance in metres: the support is the pixel's own neighbourhood, the
plane test allows the rounding of a single-precision hit point (PLANE of the ray's length), LEVELS is a resolution
limit of the test (faces finer than 1 / 2^(LEVELS+1) pixel) like a sample count.
A face that no such pixel of any view lands on keeps all its pixels (core4._px_ok): a fibre of a rug or a thin rod far
away is never seen any better, and its pixels are mixtures of its own kind (measured: without this the bedroom's rug
lost 95% of its texels). On a face that has such pixels, a texel left with none is a cell no pixel landed on, as before
(core4._near_levels, export4.cell_sources).
The masks are geometry only (R1) and are cached beside the views (pure_p1.npz); R2 is read from the photos in use."""
import os, time
import numpy as np

LEVELS = 4          # halvings of a pair of neighbouring rays on unconnected faces before it counts as a break
PLANE = 2.0 ** -16  # "in one plane": within this share of the ray's length (single precision keeps 2^-24 of it; the rest is margin)
MASKS = 'p1'        # of the cached masks (R1: geometry only)
TAG = 'p3'          # with core4.GRID, of everything cached per texel (p2: a texel with any saturated pixel stays censored,
                    # core4._obs; p3: a cell no pixel's centre lands on in a view is observed by the pixel its point lies in, core4._gather)


def _rays(c2w, f, W, H, u, v):
    """origins and directions of the rays through image positions (u, v): the centre of pixel (i, j) is (i, j) here,
    as prep.camera_rays"""
    d = np.stack([(u + 0.5 - W / 2) / f, -(v + 0.5 - H / 2) / f, -np.ones_like(u)], -1) @ c2w[:3, :3].T
    return np.broadcast_to(c2w[:3, 3], d.shape), d


def _cast(rc, o3d, c2w, f, W, H, u, v, nF):
    """first hits of those rays: face (-1: none), point, and the ray's length to it"""
    o, d = _rays(c2w, f, W, H, u.astype(np.float64), v.astype(np.float64))
    h = rc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))
    t = h['t_hit'].numpy().astype(np.float64); fid = h['primitive_ids'].numpy().astype(np.int64)
    ok = np.isfinite(t) & (fid < nF)
    t = np.where(ok, t, 0.0)
    return np.where(ok, fid, -1), o + d * t[:, None], t * np.linalg.norm(d, axis=1)


def _direct(F, Nf, fa, Pa, la, fb, Pb, lb):
    """two hits (face, point, ray length) on one continuous piece: the same face (or both rays missed), faces with a
    common vertex, or each hit in the plane of the other's face"""
    both = (fa >= 0) & (fb >= 0)
    A = F[np.maximum(fa, 0)]; B = F[np.maximum(fb, 0)]
    share = (A[:, :, None] == B[:, None, :]).any((1, 2))
    d = Pb - Pa
    tol = PLANE * np.maximum(la, lb)
    plane = (np.abs((Nf[np.maximum(fa, 0)] * d).sum(1)) <= tol) & (np.abs((Nf[np.maximum(fb, 0)] * d).sum(1)) <= tol)
    return (fa == fb) | (both & (share | plane))


def _pairs(cast, F, Nf, a, b):
    """continuity of pairs of neighbouring rays a, b (each a list: image position u, v, face, point, ray length): the
    direct test; where it fails, the ray between the two is cast and each half is tested, and a half that fails is
    halved again, LEVELS times in all. The pair is continuous if every piece it was cut into ends continuous: a mesh
    finer than the rays' spacing passes (every piece does once the pieces are finer than the faces), a jump in depth
    never does (the piece that holds it fails at every level)."""
    ok = _direct(F, Nf, *a[2:], *b[2:])
    own = np.nonzero(~ok)[0]                                    # the pair each open piece belongs to
    a = [x[own] for x in a]; b = [x[own] for x in b]
    for _ in range(LEVELS):
        if not len(own):
            break
        um, vm = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        m = [um, vm, *cast(um, vm)]
        fa = ~_direct(F, Nf, *a[2:], *m[2:]); fb = ~_direct(F, Nf, *m[2:], *b[2:])    # the halves still open
        a, b, own = ([np.concatenate([x[fa], y[fb]]) for x, y in zip(a, m)],
                     [np.concatenate([y[fa], x[fb]]) for x, y in zip(b, m)], np.concatenate([own[fa], own[fb]]))
    ok[:] = True
    ok[own] = False                                             # a piece still open after the last halving
    return ok


def pure_view(rc, o3d, F, Nf, c2w, f, W, H):
    """R1 for one view: (H, W) bool. Rays on the grid of half pixels over the image and one pixel around it."""
    nF = len(F)
    c2w = np.asarray(c2w, np.float64)
    nx, ny = 2 * W + 3, 2 * H + 3
    I, J = np.meshgrid(np.arange(nx), np.arange(ny))
    U, Vv = (I / 2.0 - 1.0).ravel(), (J / 2.0 - 1.0).ravel()
    cast = lambda u, v: _cast(rc, o3d, c2w, f, W, H, u, v, nF)
    node = [U, Vv, *cast(U, Vv)]
    k = np.arange(nx * ny).reshape(ny, nx)
    a, b = k[:, :-1].ravel(), k[:, 1:].ravel()
    EH = _pairs(cast, F, Nf, [x[a] for x in node], [x[b] for x in node]).reshape(ny, nx - 1)
    a, b = k[:-1].ravel(), k[1:].ravel()
    EV = _pairs(cast, F, Nf, [x[a] for x in node], [x[b] for x in node]).reshape(ny - 1, nx)
    # per pixel: its 5 x 5 nodes (2 j + a, 2 i + b), a, b = 0..4, the centre is (2, 2); flood from the centre
    ah = np.stack([np.stack([EH[a_::2, b_::2][:H, :W] for b_ in range(4)]) for a_ in range(5)])      # (5, 4, H, W): node (a, b) - (a, b + 1)
    av = np.stack([np.stack([EV[a_::2, b_::2][:H, :W] for b_ in range(5)]) for a_ in range(4)])      # (4, 5, H, W): node (a, b) - (a + 1, b)
    reach = np.zeros((5, 5, H, W), bool); reach[2, 2] = True
    for _ in range(24):                                         # the longest path in a 5 x 5 grid
        r = reach.copy()
        r[:, 1:] |= reach[:, :-1] & ah; r[:, :-1] |= reach[:, 1:] & ah
        r[1:] |= reach[:-1] & av; r[:-1] |= reach[1:] & av
        if (r == reach).all():
            break
        reach = r
    return reach.all((0, 1))


def pure(S, verbose=True):
    """R1 for all views of a core4 scene: (views, H, W) bool, cached beside its views"""
    import open3d as o3d
    p = os.path.join(S.dir, 'pure_%s.npz' % MASKS)
    if os.path.exists(p):
        z = np.load(p)
        return np.unpackbits(z['pure'], axis=1)[:, :S.H * S.W].reshape(-1, S.H, S.W).astype(bool)
    t0 = time.time()
    out = np.stack([pure_view(S.rc, o3d, np.asarray(S.F, np.int64), S.Nf, S.c2w[k], S.f, S.W, S.H) for k in range(len(S.vnames))])
    np.savez_compressed(p, pure=np.packbits(out.reshape(len(out), -1), axis=1))
    if verbose:
        print('[lptk6] pixels whose support is one continuous piece of surface: %.1f%% of those on the mesh (%.0fs)' % (
            100 * float(out[np.asarray(S.z['fid']) >= 0].mean()), time.time() - t0), flush=True)
    return out


def same_saturation(sat):
    """R2 for one view: the pixel and its 8 neighbours all saturated or all not (sat: (H, W) bool)"""
    from scipy.ndimage import maximum_filter, minimum_filter
    s = np.asarray(sat, bool)
    return maximum_filter(s, size=3, mode='nearest') == minimum_filter(s, size=3, mode='nearest')
