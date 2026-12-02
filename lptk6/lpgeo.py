"""Plumbing for your own geometry measurements. It reads the files the tool server writes into your work folder and
does the camera maths; it measures nothing and judges nothing. It lies in your work folder: in a script there,

    import lpgeo
    lpgeo.call(method, *args, **kwargs)   any tool call (what client6.py does); returns the tool's result
    lpgeo.views()                         the view names
    lpgeo.photo(view) -> rgb, clipped     the photo as linear RGB floats (H, W, 3) in [0, 1] and a mask (H, W) of pixels
                                          with a channel at the top code (255): there the photo only says "at least 1"
    lpgeo.geometry(view) -> dict          pos (H, W, 3) the room point each pixel shows (NaN: no surface), normal (H, W, 3)
                                          facing the camera, region (H, W) index into regions (-1: none), translucent
                                          (H, W), regions (names), c2w (4, 4), f, W, H
    lpgeo.cameras() -> dict               names, c2w (n, 4, 4), f, W, H
    lpgeo.centre(view)                    the camera's position in the room
    lpgeo.pixel_rays(view, xy) -> O, D    rays through pixel coordinates xy (n, 2) (floats)
    lpgeo.project(P, view) -> xy, depth   room points (n, 3) -> pixel coordinates and depth along the view axis
                                          (depth <= 0: behind the camera; xy may lie outside the image)
    lpgeo.shown_at(P, view) -> Q, dist    the room point the view shows at each P's pixel, and |P - Q| (NaN where P is
                                          outside the image or the pixel shows no surface): small = the view sees P
    lpgeo.cast(O, D, through=False, tag='rays') -> dict
                                          the first surface along rays O + t D: t (inf: none), pos, normal (facing the
                                          origin), region, regions. through=True: on through the regions you marked
                                          translucent. Clear glass you marked is not in the geometry

Conventions: room coordinates in metres. A camera looks along its -z, x to the right, y up; c2w maps camera to room.
Pixel coordinates (x, y) are continuous, x to the right, y down from the top-left corner; the centre of pixel (i, j) (column
i, row j, i.e. array element [j, i]) is (i + 0.5, j + 0.5). The photos are 8-bit sRGB; photo() undoes the sRGB curve.
geometry() and photo() follow your regions and glass facts as they are when you call them: pass fresh=True after you
change regions (the files are otherwise read from your work folder when they exist)."""
import os, json
import numpy as np
from multiprocessing.connection import Client

WORK = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def call(method, *args, **kwargs):
    cfg = json.load(open(os.path.join(WORK, 'server.json')))
    c = Client(('127.0.0.1', cfg['port']), authkey=cfg['key'].encode())
    c.send({'method': method, 'args': list(args), 'kwargs': kwargs})
    out = c.recv(); c.close()
    if not out.get('ok'):
        raise RuntimeError(out.get('error', 'the tool call failed'))
    return out['result']


def cameras(fresh=False):
    if 'cameras' not in _cache or fresh:
        p = os.path.join(WORK, 'cameras.npz')
        if fresh or not os.path.exists(p):
            call('cameras')
        z = np.load(p)
        _cache['cameras'] = {'names': [str(n) for n in z['names']], 'c2w': z['c2w'], 'f': float(z['f']), 'W': int(z['W']), 'H': int(z['H'])}
    return _cache['cameras']


def views():
    return list(cameras()['names'])


def _k(view):
    names = cameras()['names']
    if isinstance(view, (int, np.integer)):
        return int(view)
    if view not in names:
        raise ValueError('no view %r' % (view,))
    return names.index(view)


def centre(view):
    return cameras()['c2w'][_k(view)][:3, 3].copy()


def geometry(view, fresh=False):
    v = cameras()['names'][_k(view)]
    p = os.path.join(WORK, 'geom_%s.npz' % v)
    if fresh or not os.path.exists(p):
        call('geometry', v)
    z = np.load(p)
    return {'pos': z['pos'], 'normal': z['normal'], 'region': z['region'], 'translucent': z['translucent'],
            'regions': [str(n) for n in z['regions']], 'c2w': z['c2w'], 'f': float(z['f']), 'W': int(z['W']), 'H': int(z['H'])}


def photo(view, fresh=False):
    import imageio.v3 as iio
    v = cameras()['names'][_k(view)]
    p = os.path.join(WORK, 'photo_%s.png' % v)
    if fresh or not os.path.exists(p):
        call('photo', v)
    im = np.asarray(iio.imread(p))[..., :3]
    c = im.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin, (im == 255).any(-1)


def pixel_rays(view, xy):
    cam = cameras(); M = cam['c2w'][_k(view)]
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    d = np.stack([(xy[:, 0] - cam['W'] / 2) / cam['f'], -(xy[:, 1] - cam['H'] / 2) / cam['f'], -np.ones(len(xy))], 1) @ M[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.broadcast_to(M[:3, 3], d.shape).copy(), d


def project(P, view):
    cam = cameras(); M = cam['c2w'][_k(view)]
    pc = (np.asarray(P, np.float64).reshape(-1, 3) - M[:3, 3]) @ M[:3, :3]
    depth = -pc[:, 2]
    z = np.where(depth > 0, depth, np.nan)
    return np.stack([cam['W'] / 2 + cam['f'] * pc[:, 0] / z, cam['H'] / 2 - cam['f'] * pc[:, 1] / z], 1), depth


def shown_at(P, view):
    P = np.asarray(P, np.float64).reshape(-1, 3)
    g = geometry(view)
    xy, depth = project(P, view)
    Q = np.full(P.shape, np.nan)
    with np.errstate(invalid='ignore'):
        ok = (depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < g['W']) & (xy[:, 1] >= 0) & (xy[:, 1] < g['H'])
    ix = np.floor(xy[ok, 0]).astype(int); iy = np.floor(xy[ok, 1]).astype(int)
    Q[ok] = g['pos'][iy, ix]
    return Q, np.linalg.norm(P - Q, axis=1)


def cast(O, D, through=False, tag='rays'):
    O = np.asarray(O, np.float64).reshape(-1, 3); D = np.asarray(D, np.float64).reshape(-1, 3)
    p = os.path.join(WORK, '%s.npz' % tag)
    np.savez(p, O=O, D=D)
    r = call('cast', p, through=bool(through))
    z = np.load(r['path'])
    return {'t': z['t'], 'pos': z['pos'], 'normal': z['normal'], 'region': z['region'], 'regions': [str(n) for n in z['regions']]}
