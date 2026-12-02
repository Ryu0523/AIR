"""lptk6 prep: the lptk3 caches of a scene folder for one glass set, where glass is a set of faces of the full
(stitched) mesh rather than named objects (lptk3 prep keys glass by object names; the lptk6 input has no objects).

scene_dir_for(scene_dir, faces): the lptk3 cache folder for that glass set; built if missing:
  mesh.npz   the full mesh without those faces (V unchanged, faces kept in order), base = index of every kept face in
             the full mesh, glass_faces = the dropped faces
  views.npz  camera-ray maps on that geometry (what lies behind the glass), decoded photos (as lptk3 prep)
The full mesh's folder (no glass) is SCENE_DIR/lptk3, made by lptk3 prep.py.
"""
import os, sys, json, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'lptk3'))


def glass_key(faces):
    faces = np.unique(np.asarray(faces, np.int64))
    return hashlib.md5(faces.tobytes()).hexdigest()[:10]


def scene_dir_for(scene_dir, faces):
    base = os.path.join(scene_dir, 'lptk3')
    if not os.path.exists(os.path.join(base, 'views.npz')):
        import prep
        prep.main(scene_dir)
    faces = np.unique(np.asarray(faces, np.int64))
    if not len(faces):
        return base
    d = os.path.join(base, 'glass6_' + glass_key(faces))
    if not os.path.exists(os.path.join(d, 'views.npz')):
        build(scene_dir, faces, d)
    return d


def glass_closure(scene_dir, groups, keep=None):
    """keep: faces that are never added (the agent put them back: session6.region_edit put_back).
    groups: per glass region its faces of the full mesh (the faces its texels are on). Returns per group those
    faces plus the faces the photos cannot tell apart from that glass: where a camera saw the glass (its pixel's first
    face, full mesh, is glass), the camera ray continued with the glass taken out that meets a face from behind (it
    leaves a solid: the glass) within the pixel's footprint on the glass (dist / f / |cos|, the size lptk3 gives a
    texel: the photos resolve nothing finer) of where it met the glass. That is the glass's other face (a pane's back,
    a globe's inner surface); the same resolution carries the region labels to new texels (within a texel cell,
    session6._map_labels). Repeated on those pixels until none is left; added faces go to the group whose glass the
    pixel saw. The far side of a globe lies a diameter behind and stays (another view sees it as a near side).
    Bedroom's lamp glass: inner surfaces 2-8 mm behind the outer ones, seen from behind, texel cells 5-14 mm
    (d_glass.py); with no distance limit, rays that pass a globe meet the backs of curtains and furniture; with no
    side condition, the lamp metal the glass sits on (d_glass3.py)."""
    import open3d as o3d
    from prep import camera_rays
    t0_ = time.time()
    m = np.load(os.path.join(scene_dir, 'lptk3', 'mesh.npz'))
    V, F, Nf = m['V'], m['F'], m['Nf']
    vw = np.load(os.path.join(scene_dir, 'lptk3', 'views.npz'), mmap_mode='r')
    cams = json.load(open(os.path.join(scene_dir, 'cameras.json')))
    nF = len(F)
    owner = np.full(nF, -1, np.int64)
    for gi, fs in enumerate(groups):
        owner[np.asarray(fs, np.int64)] = gi
    kept = np.zeros(nF, bool)
    if keep is not None and len(keep):
        kept[np.asarray(keep, np.int64)] = True
    fid0 = np.asarray(vw['fid'])
    dist0 = vw['dist']
    W, H = int(vw['W']), int(vw['H'])
    O, D, T0, who, fp = [], [], [], [], []
    for k in range(len(fid0)):
        fk = fid0[k]
        jj, ii = np.nonzero((fk >= 0) & (owner[np.maximum(fk, 0)] >= 0))
        if not len(jj):
            continue
        o, dd, f = camera_rays(np.asarray(vw['c2w'][k], np.float64), W, H, cams['camera_angle_x'])
        O.append(np.asarray(o)[jj, ii]); D.append(dd[jj, ii]); T0.append(np.asarray(dist0[k])[jj, ii]); who.append(owner[fk[jj, ii]])
        fglass = fk[jj, ii]
        fp.append(np.asarray(dist0[k])[jj, ii] / f / np.maximum(np.abs((dd[jj, ii] * Nf[fglass]).sum(1)), 1e-3))
    if not O:
        return [np.asarray(g, np.int64) for g in groups]
    O = np.concatenate(O).astype(np.float32); D = np.concatenate(D).astype(np.float32)
    T0 = np.concatenate(T0).astype(np.float64); who = np.concatenate(who); fp = np.concatenate(fp)
    live = np.ones(len(O), bool)
    rounds = 0
    while live.any():
        rounds += 1
        idx = np.nonzero(owner < 0)[0]
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F[idx].astype(np.uint32)))
        r = sc.cast_rays(o3d.core.Tensor(np.concatenate([O[live], D[live]], 1)))
        t = r['t_hit'].numpy().astype(np.float64); pid = r['primitive_ids'].numpy().astype(np.int64)
        li = np.nonzero(live)[0]
        ok = np.isfinite(t)
        h_ = np.where(ok, idx[np.where(ok, pid, 0)], 0)
        add = ok & (t - T0[li] <= fp[li]) & ((D[li] * Nf[h_]).sum(1) > 0) & ~kept[h_]
        if not add.any():
            break
        h = h_[add]
        owner[h] = who[li[add]]
        live = np.zeros(len(O), bool); live[li[add]] = True
    out = [np.nonzero(owner == gi)[0] for gi in range(len(groups))]
    print('prep6: glass closure %d -> %d faces in %d rounds (%.1fs)' % (sum(len(g) for g in groups), sum(len(g) for g in out), rounds, time.time() - t0_))
    return out


def build(scene_dir, faces, d):
    import imageio.v3 as iio
    import open3d as o3d
    from prep import camera_rays, code_interval
    t0 = time.time()
    os.makedirs(d, exist_ok=True)
    m = dict(np.load(os.path.join(scene_dir, 'lptk3', 'mesh.npz')))
    keep = np.ones(len(m['F']), bool); keep[faces] = False
    V, F = m['V'], m['F'][keep]
    np.savez(os.path.join(d, 'mesh.npz'), V=V, F=F, obj=m['obj'][keep], names=m['names'],
             **({'poly': m['poly'][keep]} if 'poly' in m else {}), Nf=m['Nf'][keep], Af=m['Af'][keep],
             base=np.nonzero(keep)[0], glass_faces=faces)
    cams = json.load(open(os.path.join(scene_dir, 'cameras.json')))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    names, c2ws, fid, pos, dist, lo, hi, sat = [], [], [], [], [], [], [], []
    for fr in cams['frames']:
        v = fr['view']
        img = iio.imread(os.path.join(scene_dir, 'images', v + '.png'))[..., :3]
        H, W = img.shape[:2]
        c2w = np.array(fr['transform_matrix'], np.float64)
        o, dd, f = camera_rays(c2w, W, H, cams['camera_angle_x'])
        hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, dd], -1).reshape(-1, 6).astype(np.float32)))
        t = hit['t_hit'].numpy().reshape(H, W)
        pid = hit['primitive_ids'].numpy().astype(np.int64).reshape(H, W)
        ok = np.isfinite(t)
        l, h = code_interval(img)
        names.append(v); c2ws.append(c2w)
        fid.append(np.where(ok, pid, -1).astype(np.int32))
        pos.append((o + dd * np.where(ok, t, 0)[..., None]).astype(np.float32))
        dist.append(np.where(ok, t, np.inf).astype(np.float32))
        lo.append(l.astype(np.float16)); hi.append(np.minimum(h, 65000).astype(np.float16)); sat.append((img >= 255).any(-1))
    np.savez(os.path.join(d, 'views.npz'), names=np.array(names), c2w=np.array(c2ws), K=f, W=W, H=H,
             fid=np.array(fid), pos=np.array(pos), dist=np.array(dist), lo=np.array(lo), hi=np.array(hi), sat=np.array(sat))
    print('prep6: glass set %s, %d faces dropped, %d views (%.1fs)' % (os.path.basename(d), len(faces), len(names), time.time() - t0))
