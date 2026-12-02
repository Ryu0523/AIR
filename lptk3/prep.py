"""lptk3 prep (once per scene, before the agent starts): geometry, camera-ray maps and decoded photos.

python prep.py SCENE_DIR
  SCENE_DIR: a bare scene folder (bare_scene.py): scene.blend, cameras.json, images/vNNNN.png
Writes SCENE_DIR/lptk3/:
  mesh.npz   V, F, obj, names, face normals Nf, face areas Af
  views.npz  per view (all training views, stacked): fid (int32, -1 = no surface), pos (f32, world hit point),
             dist (f32, ray length), lo / hi (f16, linear radiance interval of the 8-bit code, sRGB decode, exposure 0),
             sat (bool, any channel at code 255), plus K (focal px), c2w, names
The camera rays go through pixel centres (Blender convention: x right, y up, camera looks along -z).
"""
import os, sys, json, math, subprocess, time
import numpy as np
import imageio.v3 as iio
import open3d as o3d

BLENDER = (os.environ.get('LP_BLENDER') or __import__('shutil').which('blender')
           or r'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')      # the Blender program: set LP_BLENDER
HERE = os.path.dirname(os.path.abspath(__file__))


def srgb_decode(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def code_interval(img8):
    """8-bit code -> linear interval [lo, hi] (code +- 1/2; code 255: hi = inf)."""
    c = img8.astype(np.float64)
    lo = srgb_decode(np.clip((c - 0.5) / 255, 0, 1))
    hi = np.where(img8 >= 255, np.inf, srgb_decode(np.clip((c + 0.5) / 255, 0, 1)))
    return lo, hi


def camera_rays(c2w, W, H, fov_x):
    f = 0.5 * W / math.tan(0.5 * fov_x)
    j, i = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing='ij')
    d = np.stack([(i - W / 2) / f, -(j - H / 2) / f, -np.ones_like(i)], -1) @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(c2w[:3, 3], d.shape)
    return o, d, f


def main(sd, exclude=()):
    """exclude: names of objects declared transparent (glass): they are left out of the ray caster (camera rays and
    light pass through them); everything goes to SCENE_DIR/lptk3/glass_<hash>/"""
    out = os.path.join(sd, 'lptk3')
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    mp = os.path.join(out, 'mesh.npz')
    if not os.path.exists(mp):
        r = subprocess.run([BLENDER, '-b', os.path.join(sd, 'scene.blend'), '--python', os.path.join(HERE, 'export_mesh.py'),
                            '--', mp], capture_output=True, text=True)
        print([l for l in r.stdout.splitlines() if l.startswith('mesh')])
    m = dict(np.load(mp))
    V, F = m['V'], m['F']
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    cr = np.cross(e1, e2)
    Af = 0.5 * np.linalg.norm(cr, axis=1)
    Nf = cr / np.maximum(2 * Af, 1e-30)[:, None]
    np.savez(mp, **{k: m[k] for k in ('V', 'F', 'obj', 'names', 'poly') if k in m}, Nf=Nf.astype(np.float32), Af=Af)
    print('mesh: %d tris, %d objects (%.1fs)' % (len(F), len(m['names']), time.time() - t0))

    if exclude:
        import hashlib
        names_ = [str(x) for x in m['names']]
        ex = [names_.index(e) for e in exclude]
        keep = ~np.isin(m['obj'], ex)
        out = os.path.join(out, 'glass_' + hashlib.md5(json.dumps(sorted(exclude)).encode()).hexdigest()[:10])
        os.makedirs(out, exist_ok=True)
        F = F[keep]
        np.savez(os.path.join(out, 'mesh.npz'), V=V, F=F, obj=m['obj'][keep], names=m['names'], poly=m['poly'][keep],
                 Nf=Nf[keep].astype(np.float32), Af=Af[keep], glass=np.array(exclude))
    cams = json.load(open(os.path.join(sd, 'cameras.json')))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    names, c2ws = [], []
    fid, pos, dist, lo, hi, sat = [], [], [], [], [], []
    for fr in cams['frames']:
        v = fr['view']
        img = iio.imread(os.path.join(sd, 'images', v + '.png'))[..., :3]
        H, W = img.shape[:2]
        c2w = np.array(fr['transform_matrix'], np.float64)
        o, d, f = camera_rays(c2w, W, H, cams['camera_angle_x'])
        rays = np.concatenate([o, d], -1).reshape(-1, 6).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit['t_hit'].numpy().reshape(H, W)
        pid = hit['primitive_ids'].numpy().astype(np.int64).reshape(H, W)
        ok = np.isfinite(t)
        pid = np.where(ok, pid, -1).astype(np.int32)
        p = (o + d * np.where(ok, t, 0)[..., None]).astype(np.float32)
        l, h = code_interval(img)
        names.append(v); c2ws.append(c2w)
        fid.append(pid); pos.append(p); dist.append(np.where(ok, t, np.inf).astype(np.float32))
        lo.append(l.astype(np.float16)); hi.append(np.minimum(h, 65000).astype(np.float16)); sat.append((img >= 255).any(-1))
    np.savez(os.path.join(out, 'views.npz'), names=np.array(names), c2w=np.array(c2ws), K=f, W=W, H=H,
             fid=np.array(fid), pos=np.array(pos), dist=np.array(dist), lo=np.array(lo), hi=np.array(hi), sat=np.array(sat))
    print('views: %d x %dx%d (%.1fs)' % (len(names), W, H, time.time() - t0))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
