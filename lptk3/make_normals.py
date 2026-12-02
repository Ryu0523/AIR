"""Scene preparation (optional, after prep.py): the shading normals of the geometry, for curved surfaces.

    python make_normals.py SCENE_DIR [SOURCE_BLEND]   ->  SCENE_DIR/lptk3/normals.npz (N: faces x 3 x 3, the order of mesh.npz)

Without this file the tools use each triangle's flat normal, and a curved surface is lit and rendered as its facets.
SOURCE_BLEND: the file whose corner normals are the right ones (default: SCENE_DIR/scene.blend). Give another file when
scene.blend was made from it by an operation that recomputes normals (joining and welding objects, for example):
every corner of every triangle of the scene, moved a thousandth of the way to its triangle's centre, takes the normal
of the source surface at that point (the closest source triangle, its corner normals at the point's barycentric
weights). A corner with no source triangle in its own plane there keeps the flat triangle's normal."""
import sys, os, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = (os.environ.get('LP_BLENDER') or __import__('shutil').which('blender')
           or r'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')      # the Blender program: set LP_BLENDER
import numpy as np, open3d as o3d
sd = os.path.abspath(sys.argv[1])
t0 = time.time()
src = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(sd, 'scene.blend')
tmp = os.path.join(sd, 'lptk3', 'normals_src.npz')
if not os.path.exists(tmp):
    r = subprocess.run([BLENDER, '-b', src, '--python', os.path.join(HERE, 'bl_normals_src.py'), '--', tmp], capture_output=True, text=True)
    print([l for l in r.stdout.splitlines() if l.startswith('SRC')] or r.stdout[-400:] + r.stderr[-400:], flush=True)
z = np.load(tmp); Vs, Nsrc = z['V'], z['N'].astype(np.float64)
m = np.load(os.path.join(sd, 'lptk3', 'mesh.npz')); V, F, Nf, Af = m['V'].astype(np.float64), m['F'], m['Nf'].astype(np.float64), m['Af']
print('source %d triangles, stitched %d triangles (%.0f s)' % (len(Vs), len(F), time.time() - t0), flush=True)
sc = o3d.t.geometry.RaycastingScene()
sc.add_triangles(o3d.core.Tensor(Vs.reshape(-1, 3).astype(np.float32)), o3d.core.Tensor(np.arange(len(Vs) * 3, dtype=np.uint32).reshape(-1, 3)))
e1 = Vs[:, 1] - Vs[:, 0]; e2 = Vs[:, 2] - Vs[:, 0]
ng = np.cross(e1, e2); ng /= np.maximum(np.linalg.norm(ng, axis=1, keepdims=True), 1e-30)       # the source triangles' own normals
P = V[F]                                                    # (nF, 3, 3)
C = P.mean(1, keepdims=True)
Q = (P + 1e-3 * (C - P)).reshape(-1, 3)
out = np.repeat(Nf[:, None, :], 3, 1).reshape(-1, 3).copy()
ok_all = np.zeros(len(Q), bool); flip = 0
size = np.sqrt(np.maximum(Af, 1e-30))
for a in range(0, len(Q), 3_000_000):
    b = min(a + 3_000_000, len(Q))
    r = sc.compute_closest_points(o3d.core.Tensor(Q[a:b].astype(np.float32)))
    pid = r['primitive_ids'].numpy().astype(np.int64); uv = r['primitive_uvs'].numpy().astype(np.float64); cp = r['points'].numpy().astype(np.float64)
    f = np.arange(a, b) // 3
    dist = np.linalg.norm(cp - Q[a:b], axis=1)
    dot = (ng[pid] * Nf[f]).sum(1)
    # in the plane of its own triangle: closer than a thousandth of the triangle's size, and the two planes parallel
    ok = (dist <= 1e-3 * size[f] + 1e-6) & (np.abs(dot) >= 1 - 1e-4)
    w0 = 1 - uv.sum(1)
    N = w0[:, None] * Nsrc[pid, 0] + uv[:, :1] * Nsrc[pid, 1] + uv[:, 1:] * Nsrc[pid, 2]
    N *= np.sign(dot)[:, None]                              # a source triangle wound the other way: the stitched face's side
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    out[a:b][ok] = N[ok]; ok_all[a:b] = ok; flip += int((ok & (dot < 0)).sum())
out = out.reshape(-1, 3, 3).astype(np.float32)
c = (out.astype(np.float64) * Nf[:, None, :]).sum(-1)
okf = ok_all.reshape(-1, 3)
print('%s: corners %d; with a source normal %.2f%% (by area of their faces %.2f%%); source wound the other way %d' % (os.path.basename(sd), len(Q), 100 * ok_all.mean(), 100 * (Af * okf.mean(1)).sum() / Af.sum(), flip))
print('   corners more than 1 deg off their face normal %.1f%%, more than 20 deg %.1f%%, to the other side %.3f%%' % (100 * (c < np.cos(np.radians(1))).mean(), 100 * (c < np.cos(np.radians(20))).mean(), 100 * (c < 0).mean()))
p = os.path.join(sd, 'lptk3', 'normals.npz')
if os.path.exists(p):
    os.replace(p, p + '.stitched_wrong')
np.savez_compressed(p, N=out)
print('wrote %s (%.0f s)' % (p, time.time() - t0))
os._exit(0)
