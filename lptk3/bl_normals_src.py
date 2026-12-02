"""Blender: all mesh objects of a scene as triangles in world space with the shading normal of every corner.
blender -b scene.blend --python bl_normals_src.py -- OUT.npz"""
import bpy, sys, numpy as np
out = sys.argv[sys.argv.index('--') + 1]
Vs, Ns = [], []
for ob in bpy.data.objects:
    if ob.type != 'MESH' or len(ob.data.polygons) == 0:
        continue
    me = ob.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tv = np.zeros(nt * 3, np.int32); me.loop_triangles.foreach_get('vertices', tv)
    tl = np.zeros(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', tl)
    co = np.zeros(len(me.vertices) * 3, np.float64); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    cn = np.zeros(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3).astype(np.float64)
    M = np.array(ob.matrix_world, np.float64); R = M[:3, :3]; Rn = np.linalg.inv(R).T
    Vw = co @ R.T + M[:3, 3]
    N = cn[tl.reshape(-1, 3)] @ Rn.T
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-30)
    Vs.append(Vw[tv.reshape(-1, 3)]); Ns.append(N.astype(np.float32))
V = np.concatenate(Vs); N = np.concatenate(Ns)
np.savez(out, V=V, N=N)
print('SRC %d objects, %d triangles -> %s' % (len(Vs), len(V), out))
