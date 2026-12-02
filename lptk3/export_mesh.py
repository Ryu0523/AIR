"""Blender side of lptk3 prep: dump the bare scene's geometry and cameras.

blender -b SCENE.blend --python export_mesh.py -- OUT.npz
OUT.npz: V (n,3) f64 world vertices, F (m,3) i32, obj (m,) i32 object index, names (k,) object names (geo_NNN).
"""
import sys
import bpy
import numpy as np

out = sys.argv[sys.argv.index('--') + 1]
dg = bpy.context.evaluated_depsgraph_get()
Vs, Fs, Os, Ps, names = [], [], [], [], []
nv = 0
for ob in sorted([o for o in bpy.context.scene.objects if o.type == 'MESH'], key=lambda o: o.name):
    me = ob.evaluated_get(dg).to_mesh()
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get('co', v)
    v = v.reshape(-1, 3)
    M = np.array(ob.matrix_world)
    v = v @ M[:3, :3].T + M[:3, 3]
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', t)
    t = t.reshape(-1, 3)
    pi = np.empty(len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get('polygon_index', pi)
    Ps.append(pi)
    Vs.append(v); Fs.append(t + nv); Os.append(np.full(len(t), len(names), np.int32)); names.append(ob.name)
    nv += len(v)
    ob.evaluated_get(dg).to_mesh_clear()
np.savez(out, V=np.concatenate(Vs), F=np.concatenate(Fs), obj=np.concatenate(Os), poly=np.concatenate(Ps), names=np.array(names))
print('mesh', nv, 'verts', sum(len(f) for f in Fs), 'tris', len(names), 'objects')
