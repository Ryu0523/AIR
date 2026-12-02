"""Stitch the merged mesh where its surfaces touch or cut through each other (STEP22, user 11-06: give no part
information, change no geometry): Blender's exact "Intersect (Knife)" of the whole mesh with itself cuts faces along
every intersection and contact line and keeps the cuts connected; nothing is moved or deleted. Writes the stitched
scene.blend and V/F as npz for the component check.
blender -b IN/scene.blend --python stitch.py -- OUT_DIR"""
import sys, os, time, bpy, bmesh
import numpy as np
argv = sys.argv[sys.argv.index('--') + 1:]
out = argv[0]; os.makedirs(out, exist_ok=True)
room = bpy.data.objects['room']
for o in bpy.data.objects:
    o.select_set(o == room)
bpy.context.view_layer.objects.active = room

def dump(tag):
    me = room.data
    V = np.empty(len(me.vertices) * 3, np.float64); me.vertices.foreach_get('co', V)
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get('vertices', T)
    np.savez_compressed(os.path.join(out, 'mesh_%s.npz' % tag), V=V.reshape(-1, 3), F=T.reshape(-1, 3))
    return len(me.vertices), len(me.polygons)

nv0, nf0 = dump('before')
t0 = time.time()
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.intersect(mode='SELECT', separate_mode='NONE', solver='EXACT')
bpy.ops.object.mode_set(mode='OBJECT')
t1 = time.time()
nv1, nf1 = dump('after')
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, 'scene.blend'))
print('STITCH: %d verts / %d faces -> %d verts / %d faces in %.0fs' % (nv0, nf0, nv1, nf1, t1 - t0), flush=True)
