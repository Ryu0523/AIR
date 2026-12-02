"""One merged mesh for the no-tool baseline (STEP22, user 11-06: merge, exact geometry, give the agent no information):
every mesh of the bare scene joined into one object 'room' with its geometry unchanged; no names, no materials, no UV
layouts (their islands would outline the original objects), no other attributes. Cameras kept.
blender -b BARE/scene.blend --python make_merged.py -- OUT_DIR"""
import sys, os, time, bpy
argv = sys.argv[sys.argv.index('--') + 1:]
out = argv[0]
os.makedirs(out, exist_ok=True)
t0 = time.time()
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
nf0 = sum(len(o.data.polygons) for o in meshes)
for o in bpy.data.objects:
    o.select_set(False)
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.join()
room = bpy.context.view_layer.objects.active
room.name = 'room'; room.data.name = 'room'
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
me = room.data
while len(me.uv_layers):
    me.uv_layers.remove(me.uv_layers[0])
me.materials.clear()
keep = {'position', '.edge_verts', '.corner_vert', '.corner_edge', 'sharp_face', 'custom_normal', 'sharp_edge'}
for a in list(me.attributes):
    if a.name not in keep and not a.name.startswith('.'):
        try: me.attributes.remove(a)
        except Exception: pass
for vg in list(room.vertex_groups):
    room.vertex_groups.remove(vg)
for c in list(bpy.data.collections):
    pass
bpy.ops.outliner.orphans_purge(do_recursive=True) if hasattr(bpy.ops.outliner, 'orphans_purge') else None
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, 'scene.blend'))
names = sorted(o.name for o in bpy.data.objects if o.type == 'MESH')
print('MERGED: %d objects / %d faces -> %s / %d faces; attributes %s; %.0fs' % (
    len(meshes), nf0, names, len(me.polygons), [a.name for a in me.attributes], time.time() - t0))
