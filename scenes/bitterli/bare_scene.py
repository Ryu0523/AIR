"""Bare scene for the no-tool agent trial (STEP6_GT_GEOMETRY.md): GT geometry only, no materials, no lights.

blender -b GT.blend --python bare_scene.py -- OUT_DIR DATA_DIR
  GT.blend  the GT Blender scene (geometry is the method input since the 11-02 pivot; its materials and lights are not)
  DATA_DIR  the multi-view render folder (transforms_train.json, images/)
Writes OUT_DIR/scene.blend and copies the training photos to OUT_DIR/images (held-out views are not copied).

- Every render-visible mesh instance becomes its own object 'geo_NNN' (world-space mesh, modifiers applied, shading
  normals and UVs kept). Material slots, original names, lights, emitters and the world are removed: names and
  materials would tell which faces are glass or lamps.
- One camera per training view ('cam_<view>'), from transforms_train.json.
- World: black, strength 0. Render: Cycles on OptiX, 640x360, view transform Standard, exposure 0, gamma 1.
"""
import sys, os, json, shutil
import bpy

argv = sys.argv[sys.argv.index('--') + 1:]
out, data = argv[0], argv[1]
os.makedirs(os.path.join(out, 'images'), exist_ok=True)
sc = bpy.context.scene
for o in sc.objects:  # background depsgraph follows viewport visibility: make it follow render visibility
    o.hide_viewport = o.hide_render
    try:
        o.hide_set(o.hide_render)
    except RuntimeError:
        pass
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()

meshes = []
for inst in dg.object_instances:
    ob = inst.object
    if ob.type != 'MESH':
        continue
    me = bpy.data.meshes.new_from_object(ob, preserve_all_data_layers=False, depsgraph=dg)
    if len(me.polygons) == 0:
        bpy.data.meshes.remove(me)
        continue
    me.transform(inst.matrix_world.copy())
    me.materials.clear()
    meshes.append(me)

# drop everything else
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
for coll in (bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.images, bpy.data.node_groups,
             bpy.data.textures, bpy.data.worlds, bpy.data.particles):
    for b in list(coll):
        coll.remove(b)
keep = set(m.name for m in meshes)
for m in list(bpy.data.meshes):
    if m.name not in keep:
        bpy.data.meshes.remove(m)
for c in list(sc.collection.children):
    bpy.data.collections.remove(c)

nf = 0
for i, me in enumerate(meshes):
    me.name = f'geo_{i:03d}'
    ob = bpy.data.objects.new(f'geo_{i:03d}', me)
    sc.collection.objects.link(ob)
    nf += len(me.polygons)

tr = json.load(open(os.path.join(data, 'transforms_train.json')))
from mathutils import Matrix
for f in tr['frames']:
    v = os.path.basename(f['file_path'])
    cd = bpy.data.cameras.new('cam_' + v)
    cd.sensor_fit = 'HORIZONTAL'
    cd.angle = tr['camera_angle_x']
    co = bpy.data.objects.new('cam_' + v, cd)
    co.matrix_world = Matrix(f['transform_matrix'])
    sc.collection.objects.link(co)
    shutil.copy(os.path.join(data, f['file_path'] + '.png'), os.path.join(out, 'images', v + '.png'))
sc.camera = bpy.data.objects['cam_' + os.path.basename(tr['frames'][0]['file_path'])]

w = bpy.data.worlds.new('World')
sc.world = w
w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
bg.inputs['Color'].default_value = (0, 0, 0, 1)
bg.inputs['Strength'].default_value = 0.0

sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.get_devices()
for d in prefs.devices:
    d.use = (d.type == 'OPTIX')
sc.cycles.device = 'GPU'
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 640, 360, 100
sc.view_settings.view_transform = 'Standard'
sc.view_settings.look = 'None'
sc.view_settings.exposure = 0.0
sc.view_settings.gamma = 1.0
sc.cycles.samples = 128
json.dump({'camera_angle_x': tr['camera_angle_x'],
           'frames': [{'view': os.path.basename(f['file_path']), 'transform_matrix': f['transform_matrix']}
                      for f in tr['frames']]},
          open(os.path.join(out, 'cameras.json'), 'w'), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, 'scene.blend'))
print('saved', os.path.join(out, 'scene.blend'), len(meshes), 'objects', nf, 'faces', len(tr['frames']), 'cameras')
