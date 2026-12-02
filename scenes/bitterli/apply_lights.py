"""The classroom's lighting: the lights of the experiments on the converted scene (which build_blend.py made without
lights). The scene's own lights are replaced by the list in LIGHTS_JSON (a sun, area lights, the world; each with
the energy and colour it had in the experiments), and the exposure of the photos is set.

    blender -b SCENE_WITHOUT_LIGHTS.blend --python apply_lights.py -- LIGHTS_JSON EXPOSURE OUT_BLEND"""
import os, sys, json
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blsettings, build_l3

lights, exposure, out = sys.argv[sys.argv.index('--') + 1:]
sc = bpy.context.scene
for o in [o for o in sc.objects if o.type == 'LIGHT']:
    bpy.data.objects.remove(o)
bg = build_l3.world_bg(sc)
bg.inputs['Color'].default_value = (0, 0, 0, 1)
for L in json.load(open(lights))['lights']:
    if L['type'] == 'WORLD':
        bg.inputs['Color'].default_value = (*L['color'], 1)
        bg.inputs['Strength'].default_value = L['energy']
    else:
        ob = build_l3.add_light(sc, L)
        ob.data.energy, ob.data.color = L['energy'], tuple(L['color'])
blsettings.apply(sc, samples=1024)
sc.view_settings.exposure = float(exposure)
bpy.ops.wm.save_as_mainfile(filepath=out, relative_remap=True)
print('LIGHTS_OK', len([o for o in sc.objects if o.type == 'LIGHT']))
