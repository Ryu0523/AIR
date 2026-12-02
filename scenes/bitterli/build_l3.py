"""Harder GT lighting on a converted Bitterli scene, rendered by Cycles (benchmark side).

blender -b <agent scene.blend> --python-exit-code 1 --python build_l3.py -- design SCENE CFG OUT_BLEND OUT_JSON
blender -b <gt.blend> --python-exit-code 1 --python build_l3.py -- exposure
blender -b <gt.blend> --python-exit-code 1 --python build_l3.py -- detect OUT_JSON
blender -b <any.blend> --python-exit-code 1 --python build_l3.py -- set_exposure E
blender -b <gt.blend> --python-exit-code 1 --python build_l3.py -- add_heldout HELDOUT_JSON

design: adds the lights of CFG[SCENE] (see l3_lights.json) at 1 W white, renders them once as Cycles light groups
  (256 px wide, 512 spp), measures each light's mean luminance in the target view, and sets energies so that each
  light's share of the target-view luminance equals its 'share'. Colours from CCT (Planckian locus, Kang et al.
  2002 approximation, linear Rec.709, max channel 1). Saves OUT_BLEND and OUT_JSON (the GT light list).
exposure: same convention as the Mitsuba targets: lights and world hidden from the camera, the 99th percentile of the
  3x3-median-filtered per-pixel max channel maps to 1.0. Written into the file's view settings.
detect: full-resolution light-group render (2 seeds x 256 spp) with the GT energies; per light: share of the
  target-view luminance and the number of 16 px blocks whose 8-bit code (block mean, any channel) changes by at least
  one when the light is removed.
"""
import json
import math
import os
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blsettings  # noqa: E402

Y = np.array([0.2126, 0.7152, 0.0722])


def cct_rgb(T):
    T = float(T)
    if T < 4000:
        x = -0.2661239e9 / T ** 3 - 0.2343589e6 / T ** 2 + 0.8776956e3 / T + 0.179910
    else:
        x = -3.0258469e9 / T ** 3 + 2.1070379e6 / T ** 2 + 0.2226347e3 / T + 0.240390
    if T < 2222:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif T < 4000:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    X, Yv, Z = x / y, 1.0, (1 - x - y) / y
    rgb = np.array([3.2406 * X - 1.5372 * Yv - 0.4986 * Z, -0.9689 * X + 1.8758 * Yv + 0.0415 * Z,
                    0.0557 * X - 0.2040 * Yv + 1.0570 * Z])
    rgb = np.maximum(rgb, 0)
    return rgb / rgb.max()


def orient(d, xaxis=None):
    """Rotation matrix whose local -Z is d (and local X is xaxis projected, if given)."""
    z = -Vector(d).normalized()
    if xaxis is None:
        return z.to_track_quat('Z', 'Y').to_matrix()
    x = Vector(xaxis)
    x = (x - z * x.dot(z)).normalized()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed()


def add_light(scene, L):
    ld = bpy.data.lights.new(L['name'], L['type'])
    ld.energy = 1.0
    ld.color = (1, 1, 1)
    if L['type'] in ('POINT', 'SPOT'):
        ld.shadow_soft_size = float(L.get('radius', 0.0))
    if L['type'] == 'SPOT':
        ld.spot_size = math.radians(L['spot_size_deg'])
        ld.spot_blend = float(L.get('spot_blend', 0.15))
    if L['type'] == 'AREA':
        ld.shape = 'RECTANGLE'
        ld.size, ld.size_y = float(L['size'][0]), float(L['size'][1])
    if L['type'] == 'SUN':
        ld.angle = math.radians(L.get('angle_deg', 0.53))
    ob = bpy.data.objects.new(L['name'], ld)
    scene.collection.objects.link(ob)
    ob.visible_camera = bool(L.get('visible_camera', True))  # a light source looks bright when seen directly
    M = orient(L['dir'], L.get('xaxis')).to_4x4() if 'dir' in L else Matrix.Identity(4)
    M.translation = Vector(L.get('loc', (0, 0, 0)))
    ob.matrix_world = M
    return ob


def world_bg(scene):
    w = scene.world
    return next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')


def read_groups(path, groups):
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    out = {}
    i = 0
    while inp.seek_subimage(i, 0):
        spec = inp.spec()
        sub = spec.getattribute('name') or ''
        full = [c if '.' in c else f'{sub}.{c}' for c in spec.channelnames]
        a = np.asarray(inp.read_image(format='float'))
        if a.ndim == 2:
            a = a[..., None]
        for g in groups:
            tag = f'Combined_{g}.' if g else 'Combined.'  # '' = the full image (emissive surfaces included)
            idx = {f[-1]: j for j, f in enumerate(full) if tag in f + '.' and f.split(tag)[-1] in 'RGB'}
            if len(idx) == 3 and g not in out:
                out[g] = a[..., [idx['R'], idx['G'], idx['B']]].astype(np.float64)
        i += 1
    inp.close()
    miss = set(groups) - set(out)
    if miss:
        raise RuntimeError(f'missing light groups {sorted(miss)}')
    return out


def members_of(scene, names):
    """Light objects per GT light: a light object belongs to its 'gt_group' property (e.g. the points of one tube
    light), else to its own name."""
    out = {n: [] for n in names}
    for o in scene.objects:
        if o.type == 'LIGHT' or o.get('gt_light'):   # emissive meshes that are GT lights count as lights
            g = o.get('gt_group', o.name)
            if g in out:
                out[g].append(o.name)
    return out


def group_render(scene, names, width, spp, seeds=(1,)):
    """Light-group passes for the named lights (+ 'WORLD'), current energies/colours. Returns {name: (H,W,3)}."""
    vl = scene.view_layers[0]
    gname = {n: f'g{j:03d}' for j, n in enumerate(names)}
    members = members_of(scene, names)
    for n in names:
        if gname[n] not in vl.lightgroups:
            vl.lightgroups.add(name=gname[n])
        if n == 'WORLD':
            scene.world.lightgroup = gname[n]
        else:
            for m in members[n]:
                scene.objects[m].lightgroup = gname[n]
    W0, H0 = scene.render.resolution_x, scene.render.resolution_y
    blsettings.apply(scene, samples=spp)
    scene.render.resolution_x = width
    scene.render.resolution_y = int(round(width * H0 / W0))
    im = scene.render.image_settings
    im.media_type = 'MULTI_LAYER_IMAGE'
    im.file_format = 'OPEN_EXR_MULTILAYER'
    im.color_depth = '32'
    acc = None
    tmp = tempfile.mkdtemp(prefix='l3_')
    for s in seeds:
        scene.cycles.seed = s
        scene.render.filepath = os.path.join(tmp, f's{s}.exr')
        bpy.ops.render.render(write_still=True)
        g = read_groups(scene.render.filepath, list(gname.values()) + [''])
        cur = {n: g[gname[n]] for n in names}
        cur['__combined__'] = g['']
        acc = {n: v / len(seeds) for n, v in cur.items()} if acc is None else \
            {n: acc[n] + v / len(seeds) for n, v in cur.items()}
    scene.render.resolution_x, scene.render.resolution_y = W0, H0
    im.media_type = 'IMAGE'
    im.file_format, im.color_depth = 'PNG', '8'
    return acc


def design(scene_key, cfg_path, out_blend, out_json):
    cfg = json.load(open(cfg_path))[scene_key]
    sc = bpy.context.scene
    for o in [o for o in sc.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o)
    obs = [add_light(sc, L) for L in cfg['lights']]
    names = [o.name for o in obs]
    wspec = cfg.get('world')
    bg = world_bg(sc)
    if wspec:
        bg.inputs['Color'].default_value = (1, 1, 1, 1)
        bg.inputs['Strength'].default_value = 1.0
        names.append('WORLD')
    else:
        bg.inputs['Color'].default_value = (0, 0, 0, 1)
    passes = group_render(sc, names, 256, 512)
    specs = list(cfg['lights']) + ([dict(wspec, name='WORLD', type='WORLD')] if wspec else [])
    out = []
    for n, L in zip(names, specs):
        u = float((passes[n] @ Y).mean())  # luminance per 1 W white
        col = cct_rgb(L['cct'])
        lum_c = float(col @ Y)
        e = L['share'] / max(u, 1e-12) / lum_c  # energy * colour luminance gives the share
        if n == 'WORLD':
            bg.inputs['Color'].default_value = (*col, 1)
            bg.inputs['Strength'].default_value = e
        else:
            sc.objects[n].data.energy = e
            sc.objects[n].data.color = tuple(col)
        rec = dict(L)
        rec.update({'unit_luminance': u, 'energy': e, 'color': col.tolist()})
        if n != 'WORLD':
            M = sc.objects[n].matrix_world
            rec['direction'] = list((M.to_3x3() @ Vector((0, 0, -1))).normalized())
        out.append(rec)
    vl = sc.view_layers[0]
    for lg in list(vl.lightgroups):
        vl.lightgroups.remove(lg)
    for o in sc.objects:
        if o.type == 'LIGHT':
            o.lightgroup = ''
    sc.world.lightgroup = ''
    blsettings.apply(sc, samples=1024)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, relative_remap=True)
    json.dump({'scene': scene_key, 'lights': out}, open(out_json, 'w'), indent=1)
    print('DESIGN_OK', len(out))


def exposure_rule():
    sc = bpy.context.scene
    vis = {o.name: o.visible_camera for o in sc.objects if o.type == 'LIGHT' or o.get('gt_light')}
    wvis = sc.world.cycles_visibility.camera
    for o in sc.objects:
        if o.type == 'LIGHT' or o.get('gt_light'):
            o.visible_camera = False
    sc.world.cycles_visibility.camera = False
    W0, H0 = sc.render.resolution_x, sc.render.resolution_y
    blsettings.apply(sc, samples=512)
    sc.render.resolution_x, sc.render.resolution_y = 512, int(round(512 * H0 / W0))
    bpy.ops.render.render(write_still=False)
    tmp = os.path.join(tempfile.mkdtemp(prefix='l3e_'), 'e.exr')
    im = sc.render.image_settings
    im.file_format, im.color_depth = 'OPEN_EXR', '32'
    bpy.data.images['Render Result'].save_render(tmp, scene=sc)
    im.file_format, im.color_depth = 'PNG', '8'
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(tmp)
    a = np.asarray(inp.read_image(format='float'))[..., :3]
    inp.close()
    mx = a.max(axis=2)
    pad = np.pad(mx, 1, mode='edge')
    med = np.median(np.stack([pad[i:i + mx.shape[0], j:j + mx.shape[1]] for i in range(3) for j in range(3)]), axis=0)
    q = float(np.percentile(med, 99))
    e = -math.log2(q) if q > 0 else 0.0
    for o in sc.objects:
        if o.type == 'LIGHT' or o.get('gt_light'):
            o.visible_camera = vis[o.name]
    sc.world.cycles_visibility.camera = wvis
    sc.render.resolution_x, sc.render.resolution_y = W0, H0
    sc.view_settings.exposure = e
    bpy.ops.wm.save_mainfile()
    print('EXPOSURE_OK', json.dumps({'exposure': e, 'q99': q}))


def srgb8(lin, e):
    x = np.clip(lin * 2.0 ** e, 0, None)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0031308), 1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255)


def detect(out_json):
    sc = bpy.context.scene
    names = []
    for o in sc.objects:  # one entry per GT light (light objects sharing a 'gt_group' count as one)
        if (o.type == 'LIGHT' or o.get('gt_light')) and not o.hide_render and o.get('gt_group', o.name) not in names:
            names.append(o.get('gt_group', o.name))
    bg = world_bg(sc)
    if bg.inputs['Strength'].default_value > 0 and (bg.inputs['Color'].is_linked or max(bg.inputs['Color'].default_value[:3]) > 0):
        names.append('WORLD')
    e = sc.view_settings.exposure
    P = group_render(sc, names, sc.render.resolution_x, 256, seeds=(11, 12))
    tot = P.pop('__combined__')  # full image: lights + emissive surfaces
    s = max(2, int(round(sc.render.resolution_x / 64)))
    H, W = tot.shape[:2]
    h, w = H // s, W // s

    def blk(a):
        return a[:h * s, :w * s].reshape(h, s, w, s, 3).mean(axis=(1, 3))
    Bt = blk(tot)
    ct = srgb8(Bt, e)
    lum_tot = float((tot @ Y).mean())
    res = []
    for n in names:
        c = srgb8(Bt - blk(P[n]), e)
        changed = int((np.abs(ct - c).max(axis=2) >= 1).sum())
        res.append({'name': n, 'share': float((P[n] @ Y).mean()) / lum_tot, 'blocks_changed': changed,
                    'blocks_changed_frac': changed / (h * w)})
        print('DETECT', json.dumps(res[-1]))
    json.dump({'block_px': s, 'blocks': h * w, 'lights': res}, open(out_json, 'w'), indent=1)


def set_exposure(E):
    bpy.context.scene.view_settings.exposure = float(E)
    bpy.ops.wm.save_mainfile()
    print('SET_EXPOSURE_OK', E)


def add_heldout(path):
    hc = json.load(open(path))
    sc = bpy.context.scene
    cd = sc.camera.data.copy()
    # stored by heldout_cam.py; older files: the same rule (image-plane width x 1.4)
    cd.angle = hc['camera']['angle'] if 'camera' in hc else 2 * math.atan(1.4 * math.tan(sc.camera.data.angle / 2))
    ob = bpy.data.objects.get('Heldout') or bpy.data.objects.new('Heldout', cd)
    if ob.name not in sc.collection.objects:
        sc.collection.objects.link(ob)
    ob.data = cd
    ob.matrix_world = Matrix(hc['chosen']['matrix'])
    bpy.ops.wm.save_mainfile()
    print('HELDOUT_ADDED')


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]
    if a[0] == 'design':
        design(a[1], a[2], a[3], a[4])
    elif a[0] == 'exposure':
        exposure_rule()
    elif a[0] == 'detect':
        detect(a[1])
    elif a[0] == 'set_exposure':
        set_exposure(a[1])
    elif a[0] == 'add_heldout':
        add_heldout(a[1])
