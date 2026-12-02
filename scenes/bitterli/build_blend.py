"""Build a Blender (Cycles) scene from a Bitterli Mitsuba-3 XML.

Run:  blender -b --factory-startup --python build_blend.py -- config.json

config.json keys
  xml            path to scene_v3.xml
  out_blend      output .blend
  mode           "agent" (no lights, black world) or "gt" (adds GT lights)
  exclude        list of shape ids / indices to drop (method_exclude)
  drop_emitters  true: drop every shape with an area emitter (always true for agent)
  exposure       Standard view transform exposure (stops)
  res            [W, H]
  tex_dir        folder to copy textures into (blend references them relatively)
  gt_lights      (gt mode) list of extra light dicts, see add_gt_light()
  keep_emitters  (gt mode) true: original emitter shapes become mesh emitters
  envmap         (gt mode) true: original envmap becomes the world
  cameras        {name: 4x4 Blender world matrix} extra cameras (gt mode)
  render         {samples, ...} render settings overrides
  report         path to write a JSON build report (materials, flags)

Coordinate convention: Mitsuba is Y-up, Blender Z-up.
  p_blender = C @ p_mitsuba,  C = (x, y, z) -> (x, -z, y)
"""
import bpy
import bmesh
import json
import math
import os
import shutil
import sys
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mixml  # noqa: E402

C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
CINV = C.inverted()

REPORT = {'flags': [], 'materials': {}, 'shapes_kept': 0, 'shapes_dropped': [], 'emitters': []}


def flag(msg):
    if msg not in REPORT['flags']:
        REPORT['flags'].append(msg)
        print('FLAG', msg)


def M(m):
    return Matrix([list(r) for r in m])


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


# ----------------------------------------------------------------- textures

_TEX_CACHE = {}


def load_image(path_abs, tex_dir, colorspace='sRGB'):
    key = (path_abs, colorspace)
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]
    src = path_abs
    if tex_dir:
        os.makedirs(tex_dir, exist_ok=True)
        base = os.path.basename(path_abs).replace(' ', '_')
        dst = os.path.join(tex_dir, base)
        if not os.path.exists(dst):
            shutil.copy2(path_abs, dst)
        src = dst
    img = bpy.data.images.load(src, check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        img.colorspace_settings.name = 'Linear Rec.709'
    _TEX_CACHE[key] = img
    return img


class NB:
    """Small node-building helper around a material node tree."""

    def __init__(self, nt, tex_dir):
        self.nt = nt
        self.tex_dir = tex_dir
        self.x = -600

    def node(self, t, **kw):
        n = self.nt.nodes.new(t)
        n.location = (self.x, 0)
        self.x -= 10
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def tex(self, td):
        """texture dict -> Color output socket."""
        if td.get('type') != 'bitmap':
            flag(f"texture type {td.get('type')} unsupported, using grey")
            n = self.node('ShaderNodeRGB')
            n.outputs[0].default_value = (0.5, 0.5, 0.5, 1)
            return n.outputs[0]
        raw = td.get('raw', False)
        img = load_image(td['filename_abs'], self.tex_dir, 'Non-Color' if raw else 'sRGB')
        n = self.node('ShaderNodeTexImage')
        n.image = img
        n.interpolation = 'Closest' if td.get('filter_type') == 'nearest' else 'Linear'
        if td.get('wrap_mode') == 'clamp':
            n.extension = 'EXTEND'
        elif td.get('wrap_mode') == 'mirror':
            n.extension = 'MIRROR'
        if 'to_uv' in td:
            flag('texture to_uv transform ignored')
        return n.outputs['Color']

    def set_color(self, sock, v, default):
        if v is None:
            v = default
        if isinstance(v, dict):
            self.link(self.tex(v), sock)
        else:
            if isinstance(v, (int, float)):
                v = [v, v, v]
            sock.default_value = (v[0], v[1], v[2], 1.0)

    def scalar(self, v, default):
        """value (float / rgb / texture) -> (socket or None, float)."""
        if v is None:
            return None, default
        if isinstance(v, dict):
            c = self.tex(v)
            bw = self.node('ShaderNodeRGBToBW')
            self.link(c, bw.inputs['Color'])
            return bw.outputs['Val'], None
        if isinstance(v, list):
            return None, lum(v)
        return None, float(v)


def fresnel_diffuse_reflectance(eta):
    """Mitsuba's fit for the hemispherically averaged dielectric Fresnel reflectance."""
    if eta < 1:
        return -1.4399 * eta * eta + 0.7099 * eta + 0.6681 + 0.0636 / eta
    inv = 1.0 / eta
    return (0.919317 - 3.4793 * inv + 6.75335 * inv ** 2 - 7.80989 * inv ** 3
            + 4.98554 * inv ** 4 - 1.36881 * inv ** 5)


def conductor_f0(b):
    mat = b.get('material', None)
    eta, k = b.get('eta'), b.get('k')
    if eta is None or k is None:
        table = {'none': (1, 1, 1), 'Ag': (0.97, 0.96, 0.91), 'Al': (0.91, 0.92, 0.92),
                 'Au': (1.0, 0.78, 0.34), 'Cu': (0.96, 0.64, 0.54), 'Cr': (0.55, 0.56, 0.55),
                 'Fe': (0.56, 0.57, 0.58), 'Ti': (0.54, 0.50, 0.46)}
        if mat is None:
            mat = 'none'
        if mat not in table:
            flag(f'conductor material {mat} not in table, using Al')
        return list(table.get(mat, table['Al']))
    if isinstance(eta, (int, float)):
        eta = [eta] * 3
    if isinstance(k, (int, float)):
        k = [k] * 3
    return [((n - 1) ** 2 + kk ** 2) / ((n + 1) ** 2 + kk ** 2) for n, kk in zip(eta, k)]


def build_material(bsdf, name, tex_dir, medium=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    nb = NB(nt, tex_dir)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (300, 0)
    p = nt.nodes.new('ShaderNodeBsdfPrincipled')
    p.location = (0, 0)
    nt.links.new(p.outputs[0], out.inputs['Surface'])
    I = p.inputs

    opacity = None
    bump = None
    b = bsdf
    chain = []
    while b is not None and b.get('type') in ('twosided', 'mask', 'bumpmap', 'normalmap'):
        chain.append(b['type'])
        if b['type'] == 'mask':
            opacity = b.get('opacity', 0.5)
        elif b['type'] == 'bumpmap':
            bump = (b.get('map') or next((c for c in b.get('children', []) if c['kind'] == 'texture'), None),
                    b.get('scale', 1.0))
        elif b['type'] == 'normalmap':
            flag('normalmap ignored')
        b = b.get('bsdf')
    if b is None:
        b = {'type': 'diffuse'}
    t = b['type']
    chain.append(t)
    REPORT['materials'][name] = '/'.join(chain)

    I['Diffuse Roughness'].default_value = 0.0
    I['Metallic'].default_value = 0.0
    if t == 'diffuse':
        nb.set_color(I['Base Color'], b.get('reflectance'), 0.5)
        I['Specular IOR Level'].default_value = 0.0
        I['Roughness'].default_value = 1.0
    elif t in ('plastic', 'roughplastic'):
        # Mitsuba's (rough)plastic scales the diffuse layer by 1/eta^2 and
        # divides by (1 - R*Fdr) (nonlinear) or (1 - Fdr) (linear), where Fdr is
        # the internal diffuse Fresnel reflectance. Fold that into Base Color.
        eta = b.get('int_ior', 1.49) / b.get('ext_ior', 1.000277)
        fdr = fresnel_diffuse_reflectance(1.0 / eta)
        # Mitsuba also multiplies the diffuse layer by (1 - F(theta_i)) on the incident side; Principled only
        # attenuates by the outgoing side's specular layer. The cosine-weighted mean of (1 - F) is 1 - Fdr_ext.
        k = (1.0 - fresnel_diffuse_reflectance(eta)) / (eta * eta)
        nonlin = bool(b.get('nonlinear', False))
        dr = b.get('diffuse_reflectance', 0.5)
        if isinstance(dr, dict):
            c = nb.tex(dr)
            if nonlin:
                m1 = nb.node('ShaderNodeVectorMath', operation='MULTIPLY')
                nt.links.new(c, m1.inputs[0]); m1.inputs[1].default_value = (fdr, fdr, fdr)
                s1 = nb.node('ShaderNodeVectorMath', operation='SUBTRACT')
                s1.inputs[0].default_value = (1, 1, 1); nt.links.new(m1.outputs[0], s1.inputs[1])
                m2 = nb.node('ShaderNodeVectorMath', operation='MULTIPLY')
                nt.links.new(c, m2.inputs[0]); m2.inputs[1].default_value = (k, k, k)
                d1 = nb.node('ShaderNodeVectorMath', operation='DIVIDE')
                nt.links.new(m2.outputs[0], d1.inputs[0]); nt.links.new(s1.outputs[0], d1.inputs[1])
                nt.links.new(d1.outputs[0], I['Base Color'])
            else:
                m2 = nb.node('ShaderNodeVectorMath', operation='MULTIPLY')
                nt.links.new(c, m2.inputs[0]); f = k / (1 - fdr); m2.inputs[1].default_value = (f, f, f)
                nt.links.new(m2.outputs[0], I['Base Color'])
        else:
            if isinstance(dr, (int, float)):
                dr = [dr] * 3
            if nonlin:
                rr = [min(1.0, k * r / (1 - fdr * r)) for r in dr]
            else:
                rr = [min(1.0, k * r / (1 - fdr)) for r in dr]
            I['Base Color'].default_value = (rr[0], rr[1], rr[2], 1)
        I['IOR'].default_value = eta
        I['Specular IOR Level'].default_value = 0.5
        sr = b.get('specular_reflectance', 1.0)
        if isinstance(sr, list):
            I['Specular Tint'].default_value = (sr[0], sr[1], sr[2], 1)
        elif isinstance(sr, (int, float)) and sr != 1.0:
            I['Specular Tint'].default_value = (sr, sr, sr, 1)
        I['Roughness'].default_value = math.sqrt(b.get('alpha', 0.1)) if t == 'roughplastic' else 0.0
    elif t in ('conductor', 'roughconductor'):
        f0 = conductor_f0(b)
        sr = b.get('specular_reflectance', 1.0)
        if isinstance(sr, dict):
            flag('textured conductor specular_reflectance -> mean')
            sr = 1.0
        if isinstance(sr, (int, float)):
            sr = [sr] * 3
        I['Metallic'].default_value = 1.0
        I['Base Color'].default_value = (f0[0] * sr[0], f0[1] * sr[1], f0[2] * sr[2], 1)
        I['Roughness'].default_value = math.sqrt(b.get('alpha', 0.1)) if t == 'roughconductor' else 0.0
    elif t in ('dielectric', 'roughdielectric', 'thindielectric'):
        I['Transmission Weight'].default_value = 1.0
        I['IOR'].default_value = b.get('int_ior', 1.5046) / b.get('ext_ior', 1.000277)
        I['Specular IOR Level'].default_value = 0.5
        st = b.get('specular_transmittance', 1.0)
        nb.set_color(I['Base Color'], st, 1.0)
        I['Roughness'].default_value = math.sqrt(b.get('alpha', 0.1)) if t == 'roughdielectric' else 0.0
        if t == 'thindielectric':
            I['Thin Wall'].default_value = True
    else:
        flag(f'bsdf type {t} unsupported -> grey diffuse')
        I['Base Color'].default_value = (0.5, 0.5, 0.5, 1)
        I['Specular IOR Level'].default_value = 0.0

    if opacity is not None:
        s, v = nb.scalar(opacity, 1.0)
        if s is not None:
            nt.links.new(s, I['Alpha'])
        else:
            I['Alpha'].default_value = v
    if bump is not None and bump[0] is not None:
        c = nb.tex(bump[0])
        bw = nb.node('ShaderNodeRGBToBW')
        nt.links.new(c, bw.inputs['Color'])
        bn = nb.node('ShaderNodeBump')
        bn.inputs['Strength'].default_value = 1.0
        bn.inputs['Distance'].default_value = float(bump[1])
        nt.links.new(bw.outputs['Val'], bn.inputs['Height'])
        nt.links.new(bn.outputs['Normal'], I['Normal'])
    if medium is not None:
        add_medium(nt, medium, out)
    return mat


def add_medium(nt, med, out):
    if med.get('type') != 'homogeneous':
        flag(f"medium {med.get('type')} unsupported")
        return
    sig = med.get('sigma_t', [1, 1, 1])
    if isinstance(sig, (int, float)):
        sig = [sig] * 3
    alb = med.get('albedo', [0.75, 0.75, 0.75])
    if isinstance(alb, (int, float)):
        alb = [alb] * 3
    sc = med.get('scale', 1.0)
    sa = [s * sc * (1 - a) for s, a in zip(sig, alb)]
    ss = [s * sc * a for s, a in zip(sig, alb)]
    vols = []
    if max(sa) > 0:
        d = max(sa)
        n = nt.nodes.new('ShaderNodeVolumeAbsorption')
        n.inputs['Density'].default_value = d
        n.inputs['Color'].default_value = (1 - sa[0] / d, 1 - sa[1] / d, 1 - sa[2] / d, 1)
        vols.append(n.outputs[0])
    if max(ss) > 0:
        d = max(ss)
        n = nt.nodes.new('ShaderNodeVolumeScatter')
        n.inputs['Density'].default_value = d
        n.inputs['Color'].default_value = (ss[0] / d, ss[1] / d, ss[2] / d, 1)
        vols.append(n.outputs[0])
        flag('scattering medium approximated with Volume Scatter')
    if not vols:
        return
    v = vols[0]
    if len(vols) == 2:
        a = nt.nodes.new('ShaderNodeAddShader')
        nt.links.new(vols[0], a.inputs[0])
        nt.links.new(vols[1], a.inputs[1])
        v = a.outputs[0]
    nt.links.new(v, out.inputs['Volume'])


def add_front_emission(mat, radiance):
    """Make an existing material also emit `radiance` from its front side (lights-on lit meshes keep their BSDF)."""
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    surf = out.inputs['Surface'].links[0].from_socket
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (radiance[0], radiance[1], radiance[2], 1)
    em.inputs['Strength'].default_value = 1.0
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    mix = nt.nodes.new('ShaderNodeMixShader')  # backfacing -> second input (unconnected = no emission)
    nt.links.new(geo.outputs['Backfacing'], mix.inputs['Factor'])
    nt.links.new(em.outputs[0], mix.inputs[1])
    add = nt.nodes.new('ShaderNodeAddShader')
    nt.links.new(surf, add.inputs[0])
    nt.links.new(mix.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs['Surface'])
    try:
        mat.emission_sampling = 'FRONT'
    except Exception:
        pass
    return mat


def emission_material(name, radiance):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (radiance[0], radiance[1], radiance[2], 1)
    em.inputs['Strength'].default_value = 1.0
    black = nt.nodes.new('ShaderNodeBsdfDiffuse')
    black.inputs['Color'].default_value = (0, 0, 0, 1)
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(geo.outputs['Backfacing'], mix.inputs['Factor'])
    nt.links.new(em.outputs[0], mix.inputs[1])
    nt.links.new(black.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    try:
        mat.emission_sampling = 'FRONT'
    except Exception:
        pass
    return mat


# ----------------------------------------------------------------- geometry

def mesh_rectangle(name):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))]
    f = bm.faces.new(vs)
    uv = bm.loops.layers.uv.new('UVMap')
    for loop, (u, v) in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv].uv = (u, v)
    bm.to_mesh(me)
    bm.free()
    return me


def mesh_disk(name, seg=96):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [bm.verts.new((math.cos(2 * math.pi * i / seg), math.sin(2 * math.pi * i / seg), 0)) for i in range(seg)]
    bm.faces.new(vs)
    bm.to_mesh(me)
    bm.free()
    return me


def mesh_sphere(name, center, radius):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=radius)
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector(center))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def mesh_cube(name):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(me)
    bm.free()
    return me


_OBJ_CACHE = {}


def import_obj(path):
    if path in _OBJ_CACHE:
        return _OBJ_CACHE[path]
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path, forward_axis='Y', up_axis='Z',
                          use_split_objects=False, use_split_groups=False, validate_meshes=True)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == 'MESH']
    if not meshes:
        for o in new:
            bpy.data.objects.remove(o)
        _OBJ_CACHE[path] = None
        return None
    if len(meshes) > 1:
        bpy.ops.object.select_all(action='DESELECT')
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
    ob = meshes[0]
    me = ob.data
    me.materials.clear()
    # keep the mesh, drop the importer's object (we create our own objects)
    me.use_fake_user = False
    for o in [o for o in bpy.data.objects if o not in before]:
        bpy.data.objects.remove(o)
    _OBJ_CACHE[path] = me
    return me


def link_object(name, me, matrix):
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = matrix
    return ob


def shape_mesh(s, name):
    t = s['type']
    if t == 'obj':
        me = import_obj(s['filename_abs'])
        if me is None:
            return None
        fn = s.get('face_normals', False)
        key = (s['filename_abs'], fn)
        cache = _OBJ_CACHE.setdefault('__variants__', {})
        if key in cache:
            return cache[key]
        if any(k[0] == s['filename_abs'] for k in cache):
            me = me.copy()
        if fn:
            me.polygons.foreach_set('use_smooth', [False] * len(me.polygons))
            if me.has_custom_normals:
                tmp = bpy.data.objects.new('_tmp', me)
                bpy.context.scene.collection.objects.link(tmp)
                bpy.context.view_layer.objects.active = tmp
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
                bpy.data.objects.remove(tmp)
        else:
            me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        me.update()
        cache[key] = me
        return me
    if t == 'rectangle':
        return mesh_rectangle(name)
    if t == 'disk':
        return mesh_disk(name)
    if t == 'sphere':
        return mesh_sphere(name, s.get('center', [0, 0, 0]), s.get('radius', 1.0))
    if t == 'cube':
        return mesh_cube(name)
    flag(f'shape type {t} unsupported, skipped')
    return None


def maybe_flip_for_det(me, matrix):
    """Mitsuba transforms normals with the inverse transpose; Blender derives
    face normals from winding, which flips under a mirroring transform."""
    if matrix.to_3x3().determinant() < 0:
        me.flip_normals()


# ----------------------------------------------------------------- camera / world

def mitsuba_cam_to_blender(m):
    R = C @ M(m) @ Matrix.Diagonal((-1, 1, -1, 1))
    loc = R.translation.copy()
    rot = R.to_3x3()
    # orthonormalise (Mitsuba matrices may carry tiny scale / shear)
    q = rot.to_quaternion()
    out = q.to_matrix().to_4x4()
    out.translation = loc
    return out


def add_camera(name, matrix, fov_deg, fov_axis, scene):
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = 'HORIZONTAL' if fov_axis == 'x' else 'VERTICAL'
    cd.angle = math.radians(fov_deg)
    cd.clip_start = 0.01
    cd.clip_end = 1000.0
    ob = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(ob)
    ob.matrix_world = matrix
    return ob


def world_black(scene):
    w = bpy.data.worlds.new('World')
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get('Background')
    bg.inputs['Color'].default_value = (0, 0, 0, 1)
    bg.inputs['Strength'].default_value = 1.0
    scene.world = w
    return w


def world_envmap(scene, env, tex_dir):
    w = bpy.data.worlds.new('World')
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get('Background')
    tc = nt.nodes.new('ShaderNodeTexCoord')
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.vector_type = 'VECTOR'
    et = nt.nodes.new('ShaderNodeTexEnvironment')
    et.image = load_image(env['filename_abs'], tex_dir, 'Linear Rec.709')
    et.interpolation = 'Linear'
    et.projection = 'EQUIRECTANGULAR'
    P = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))
    Renv = M(env['to_world']).to_3x3()
    A = P @ Renv.inverted() @ CINV.to_3x3()
    mp.inputs['Rotation'].default_value = A.to_euler('XYZ')
    nt.links.new(tc.outputs['Generated'], mp.inputs['Vector'])
    nt.links.new(mp.outputs['Vector'], et.inputs['Vector'])
    nt.links.new(et.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = float(env.get('scale', 1.0))
    scene.world = w
    return w


# ----------------------------------------------------------------- gt lights

def add_gt_light(d, scene, idx):
    """d: {'type': 'point'|'spot'|'area'|'sun'|'emitter_mesh', ...} in Mitsuba
    world units unless key ends with _bl. Power in Blender watts."""
    t = d['type']
    name = d.get('name', f'GT_light_{idx:02d}')
    if t in ('point', 'spot', 'area', 'sun'):
        ld = bpy.data.lights.new(name, t.upper())
        ld.energy = float(d['power'])
        col = d.get('color', [1, 1, 1])
        ld.color = col[:3]
        if t in ('point', 'spot'):
            ld.shadow_soft_size = float(d.get('radius', 0.0))
        if t == 'spot':
            ld.spot_size = math.radians(d.get('spot_size_deg', 45))
            ld.spot_blend = d.get('spot_blend', 0.15)
        if t == 'area':
            ld.shape = d.get('shape', 'RECTANGLE')
            ld.size = d.get('size', 0.1)
            ld.size_y = d.get('size_y', ld.size)
        if t == 'sun':
            ld.angle = math.radians(d.get('angle_deg', 0.53))
        ob = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(ob)
        if 'matrix_bl' in d:
            ob.matrix_world = M(d['matrix_bl'])
        else:
            loc = C @ Vector(d.get('position', [0, 0, 0]))
            ob.location = loc
            if 'direction' in d:
                dv = (C.to_3x3() @ Vector(d['direction'])).normalized()
                ob.rotation_euler = dv.to_track_quat('-Z', 'Y').to_euler()
        return ob
    raise ValueError(f'unknown gt light type {t}')


# ----------------------------------------------------------------- render settings

def apply_render(scene, res, exposure, rcfg):
    import blsettings
    scene.render.resolution_x = int(res[0])
    scene.render.resolution_y = int(res[1])
    blsettings.apply(scene, samples=int(rcfg.get('samples', 1024)), seed=int(rcfg.get('seed', 0)),
                     exposure=float(exposure))
    REPORT['render_settings'] = blsettings.log(scene)


# ----------------------------------------------------------------- main

def shape_key(s):
    """Exclusion-list key of a top-level shape: its XML id, or '#k' (k = position among top-level shapes)."""
    return s.get('id') or f"#{s['index']}"


def main(cfg):
    sc = mixml.parse_scene(cfg['xml'])
    mode = cfg.get('mode', 'agent')
    tex_dir = cfg.get('tex_dir')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = cfg.get('scene_name', 'Scene')
    keys = [shape_key(s) for s in sc['shapes']]
    excl = set(cfg.get('exclude', []))
    unknown = excl - set(keys)
    if unknown:
        raise ValueError(f'exclusion ids not in the XML: {sorted(unknown)}')
    keep_emitters = mode == 'gt' and cfg.get('keep_emitters', True)
    anonymise = mode == 'agent' and cfg.get('anonymise', True)
    # lights-on lamps (GT mode only): lit author meshes and added spheres
    lit, spheres = {}, []
    if mode == 'gt' and cfg.get('lights_on'):
        lo = json.load(open(cfg['lights_on'], encoding='utf-8'))
        for L in lo.get('lamps', []):
            if 'shape_id' in L:
                if L['shape_id'] not in keys:
                    raise ValueError(f"lit shape {L['shape_id']} not in the XML")
                lit[L['shape_id']] = L
            elif 'sphere' in L:
                spheres.append(L)
        if lo.get('remove'):
            raise ValueError('lights-on "remove" not supported')
    if mode == 'gt':
        excl = set()  # GT scene: every shape stays (lit meshes emit, XML emitters emit)
    names = {}  # anonymised object name -> original key (agent mode)

    mats = {}
    for s in sc['shapes']:
        key_s = shape_key(s)
        sid = s.get('id') or f"shape_{s['index']:04d}"
        is_em = 'emitter' in s
        if key_s in excl:
            REPORT['shapes_dropped'].append({'index': s['index'], 'id': s.get('id'), 'why': 'exclude'})
            continue
        if is_em and not keep_emitters:
            REPORT['shapes_dropped'].append({'index': s['index'], 'id': s.get('id'), 'why': 'emitter'})
            continue
        if anonymise:
            oname = f'Object_{len(names):03d}'
            names[oname] = key_s
            sid = oname
        me = shape_mesh(s, sid)
        if me is None:
            REPORT['shapes_dropped'].append({'index': s['index'], 'id': s.get('id'), 'why': 'mesh failed'})
            continue
        mat_w = C @ M(s['to_world'])
        if key_s in lit:
            if is_em:
                raise ValueError(f'{key_s} is lit by lights-on and already emits in the XML')
            if L_flip := lit[key_s].get('flip_normals'):
                me = me.copy()
                me.flip_normals()
            med = s.get('interior')
            mat = build_material(s.get('bsdf') or {'type': 'diffuse'}, f'GT_lit_{s["index"]}', tex_dir, medium=med)
            add_front_emission(mat, lit[key_s]['radiance'])
            if me.users > 0:
                me = me.copy()
            me.materials.clear()
            me.materials.append(mat)
            link_object(f'GT_lit_{sid}', me, mat_w)
            REPORT['emitters'].append({'index': s['index'], 'id': s.get('id'), 'type': 'lights_on_mesh',
                                       'radiance': lit[key_s]['radiance'], 'flip': bool(L_flip)})
            continue
        if is_em:
            em = s['emitter']
            if em['type'] != 'area':
                flag(f"shape emitter {em['type']} unsupported")
                continue
            rad = em.get('radiance', [1, 1, 1])
            if isinstance(rad, (int, float)):
                rad = [rad] * 3
            if isinstance(rad, dict):
                flag('textured area emitter -> mean')
                rad = [1, 1, 1]
            me = me.copy()
            mat = emission_material(f'GT_emit_{s["index"]}', rad)
            me.materials.clear()
            me.materials.append(mat)
            ob = link_object(f'GT_emitter_{s["index"]:04d}', me, mat_w)
            REPORT['emitters'].append({'index': s['index'], 'id': s.get('id'), 'type': s['type'], 'radiance': rad})
            continue
        bsdf = s.get('bsdf')
        med = s.get('interior')
        key = s.get('bsdf_id') or f'inline_{s["index"]}'
        if med is not None:
            key = f'{key}__medium{s["index"]}'
            flag(f'shape {sid}: interior medium (approximated with volume nodes)')
        if key not in mats:
            if bsdf is None:
                bsdf = {'type': 'diffuse'}
            mats[key] = build_material(bsdf, key, tex_dir, medium=med)
        if me.users > 0 and len(me.materials) and me.materials[0] != mats[key]:
            me = me.copy()
        me.materials.clear()
        me.materials.append(mats[key])
        link_object(sid, me, mat_w)
        REPORT['shapes_kept'] += 1

    if mode == 'gt':
        for j, L in enumerate(spheres):
            cx, cy, cz = [float(v) for v in L['sphere']]  # z-up coordinates = Blender world
            me = mesh_sphere(f'GT_sphere_{j}', (cx, cy, cz), float(L['radius']))
            if L.get('flip_normals'):
                me.flip_normals()
            me.materials.append(emission_material(f'GT_sphere_emit_{j}', L['radiance']))
            link_object(f'GT_sphere_{j}', me, Matrix.Identity(4))
            REPORT['emitters'].append({'type': 'lights_on_sphere', 'center': [cx, cy, cz], 'radius': L['radius'],
                                       'radiance': L['radiance']})

    if anonymise:
        # names are author metadata: objects, meshes, materials, images get neutral names
        for ob in list(bpy.data.objects):
            if ob.type == 'MESH':
                ob.data.name = ob.name
        for j, m in enumerate(sorted(bpy.data.materials, key=lambda m: m.name)):
            REPORT.setdefault('material_names', {})[f'Material_{j:03d}'] = m.name
            m.name = f'Material_{j:03d}'
        moved = {}  # one file can back two image datablocks (sRGB and Non-Color)
        for j, im in enumerate(sorted(bpy.data.images, key=lambda i: i.name)):
            if im.filepath:
                src = os.path.normcase(os.path.abspath(bpy.path.abspath(im.filepath)))
                if src not in moved:
                    ext = os.path.splitext(src)[1]
                    dst = os.path.join(tex_dir, f'tex_{len(moved):03d}{ext}')
                    os.replace(src, dst)
                    moved[src] = dst
                    REPORT.setdefault('image_names', {})[os.path.basename(dst)] = os.path.basename(src)
                im.filepath = moved[src]
            im.name = f'Image_{j:03d}'
        REPORT['object_names'] = names

    # camera
    sens = sc['sensor']
    cam = add_camera('Camera', mitsuba_cam_to_blender(sens['to_world']), sens['fov'], sens['fov_axis'], scene)
    scene.camera = cam
    for name, m in (cfg.get('cameras') or {}).items():
        add_camera(name, M(m), sens['fov'], sens['fov_axis'], scene)

    # world
    envs = [e for e in sc['emitters'] if e['type'] == 'envmap']
    if mode == 'gt' and cfg.get('envmap', True) and envs:
        world_envmap(scene, envs[0], tex_dir)
        REPORT['emitters'].append({'type': 'envmap', 'file': os.path.basename(envs[0]['filename']),
                                   'scale': envs[0].get('scale', 1.0)})
    else:
        world_black(scene)
    for e in sc['emitters']:
        if e['type'] not in ('envmap',):
            flag(f"top-level emitter {e['type']} not converted")

    if mode == 'gt':
        for i, d in enumerate(cfg.get('gt_lights', [])):
            add_gt_light(d, scene, i)

    res = cfg.get('res') or [sens['width'], sens['height']]
    apply_render(scene, res, cfg.get('exposure', 0.0), cfg.get('render', {}))

    out = cfg['out_blend']
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # purge orphan data (importer leftovers) before saving
    try:
        bpy.data.orphans_purge(do_recursive=True)
    except Exception:
        pass
    bpy.ops.wm.save_as_mainfile(filepath=out, relative_remap=True, compress=True)
    if cfg.get('report'):
        with open(cfg['report'], 'w') as f:
            json.dump(REPORT, f, indent=1)
    print('BUILD_OK', out, 'kept', REPORT['shapes_kept'], 'dropped', len(REPORT['shapes_dropped']),
          'flags', len(REPORT['flags']))


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    with open(argv[0]) as f:
        cfg = json.load(f)
    main(cfg)
