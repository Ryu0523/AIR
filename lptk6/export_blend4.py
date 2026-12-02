"""Blender side of lptk4 export (lptk3's export_blend.py plus translucent groups, STEP15): the albedo atlas, gloss
parameters per group, clear glass, translucent groups (alpha = 1 - straight-through share; base colour = reflectance
/ alpha), lights, world. STEP18/19: translucent thin sheets = diffuse reflection (atlas, no specular layer) +
Transparent (tau_s) + Translucent (tau_d).
STEP20 E: with a metal colour atlas, the atlas material is the fitted model exactly: a mix by metallic of a dielectric
Principled (albedo atlas, IOR from F0) and a metal Principled (metal colour atlas), both with the texel's roughness.
STEP21 check: this graph renders mat4's model. A sphere under a uniform white world gives Cycles' directional albedo
equal to mat4's (GGX lobe, Schlick = F82 tint white, ms_scale, W_d) within 1-2% for roughness 0.03-0.97, metal colours
0.5-1 and the metallic mix; the atlases are read as Non-Color, roughness -> alpha = roughness^2 in both.
blender -b BARE_SCENE.blend --python export_blend4.py -- SPEC_JSON OUT_BLEND"""
import sys, json
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:]
spec, out = json.load(open(argv[0])), argv[1]
sc = bpy.context.scene
emitters = {}
for L in spec['lights']:
    if L['type'] == 'emitter':
        for o in L['objects']:
            emitters[o] = L


def split(rgb):
    m = max(max(rgb), 1e-12)
    return m, (rgb[0] / m, rgb[1] / m, rgb[2] / m, 1)


atlas = spec.get('atlas')
if atlas:
    import numpy as np
    m = np.load(atlas['mesh']); c = np.load(atlas['cells'])
    Nc_all = None
    if spec.get('normals'):
        Nc_all = np.load(spec['normals'])['N']
        Nc_all = Nc_all[m['base']] if 'base' in m.files else Nc_all       # a glass set's mesh: the base mesh's faces that are left
        if len(Nc_all) != len(m['F']):
            Nc_all = None
    V, F, obj, names = m['V'], m['F'], m['obj'], [str(x) for x in m['names']]
    xy, wu, wv, gx, gy, Wd, Ht = c['xy'], c['wu'], c['wv'], c['gx'], c['gy'], float(c['width']), float(c['height'])
    img = bpy.data.images.load(atlas['image'])
    img.colorspace_settings.name = 'Non-Color'
    tmat = bpy.data.materials.new('albedo_atlas'); tmat.use_nodes = True
    b = tmat.node_tree.nodes['Principled BSDF']
    tn = tmat.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = img; tn.interpolation = 'Linear'
    tmat.node_tree.links.new(tn.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 1.0
    b.inputs['Specular IOR Level'].default_value = 0.0
    if spec.get('params_atlas'):     # STEP17: per-texel metallic, roughness, F0 / 0.16 in the same layout
        nt = tmat.node_tree
        pimg = bpy.data.images.load(spec['params_atlas']); pimg.colorspace_settings.name = 'Non-Color'
        pn = nt.nodes.new('ShaderNodeTexImage'); pn.image = pimg; pn.interpolation = 'Linear'
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(pn.outputs['Color'], sep.inputs['Color'])
        nt.links.new(sep.outputs[1], b.inputs['Roughness'])
        if spec.get('metal_atlas'):
            # STEP20 E: the model's two layers have their own colours (albedo, metal colour); Principled has one base
            # colour, so the material is Mix(metallic) of this dielectric Principled (metallic 0) and a metal one
            # (metallic 1). Principled with metallic m is the same linear mix of its two layers, so this is exact.
            mimg = bpy.data.images.load(spec['metal_atlas']); mimg.colorspace_settings.name = 'Non-Color'
            mn = nt.nodes.new('ShaderNodeTexImage'); mn.image = mimg; mn.interpolation = 'Linear'
            bm = nt.nodes.new('ShaderNodeBsdfPrincipled'); bm.name = bm.label = 'metal layer'
            nt.links.new(mn.outputs['Color'], bm.inputs['Base Color'])
            bm.inputs['Metallic'].default_value = 1.0
            nt.links.new(sep.outputs[1], bm.inputs['Roughness'])
            b.inputs['Metallic'].default_value = 0.0
            mx = nt.nodes.new('ShaderNodeMixShader'); mx.name = mx.label = 'metallic mix'
            nt.links.new(sep.outputs[0], mx.inputs['Fac'])
            nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(bm.outputs[0], mx.inputs[2])
            nt.links.new(mx.outputs[0], nt.nodes['Material Output'].inputs['Surface'])
        else:
            nt.links.new(sep.outputs[0], b.inputs['Metallic'])
        def mnode(op, a, bb=None):
            n_ = nt.nodes.new('ShaderNodeMath'); n_.operation = op
            for i_, v_ in enumerate((a, bb)):
                if v_ is None:
                    continue
                if isinstance(v_, (int, float)):
                    n_.inputs[i_].default_value = v_
                else:
                    nt.links.new(v_, n_.inputs[i_])
            return n_.outputs[0]
        f0 = mnode('MULTIPLY', sep.outputs[2], 0.16)
        sq = mnode('SQRT', f0)
        ior = mnode('DIVIDE', mnode('ADD', sq, 1.0), mnode('MAXIMUM', mnode('SUBTRACT', 1.0, sq), 1e-4))
        nt.links.new(ior, b.inputs['IOR'])
        b.inputs['Specular IOR Level'].default_value = 0.5
    if spec.get('emission_atlas'):   # STEP17: the light translucent objects send into the room (their photo minus reflection)
        nt = tmat.node_tree
        eimg = bpy.data.images.load(spec['emission_atlas']); eimg.colorspace_settings.name = 'Non-Color'
        en = nt.nodes.new('ShaderNodeTexImage'); en.image = eimg; en.interpolation = 'Linear'
        ecol = en.outputs['Color']
        if spec.get('emission_gamma'):       # the atlas holds a root of the emission (8 bits): raised back here
            gm = nt.nodes.new('ShaderNodeGamma'); gm.inputs['Gamma'].default_value = float(spec['emission_gamma'])
            nt.links.new(en.outputs['Color'], gm.inputs['Color']); ecol = gm.outputs['Color']
        if spec.get('metal_atlas'):  # STEP20 E: added after the metallic mix, so it is not weighted by a layer
            es = nt.nodes.new('ShaderNodeEmission'); es.name = es.label = 'atlas emission'
            nt.links.new(ecol, es.inputs['Color'])
            es.inputs['Strength'].default_value = float(spec['emission_scale'])
            mo_ = nt.nodes['Material Output']; sh_ = mo_.inputs['Surface'].links[0].from_socket
            ad = nt.nodes.new('ShaderNodeAddShader')
            nt.links.new(sh_, ad.inputs[0]); nt.links.new(es.outputs[0], ad.inputs[1])
            nt.links.new(ad.outputs[0], mo_.inputs['Surface'])
        else:
            nt.links.new(ecol, b.inputs['Emission Color'])
            b.inputs['Emission Strength'].default_value = float(spec['emission_scale'])
    if spec.get('lamp_atlas'):
        # the texels marked as a lamp: what the photos show there beyond the light their material reflects (a root of
        # it, export4), for camera rays only; an Emission node, so a relighting switches it off
        nt = tmat.node_tree
        limg = bpy.data.images.load(spec['lamp_atlas']); limg.colorspace_settings.name = 'Non-Color'
        ln_ = nt.nodes.new('ShaderNodeTexImage'); ln_.image = limg; ln_.interpolation = 'Linear'
        lg_ = nt.nodes.new('ShaderNodeGamma'); lg_.inputs['Gamma'].default_value = 2.0
        nt.links.new(ln_.outputs['Color'], lg_.inputs['Color'])
        le_ = nt.nodes.new('ShaderNodeEmission'); le_.name = le_.label = 'lamp picture'
        nt.links.new(lg_.outputs['Color'], le_.inputs['Color'])
        lp_ = nt.nodes.new('ShaderNodeLightPath')
        lm_ = nt.nodes.new('ShaderNodeMath'); lm_.operation = 'MULTIPLY'; lm_.inputs[1].default_value = float(spec['lamp_scale'])
        nt.links.new(lp_.outputs['Is Camera Ray'], lm_.inputs[0]); nt.links.new(lm_.outputs[0], le_.inputs['Strength'])
        mo_ = nt.nodes['Material Output']; sh_ = mo_.inputs['Surface'].links[0].from_socket
        la_ = nt.nodes.new('ShaderNodeAddShader')
        nt.links.new(sh_, la_.inputs[0]); nt.links.new(le_.outputs[0], la_.inputs[1])
        nt.links.new(la_.outputs[0], mo_.inputs['Surface'])
    if spec.get('regions_as_objects'):
        # lptk6: the input is one stitched mesh; every region of the export mesh becomes an object of its own (its name
        # the region's), so translucent regions can be sheets; the original mesh objects are removed
        for ob_ in [o_ for o_ in bpy.data.objects if o_.type == 'MESH']:
            bpy.data.objects.remove(ob_, do_unlink=True)
        for name in names:
            me0 = bpy.data.meshes.new(name + '_new')
            ob_ = bpy.data.objects.new(name, me0)
            bpy.context.scene.collection.objects.link(ob_)
    for oi, name in enumerate(names):
        ob = bpy.data.objects.get(name)
        if ob is None or name in emitters:
            continue
        fi = np.nonzero(obj == oi)[0]
        if not len(fi):          # e.g. clear glass, taken out of the geometry: keep the original object
            continue
        tri = F[fi]
        uv_, inv = np.unique(tri.ravel(), return_inverse=True)
        me = bpy.data.meshes.new(name + '_tri')
        verts = V[uv_].astype(np.float32)
        me.vertices.add(len(verts)); me.vertices.foreach_set('co', verts.ravel())
        me.loops.add(3 * len(tri)); me.loops.foreach_set('vertex_index', inv.astype(np.int32))
        me.polygons.add(len(tri))
        me.polygons.foreach_set('loop_start', np.arange(0, 3 * len(tri), 3, dtype=np.int32))
        me.polygons.foreach_set('loop_total', np.full(len(tri), 3, np.int32))
        uvl = me.uv_layers.new(name='atlas')
        # a vertex with the face's grid coordinates (gx, gy) lies at (x0 + 1 + gx wu, y0 + 1 + gy wv) of the atlas, counted
        # from its top-left corner (export4.atlas_layout: the face's rectangle of cells, one ring cell in)
        px = xy[fi, 0].astype(np.float64)[:, None] + 1 + gx[fi].astype(np.float64) * wu[fi][:, None]
        py = xy[fi, 1].astype(np.float64)[:, None] + 1 + gy[fi].astype(np.float64) * wv[fi][:, None]
        uvs = np.stack([px / Wd, 1 - py / Ht], -1).reshape(-1, 2).astype(np.float32)
        uvl.data.foreach_set('uv', uvs.ravel())
        me.update()
        if Nc_all is not None:
            # the input mesh's own shading normals (normals6): smooth faces with these normals at their corners; a face
            # that was flat in the input has its own normal at all three, so it stays flat
            me.polygons.foreach_set('use_smooth', np.ones(len(tri), bool))
            me.normals_split_custom_set(Nc_all[fi].reshape(-1, 3).astype(np.float64).tolist())
            me.update()
        elif hasattr(me, 'shade_flat'):
            me.shade_flat()
        me.materials.append(tmat)
        ob.data = me
if spec.get('glass_seen'):
    # clear glass that is seen (export4): real glass (refractive index 1.5) on the camera's own paths, the specular
    # ones, so that it looks like glass, reflections and refraction included; nothing at all to shadow rays and to rays
    # that left a diffuse surface, as in the model, where light passes it unchanged (its shadow and its caustics are
    # in the photos, so the fitted albedo under it already holds them)
    import numpy as np
    g_ = np.load(spec['glass_seen'])
    gm = bpy.data.materials.new('clear_glass_seen'); gm.use_nodes = True
    nt = gm.node_tree; nt.nodes.clear()
    go_ = nt.nodes.new('ShaderNodeOutputMaterial')
    lp_ = nt.nodes.new('ShaderNodeLightPath')
    mx0 = nt.nodes.new('ShaderNodeMath'); mx0.operation = 'MAXIMUM'
    nt.links.new(lp_.outputs['Is Shadow Ray'], mx0.inputs[0]); nt.links.new(lp_.outputs['Is Diffuse Ray'], mx0.inputs[1])
    gl_ = nt.nodes.new('ShaderNodeBsdfGlass'); gl_.inputs['Roughness'].default_value = 0.0; gl_.inputs['IOR'].default_value = 1.5
    gl_.inputs['Color'].default_value = (1, 1, 1, 1)
    tr_ = nt.nodes.new('ShaderNodeBsdfTransparent'); tr_.inputs['Color'].default_value = (1, 1, 1, 1)
    mx_ = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(mx0.outputs[0], mx_.inputs['Fac'])
    nt.links.new(gl_.outputs[0], mx_.inputs[1]); nt.links.new(tr_.outputs[0], mx_.inputs[2])
    nt.links.new(mx_.outputs[0], go_.inputs['Surface'])
    for oi_, name_ in enumerate([str(x) for x in g_['names']]):
        tri = g_['F'][g_['obj'] == oi_]
        uv_, inv = np.unique(tri.ravel(), return_inverse=True)
        me = bpy.data.meshes.new('glass_seen_' + name_)
        me.from_pydata(g_['V'][uv_].astype(float).tolist(), [], inv.reshape(-1, 3).tolist())
        me.update(); me.materials.append(gm)
        ob_ = bpy.data.objects.new('glass_seen_' + name_, me)
        bpy.context.scene.collection.objects.link(ob_)
for rn, R in ([] if atlas else spec['regions'].items()):
    mat = bpy.data.materials.new('reg_' + rn); mat.use_nodes = True
    b = mat.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*R['albedo'], 1)
    b.inputs['Roughness'].default_value = 1.0
    b.inputs['Specular IOR Level'].default_value = 0.0
    for o in R['objects']:
        ob = bpy.data.objects.get(o)
        if ob is not None:
            ob.data.materials.clear(); ob.data.materials.append(mat)
    for o, pi in R.get('polys', []):   # face-level regions: one more material slot on that object
        ob = bpy.data.objects.get(o)
        if ob is None:
            continue
        if mat.name not in [m.name for m in ob.data.materials if m]:
            ob.data.materials.append(mat)
        ob.data.polygons[pi].material_index = [m.name if m else '' for m in ob.data.materials].index(mat.name)
for o, L in emitters.items():
    mat = bpy.data.materials.new('emit_' + L['name']); mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    s, c = split(L['rgb'])
    e = nt.nodes.new('ShaderNodeEmission'); e.inputs['Strength'].default_value = s; e.inputs['Color'].default_value = c
    on = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], on.inputs['Surface'])
    ob = bpy.data.objects.get(o)
    if ob is not None:
        ob.data.materials.clear(); ob.data.materials.append(mat)
for L in spec['lights']:
    t = L['type']
    if t == 'emitter':
        continue
    kind = {'point': 'POINT', 'spot': 'SPOT', 'area': 'AREA', 'sun': 'SUN'}[t]
    ld = bpy.data.lights.new(L['name'], kind)
    s, c = split(L['rgb'])
    ld.energy = s; ld.color = c[:3]
    if t in ('point', 'spot'):
        ld.shadow_soft_size = L.get('radius', 0.0)
    if t == 'spot':
        ld.spot_size = L.get('spot_size', 0.785); ld.spot_blend = L.get('spot_blend', 0.15)
    if t == 'area':
        sz = L['size'] if isinstance(L['size'], (list, tuple)) else [L['size'], L['size']]
        ld.shape = 'RECTANGLE' if L.get('shape', 'rect') == 'rect' else 'ELLIPSE'
        ld.size, ld.size_y = sz
    if t == 'sun':
        ld.angle = L.get('angle', 0.00918)
    ob = bpy.data.objects.new(L['name'], ld)
    sc.collection.objects.link(ob)
    if t == 'area' and hasattr(ob, 'visible_camera'):
        # an area light is a surface that is seen (a window, a panel). With a picture of its face (what the photos show
        # there, lamps4.face_picture) the cameras see that picture on the sheet behind it, and the light itself only
        # lights the room and shows in reflections; without one the light is visible to every ray, as before
        ob.visible_camera = not (L.get('face_picture') or L.get('face_through'))
    if 'location' in L:
        ob.location = L['location']
    if 'direction' in L:
        up = 'Y'
        q = Vector(L['direction']).to_track_quat('-Z', up)
        if 'xaxis' in L:  # align the light's local x with xaxis
            from mathutils import Matrix
            z = -Vector(L['direction']).normalized(); x = Vector(L['xaxis']); x = (x - x.dot(z) * z).normalized(); y = z.cross(x)
            q = Matrix((x, y, z)).transposed().to_quaternion()
        ob.rotation_euler = q.to_euler()
    if t == 'area':
        # STEP19: in the model a ray that meets an area light's emitting side reads the light and nothing behind it (the
        # light carries what is behind: a window, a lamp's diffuser). A Cycles area light lets rays pass, so the export
        # puts an opaque black sheet of the light's shape right behind it (offset by a numerical epsilon of its size):
        # what the room sees through the light, and light sent from the room toward it, end there, as in the model.
        import math as _m
        sx, sy = ld.size, ld.size_y
        eps = 1e-4 * _m.hypot(sx, sy)
        if ld.shape == 'RECTANGLE':
            vs = [(-sx / 2, -sy / 2, eps), (sx / 2, -sy / 2, eps), (sx / 2, sy / 2, eps), (-sx / 2, sy / 2, eps)]
        else:
            vs = [(sx / 2 * _m.cos(2 * _m.pi * k / 64), sy / 2 * _m.sin(2 * _m.pi * k / 64), eps) for k in range(64)]
        me = bpy.data.meshes.new(L['name'] + '_back')
        me.from_pydata(vs, [], [list(range(len(vs)))])
        bo = bpy.data.objects.new(L['name'] + '_back', me)
        sc.collection.objects.link(bo)
        # its own world transform, not parented: the relight evaluation deletes every light, and a child would then fall
        # back to the world origin (a black sheet lying on the floor); without the light it stays a black window
        bpy.context.view_layer.update()
        bo.matrix_world = ob.matrix_world.copy()
        mb = bpy.data.materials.new(L['name'] + '_back'); mb.use_nodes = True
        ntb = mb.node_tree; ntb.nodes.clear()
        db0_ = ntb.nodes.new('ShaderNodeBsdfDiffuse'); db0_.inputs['Color'].default_value = (0, 0, 0, 1)
        # one-sided, as in the model (bake4.area_hits: a ray meets the light only on its shining side): the sheet's
        # normal points away from the room (+z of the light, which shines along -z), so a ray from the room meets its
        # back face and ends on black, and a ray from behind the light (a surface there gathering the room's light)
        # meets its front face and goes through
        gb_ = ntb.nodes.new('ShaderNodeNewGeometry'); tb_ = ntb.nodes.new('ShaderNodeBsdfTransparent')
        db = ntb.nodes.new('ShaderNodeMixShader')
        ntb.links.new(gb_.outputs['Backfacing'], db.inputs['Fac'])
        ntb.links.new(tb_.outputs[0], db.inputs[1]); ntb.links.new(db0_.outputs[0], db.inputs[2])
        ob_out = ntb.nodes.new('ShaderNodeOutputMaterial')
        fpic = L.get('face_picture')
        fthr = L.get('face_through')
        if fthr and not fpic:
            # the cameras look through the face (2026-12-01): to a camera ray that meets the sheet directly it is not
            # there (Transparent: the ray goes on to the real surfaces behind, which show what the photos show); to a
            # camera ray that has passed a transparent surface (seen through a sheer sheet, whose own fit took the
            # light's radiance behind it) it shows that radiance, as before. Every other ray meets the black sheet
            lpn_ = ntb.nodes.new('ShaderNodeLightPath'); mx_ = ntb.nodes.new('ShaderNodeMixShader')
            tr_ = ntb.nodes.new('ShaderNodeBsdfTransparent')
            sr_, cr_ = split(fthr['radiance'])
            er_ = ntb.nodes.new('ShaderNodeEmission'); er_.inputs['Strength'].default_value = sr_; er_.inputs['Color'].default_value = cr_
            thr_ = ntb.nodes.new('ShaderNodeMath'); thr_.operation = 'GREATER_THAN'; thr_.inputs[1].default_value = 0.5
            ntb.links.new(lpn_.outputs['Transparent Depth'], thr_.inputs[0])
            mt_ = ntb.nodes.new('ShaderNodeMixShader')
            ntb.links.new(thr_.outputs[0], mt_.inputs['Fac'])
            ntb.links.new(tr_.outputs[0], mt_.inputs[1]); ntb.links.new(er_.outputs[0], mt_.inputs[2])
            ntb.links.new(lpn_.outputs['Is Camera Ray'], mx_.inputs['Fac'])
            ntb.links.new(db.outputs[0], mx_.inputs[1]); ntb.links.new(mt_.outputs[0], mx_.inputs[2])
            ntb.links.new(mx_.outputs[0], ob_out.inputs['Surface'])
        elif fpic:
            # the face as the cameras see it, sent to camera rays only: the photos' picture of it to a ray that meets
            # it directly, the light's radiance to a ray that has passed a transparent surface (seen through a sheer
            # sheet, whose own fit took that radiance behind it). Emission nodes: the relighting evaluation sets
            # every Emission Strength to 0, so under new lights the sheet is black as before. Every other ray meets
            # the black sheet
            im_ = bpy.data.images.load(fpic['path'])       # a float EXR of linear values, written by export4
            im_.colorspace_settings.name = 'Non-Color'
            uvl_ = me.uv_layers.new(name='face')
            org_, fx_, fy_ = Vector(fpic['origin']), Vector(fpic['x']), Vector(fpic['y'])
            hx_, hy_ = fpic['half']
            for li_, lp_ in enumerate(me.loops):
                pw_ = bo.matrix_world @ me.vertices[lp_.vertex_index].co - org_
                uvl_.data[li_].uv = (pw_.dot(fx_) / (2 * hx_) + 0.5, pw_.dot(fy_) / (2 * hy_) + 0.5)
            tx_ = ntb.nodes.new('ShaderNodeTexImage'); tx_.image = im_; tx_.interpolation = 'Linear'; tx_.extension = 'EXTEND'
            em_ = ntb.nodes.new('ShaderNodeEmission'); em_.inputs['Strength'].default_value = 1.0
            ntb.links.new(tx_.outputs['Color'], em_.inputs['Color'])
            pic_out_ = em_.outputs[0]
            if fpic.get('shown'):
                # the picture only where the cameras' lines behind the face pass a pane of clear glass (2026-12-01,
                # export4); elsewhere the sheet is not there for a camera ray, which goes on to the real surfaces
                sm_ = bpy.data.images.load(fpic['shown']); sm_.colorspace_settings.name = 'Non-Color'
                ts_ = ntb.nodes.new('ShaderNodeTexImage'); ts_.image = sm_; ts_.interpolation = 'Linear'; ts_.extension = 'EXTEND'
                tp_ = ntb.nodes.new('ShaderNodeBsdfTransparent'); ms_ = ntb.nodes.new('ShaderNodeMixShader')
                ntb.links.new(ts_.outputs['Color'], ms_.inputs['Fac'])
                ntb.links.new(tp_.outputs[0], ms_.inputs[1]); ntb.links.new(em_.outputs[0], ms_.inputs[2])
                pic_out_ = ms_.outputs[0]
            lpn_ = ntb.nodes.new('ShaderNodeLightPath'); mx_ = ntb.nodes.new('ShaderNodeMixShader')
            sr_, cr_ = split(fpic['radiance'])
            er_ = ntb.nodes.new('ShaderNodeEmission'); er_.inputs['Strength'].default_value = sr_; er_.inputs['Color'].default_value = cr_
            thr_ = ntb.nodes.new('ShaderNodeMath'); thr_.operation = 'GREATER_THAN'; thr_.inputs[1].default_value = 0.5
            ntb.links.new(lpn_.outputs['Transparent Depth'], thr_.inputs[0])
            mt_ = ntb.nodes.new('ShaderNodeMixShader')
            ntb.links.new(thr_.outputs[0], mt_.inputs['Fac'])
            ntb.links.new(pic_out_, mt_.inputs[1]); ntb.links.new(er_.outputs[0], mt_.inputs[2])
            ntb.links.new(lpn_.outputs['Is Camera Ray'], mx_.inputs['Fac'])
            ntb.links.new(db.outputs[0], mx_.inputs[1]); ntb.links.new(mt_.outputs[0], mx_.inputs[2])
            ntb.links.new(mx_.outputs[0], ob_out.inputs['Surface'])
        else:
            ntb.links.new(db.outputs[0], ob_out.inputs['Surface'])
        me.materials.append(mb)
def gloss_params(b, M):
    import math
    b.inputs['Roughness'].default_value = float(M.get('roughness', 0.5))
    if M.get('type') == 'metal':
        b.inputs['Metallic'].default_value = 1.0
        b.inputs['Base Color'].default_value = (*M['F0_rgb'], 1)
    else:
        f0 = max(min(float(M.get('F0', 0.04)), 0.9), 1e-4)
        b.inputs['IOR'].default_value = (1 + math.sqrt(f0)) / (1 - math.sqrt(f0))
        b.inputs['Specular IOR Level'].default_value = 0.5


for rn, M in spec.get('materials', {}).items():
    targets = [(o, None) for o in M.get('objects', [])] + [(o, pi) for o, pi in M.get('polys', [])]
    for o, pi in targets:
        ob = bpy.data.objects.get(o)
        if ob is None:
            continue
        src = ob.data.materials[0] if ob.data.materials else None
        mat = (src.copy() if src else bpy.data.materials.new('m')); mat.name = 'gloss_' + rn
        b = mat.node_tree.nodes.get('Principled BSDF')
        if b is not None:
            gloss_params(b, M)
        if pi is None:
            for i in range(len(ob.data.materials)):
                ob.data.materials[i] = mat
        else:
            ob.data.materials.append(mat); ob.data.polygons[pi].material_index = len(ob.data.materials) - 1
for o in spec.get('glass', []):
    ob = bpy.data.objects.get(o)
    if ob is None:
        continue
    if spec.get('glass_hidden'):     # STEP17: clear objects are taken out of every ray, as in the model
        ob.hide_render = True
        continue
    mat = bpy.data.materials.new('glass'); mat.use_nodes = True
    b = mat.node_tree.nodes['Principled BSDF']
    b.inputs['Transmission Weight'].default_value = 1.0; b.inputs['Roughness'].default_value = 0.0
    b.inputs['IOR'].default_value = 1.5; b.inputs['Base Color'].default_value = (1, 1, 1, 1)
    ob.data.materials.clear(); ob.data.materials.append(mat)
for T in spec.get('translucent', []):
    al = max(min(1.0 - float(T.get('tau_s', 0.0)), 1.0), 0.02)
    col = [min(max(c / al, 0.0), 1.0) for c in T.get('a', [0.5, 0.5, 0.5])]
    mat = bpy.data.materials.new('translucent_' + T['name']); mat.use_nodes = True
    b = mat.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Alpha'].default_value = al
    b.inputs['Roughness'].default_value = 1.0; b.inputs['Specular IOR Level'].default_value = 0.0
    for o in T['objects']:
        ob = bpy.data.objects.get(o)
        if ob is not None:
            ob.data.materials.clear(); ob.data.materials.append(mat)
for T in spec.get('translucent_alpha', []):    # STEP17: the atlas material, with alpha = 1 - straight-through share
    for o in T['objects']:
        ob = bpy.data.objects.get(o)
        if ob is None or not ob.data.materials:
            continue
        mat = ob.data.materials[0].copy(); mat.name = 'translucent_' + T['name']
        bb_ = mat.node_tree.nodes.get('Principled BSDF')
        if bb_ is not None:
            bb_.inputs['Alpha'].default_value = float(T['alpha'])
        for i in range(len(ob.data.materials)):
            ob.data.materials[i] = mat
for T in spec.get('translucent_physical', []):    # STEP18: reflection (atlas) + straight through + diffusely through
    for o in T['objects']:
        ob = bpy.data.objects.get(o)
        if ob is None or not ob.data.materials:
            continue
        mat = ob.data.materials[0].copy(); mat.name = 'sheet_' + T['name']
        nt = mat.node_tree
        bb_ = nt.nodes.get('Principled BSDF'); mo_ = nt.nodes.get('Material Output')
        if bb_ is None or mo_ is None:
            continue
        # STEP19: the thin-sheet model has no highlight term (a + tau_s + tau_d <= 1 holds the whole budget): the
        # Principled part is only the diffuse reflection a, with no specular layer and no metal
        for k_, v_ in (('Metallic', 0.0), ('Specular IOR Level', 0.0), ('IOR', 1.0)):
            for l_ in list(bb_.inputs[k_].links):
                nt.links.remove(l_)
            bb_.inputs[k_].default_value = v_
        tp = nt.nodes.new('ShaderNodeBsdfTransparent'); tp.inputs['Color'].default_value = (*[min(max(v, 0), 1) for v in T['tau_s']], 1)
        tl = nt.nodes.new('ShaderNodeBsdfTranslucent'); tl.inputs['Color'].default_value = (*[min(max(v, 0), 1) for v in T['tau_d']], 1)
        a1 = nt.nodes.new('ShaderNodeAddShader'); a2 = nt.nodes.new('ShaderNodeAddShader')
        nt.links.new(bb_.outputs[0], a1.inputs[0]); nt.links.new(tp.outputs[0], a1.inputs[1])
        nt.links.new(a1.outputs[0], a2.inputs[0]); nt.links.new(tl.outputs[0], a2.inputs[1])
        # STEP20 E: a sheet has no metal layer, so it takes only the dielectric Principled (bb_), not the metallic mix;
        # an emission node of the atlas material (if any) stays added, as it was when emission sat on bb_
        es_ = nt.nodes.get('atlas emission')
        if es_ is not None:
            a3 = nt.nodes.new('ShaderNodeAddShader')
            nt.links.new(a2.outputs[0], a3.inputs[0]); nt.links.new(es_.outputs[0], a3.inputs[1]); a2 = a3
        nt.links.new(a2.outputs[0], mo_.inputs['Surface'])
        for i in range(len(ob.data.materials)):
            ob.data.materials[i] = mat
if spec.get('world') is not None:
    bg = sc.world.node_tree.nodes['Background']
    s, c = split(spec['world'])
    bg.inputs['Color'].default_value = c; bg.inputs['Strength'].default_value = s
    if spec.get('sky_picture'):
        # the photos' own sky for a camera ray that meets nothing on its way; the fitted radiance for every other ray
        # (and for one that has passed a sheet, as for the lights' faces). Background nodes: a relighting sets every
        # Background Strength to 0
        wt = sc.world.node_tree
        simg = bpy.data.images.load(spec['sky_picture']); simg.colorspace_settings.name = 'Non-Color'
        te_ = wt.nodes.new('ShaderNodeTexEnvironment'); te_.image = simg; te_.projection = 'EQUIRECTANGULAR'; te_.interpolation = 'Linear'
        b2_ = wt.nodes.new('ShaderNodeBackground'); b2_.inputs['Strength'].default_value = 1.0
        wt.links.new(te_.outputs['Color'], b2_.inputs['Color'])
        wl_ = wt.nodes.new('ShaderNodeLightPath')
        wn_ = wt.nodes.new('ShaderNodeMath'); wn_.operation = 'LESS_THAN'; wn_.inputs[1].default_value = 0.5
        wt.links.new(wl_.outputs['Transparent Depth'], wn_.inputs[0])
        wm_ = wt.nodes.new('ShaderNodeMath'); wm_.operation = 'MULTIPLY'
        wt.links.new(wl_.outputs['Is Camera Ray'], wm_.inputs[0]); wt.links.new(wn_.outputs[0], wm_.inputs[1])
        ws_ = wt.nodes.new('ShaderNodeMixShader')
        wo_ = next(n_ for n_ in wt.nodes if n_.type == 'OUTPUT_WORLD')
        wt.links.new(wm_.outputs[0], ws_.inputs['Fac'])
        wt.links.new(bg.outputs[0], ws_.inputs[1]); wt.links.new(b2_.outputs[0], ws_.inputs[2])
        wt.links.new(ws_.outputs[0], wo_.inputs['Surface'])
bpy.ops.wm.save_as_mainfile(filepath=out)
print('saved', out)
