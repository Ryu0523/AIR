"""Minimal Mitsuba 3 XML scene parser (pure Python, no Mitsuba/bpy needed).

Covers what the Bitterli Mitsuba-3 scenes use: <default>, perspective sensor,
bsdfs (nested, by id or inline, <ref>), textures (bitmap), shapes (obj,
rectangle, disk, sphere, cube), area/envmap/point/spot/directional emitters,
homogeneous media, and <transform> made of matrix/translate/rotate/scale/lookat.

parse_scene(xml_path) -> dict that is JSON-serialisable. All matrices are
4x4 row-major nested lists in Mitsuba world space (Y up).
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------- matrices

def mat_identity():
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else list(v)


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _floats(s):
    return [float(x) for x in s.replace(',', ' ').split()]


def _vec_attr(el, default=0.0):
    if el.get('value') is not None:
        v = _floats(el.get('value'))
        if len(v) == 1:
            v = v * 3
        return v
    return [float(el.get(c, default)) for c in 'xyz']


def parse_transform(el, subst):
    """Compose a <transform> element. Mitsuba applies children in order, each
    one left-multiplying the accumulated matrix."""
    m = mat_identity()
    for c in el:
        t = c.tag
        if t == 'matrix':
            v = _floats(subst(c.get('value')))
            if len(v) == 16:
                cm = [v[0:4], v[4:8], v[8:12], v[12:16]]
            elif len(v) == 9:
                cm = [v[0:3] + [0], v[3:6] + [0], v[6:9] + [0], [0, 0, 0, 1]]
            else:
                raise ValueError('bad matrix')
        elif t == 'translate':
            x, y, z = _vec_attr(c, 0.0)
            cm = mat_identity()
            cm[0][3], cm[1][3], cm[2][3] = x, y, z
        elif t == 'scale':
            if c.get('value') is not None:
                v = _floats(c.get('value'))
                x, y, z = (v * 3)[:3] if len(v) == 1 else v
            else:
                x, y, z = [float(c.get(k, 1.0)) for k in 'xyz']
            cm = mat_identity()
            cm[0][0], cm[1][1], cm[2][2] = x, y, z
        elif t == 'rotate':
            if c.get('value') is not None:
                ax = _floats(c.get('value'))
            else:
                ax = [float(c.get(k, 0.0)) for k in 'xyz']
            ax = _norm(ax)
            ang = math.radians(float(c.get('angle')))
            cs, sn = math.cos(ang), math.sin(ang)
            x, y, z = ax
            C = 1 - cs
            cm = [[cs + x * x * C, x * y * C - z * sn, x * z * C + y * sn, 0],
                  [y * x * C + z * sn, cs + y * y * C, y * z * C - x * sn, 0],
                  [z * x * C - y * sn, z * y * C + x * sn, cs + z * z * C, 0],
                  [0, 0, 0, 1]]
        elif t == 'lookat':
            o = _floats(c.get('origin'))
            tg = _floats(c.get('target'))
            up = _floats(c.get('up', '0 1 0'))
            d = _norm([tg[i] - o[i] for i in range(3)])
            left = _norm(_cross(_norm(up), d))
            nup = _cross(d, left)
            cm = [[left[0], nup[0], d[0], o[0]],
                  [left[1], nup[1], d[1], o[1]],
                  [left[2], nup[2], d[2], o[2]],
                  [0, 0, 0, 1]]
        else:
            raise ValueError(f'unsupported transform op {t}')
        m = mat_mul(cm, m)
    return m


# ---------------------------------------------------------------- parsing

class _Ctx:
    def __init__(self, root_el, base_dir):
        self.base = Path(base_dir)
        self.defaults = {d.get('name'): d.get('value') for d in root_el.findall('default')}
        self.ids = {}
        for el in root_el.iter():
            if el.get('id') is not None and el.tag != 'ref':
                self.ids[el.get('id')] = el

    def subst(self, s):
        if s is None:
            return s
        if s.startswith('$') and s[1:] in self.defaults:
            return self.defaults[s[1:]]
        return s


def _value(el, ctx):
    tag = el.tag
    v = ctx.subst(el.get('value'))
    if tag == 'float':
        return float(v)
    if tag == 'integer':
        return int(float(v))
    if tag == 'boolean':
        return v.lower() == 'true'
    if tag == 'string':
        return v
    if tag in ('rgb', 'spectrum'):
        f = _floats(v)
        return f * 3 if len(f) == 1 else f
    if tag in ('point', 'vector'):
        return _vec_attr(el)
    return v


def parse_plugin(el, ctx):
    """Generic recursive plugin -> dict {'kind': tag, 'type': .., 'id': .., params...}."""
    if el.tag == 'ref':
        ref = ctx.ids[el.get('id')]
        d = parse_plugin(ref, ctx)
        d['ref_id'] = el.get('id')
        return d
    d = {'kind': el.tag, 'type': ctx.subst(el.get('type'))}
    if el.get('id') is not None:
        d['id'] = el.get('id')
    children = []
    for c in el:
        name = c.get('name')
        if c.tag in ('float', 'integer', 'boolean', 'string', 'rgb', 'spectrum', 'point', 'vector'):
            d[name] = _value(c, ctx)
        elif c.tag == 'transform':
            d[name or 'to_world'] = parse_transform(c, ctx.subst)
        elif c.tag in ('bsdf', 'texture', 'emitter', 'medium', 'ref', 'rfilter', 'sampler', 'film', 'phase'):
            sub = parse_plugin(c, ctx)
            if c.tag == 'ref':
                sub_kind = sub['kind']
            else:
                sub_kind = c.tag
            if name:
                d[name] = sub
            else:
                children.append((sub_kind, sub))
    for kind, sub in children:
        if kind == 'bsdf' and 'bsdf' not in d:
            d['bsdf'] = sub
        elif kind == 'emitter' and 'emitter' not in d:
            d['emitter'] = sub
        else:
            d.setdefault('children', []).append(sub)
    # make texture file names absolute
    if d['kind'] == 'texture' and 'filename' in d:
        d['filename_abs'] = str((ctx.base / d['filename']).resolve())
    if d['kind'] == 'emitter' and d['type'] == 'envmap' and 'filename' in d:
        d['filename_abs'] = str((ctx.base / d['filename']).resolve())
    if d['kind'] == 'shape' and 'filename' in d:
        d['filename_abs'] = str((ctx.base / d['filename']).resolve())
    return d


def parse_scene(xml_path):
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    ctx = _Ctx(root, xml_path.parent)
    out = {'xml': str(xml_path.resolve()), 'base_dir': str(xml_path.parent.resolve()),
           'defaults': ctx.defaults, 'shapes': [], 'emitters': [], 'bsdfs': {}}
    sens = root.find('sensor')
    sd = parse_plugin(sens, ctx)
    film = sd.get('film') or next((c for c in sd.get('children', []) if c['kind'] == 'film'), None)
    for c in sd.get('children', []):
        if c['kind'] == 'film':
            film = c
    out['sensor'] = {
        'type': sd['type'],
        'fov': sd.get('fov'),
        'fov_axis': sd.get('fov_axis', 'x'),
        'to_world': sd.get('to_world', mat_identity()),
        'width': film.get('width') if film else None,
        'height': film.get('height') if film else None,
        'near_clip': sd.get('near_clip'),
    }
    for el in root:
        if el.tag == 'bsdf' and el.get('id'):
            out['bsdfs'][el.get('id')] = parse_plugin(el, ctx)
    idx = 0
    for el in root:
        if el.tag == 'shape':
            s = parse_plugin(el, ctx)
            s['index'] = idx
            idx += 1
            s.setdefault('to_world', mat_identity())
            # resolve the shape's bsdf id (if referenced)
            for c in el:
                if c.tag == 'ref':
                    s['bsdf_id'] = c.get('id')
            out['shapes'].append(s)
        elif el.tag == 'emitter':
            e = parse_plugin(el, ctx)
            e.setdefault('to_world', mat_identity())
            out['emitters'].append(e)
    return out


if __name__ == '__main__':
    import json, sys
    sc = parse_scene(sys.argv[1])
    print(json.dumps({'sensor': sc['sensor'], 'n_shapes': len(sc['shapes']),
                      'emitters': sc['emitters'],
                      'emitter_shapes': [ (s['index'], s.get('id'), s['type']) for s in sc['shapes'] if 'emitter' in s]}, indent=1))
