"""Rebuild one room of the experiments from Bitterli's scene files.

    python scenes/bitterli/make_scene.py kitchen PATH/TO/kitchen SCENES/kitchen [--views v0000,v0001]

PATH/TO/kitchen is the unpacked download of the scene from https://benedikt-bitterli.me/resources/ in its Mitsuba
version: the folder that holds scene_v3.xml, models/ and textures/. Rooms: kitchen, bedroom, classroom.

Five steps, each one run of Blender (the environment variable LP_BLENDER names the program):
  1. build_blend.py   the scene as a Blender file with its materials and lights (in the kitchen with the lamps that
                      were switched on for the experiments, lights_on_kitchen.json; the classroom is built without
                      lights and lit anew by apply_lights.py from lights_classroom.json)
  2. render_views.py  the photos: the 132 cameras of cameras_<room>.json, 640 x 360, Cycles, 1024 samples, a seed per
                      view; once as rendered (photos_raw/) and once denoised (images/, which the tools read)
  3. bare_scene.py    the geometry alone: every mesh becomes an object geo_NNN; materials, names, lights and the world
                      are removed
  4. make_merged.py   one mesh, without UV maps and attributes (their islands would outline the original objects)
  5. stitch.py        the mesh cut along every line where its surfaces touch or pass through each other (Blender's
                      exact self-intersection); nothing is moved or deleted

Result: SCENES/kitchen/scene.blend, cameras.json, images/, photos_raw/ - a scene folder as the main README describes.
SCENES/kitchen/_build/ keeps the intermediate files; gt.blend in it is the true scene (materials and lights), for
evaluation only. --views renders only the named views (a quick try; the scene folder then has only these cameras)."""
import os, sys, json, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = (os.environ.get('LP_BLENDER') or shutil.which('blender')
           or r'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')
# per room: the exposure of the photos (stops, Standard view transform), the samples of the photos as rendered, and
# for the kitchen which lamps are on
ROOMS = {'kitchen': {'exposure': -2.6672106120527093, 'spp': 1024, 'lights_on': 'lights_on_kitchen.json'},
         'bedroom': {'exposure': -3.0581813823363078, 'spp': 1024, 'lights_on': None},
         # the classroom was lit anew for the experiments (a sun through the windows, ceiling panels): lights_classroom.json
         'classroom': {'exposure': -2.1955914836524983, 'spp': 4096, 'lights': 'lights_classroom.json'}}


def blender(*args):
    r = subprocess.run([BLENDER, '-b'] + [str(a) for a in args])
    if r.returncode:
        sys.exit('Blender failed in: %s' % ' '.join(str(a) for a in args[:4]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('room', choices=sorted(ROOMS)); ap.add_argument('source'); ap.add_argument('out'); ap.add_argument('--views')
    a = ap.parse_args()
    room, src, out = ROOMS[a.room], os.path.abspath(a.source), os.path.abspath(a.out)
    W = os.path.join(out, '_build')
    P = lambda *p: os.path.join(W, *p).replace('\\', '/')
    os.makedirs(P('data'), exist_ok=True)
    if not os.path.isfile(os.path.join(src, 'scene_v3.xml')):
        sys.exit('no scene_v3.xml in %s' % src)

    # 1. the lit scene
    own = room.get('lights')                 # lights of our own instead of the scene's
    json.dump({'xml': os.path.join(src, 'scene_v3.xml'), 'out_blend': P('unlit.blend' if own else 'gt.blend'), 'mode': 'agent' if own else 'gt',
               'lights_on': os.path.join(HERE, room['lights_on']) if room.get('lights_on') else None, 'exposure': room['exposure'],
               'res': [1024, 576], 'tex_dir': P('textures'), 'report': P('build_report.json'), 'render': {'samples': 256}},
              open(P('cfg.json'), 'w'), indent=1)
    blender('--factory-startup', '--python', os.path.join(HERE, 'build_blend.py'), '--', P('cfg.json'))
    if own:
        blender(P('unlit.blend'), '--python', os.path.join(HERE, 'apply_lights.py'), '--', os.path.join(HERE, own), room['exposure'], P('gt.blend'))

    # 2. the photos, from our cameras
    cams = json.load(open(os.path.join(HERE, 'cameras_%s.json' % a.room)))
    views = a.views.split(',') if a.views else [f['view'] for f in cams['frames']]
    frames = [{'file_path': 'images/' + f['view'], 'transform_matrix': f['transform_matrix']} for f in cams['frames'] if f['view'] in views]
    json.dump({'camera_angle_x': cams['camera_angle_x'], 'frames': frames}, open(P('data', 'transforms_train.json'), 'w'))
    json.dump({'camera_angle_x': cams['camera_angle_x'], 'frames': []}, open(P('data', 'transforms_test.json'), 'w'))
    json.dump({'seed': 1, 'width': 640, 'height': 360}, open(P('data', 'mv_render_meta.json'), 'w'))
    blender(P('gt.blend'), '--python', os.path.join(HERE, 'render_views.py'), '--', P('data'), P('raw'), room['spp'], 0)
    blender(P('gt.blend'), '--python', os.path.join(HERE, 'render_views.py'), '--', P('data'), P('denoised'), 1024, 1)

    # 3. - 5. the geometry alone, as one stitched mesh
    blender(P('gt.blend'), '--python', os.path.join(HERE, 'bare_scene.py'), '--', P('bare'), P('raw'))
    blender(P('bare', 'scene.blend'), '--python', os.path.join(HERE, 'make_merged.py'), '--', P('merged'))
    blender(P('merged', 'scene.blend'), '--python', os.path.join(HERE, 'stitch.py'), '--', P('stitched'))

    shutil.copyfile(P('stitched', 'scene.blend'), os.path.join(out, 'scene.blend'))
    shutil.copyfile(P('bare', 'cameras.json'), os.path.join(out, 'cameras.json'))
    for name, d in (('images', 'denoised'), ('photos_raw', 'raw')):
        shutil.rmtree(os.path.join(out, name), ignore_errors=True)
        shutil.copytree(P(d, 'images'), os.path.join(out, name))
    print('\nscene folder: %s (%d views)\nnext:  python lptk3/prep.py %s\n       python lptk3/make_normals.py %s %s'
          % (out, len(frames), out, out, P('bare', 'scene.blend')))


if __name__ == '__main__':
    main()
