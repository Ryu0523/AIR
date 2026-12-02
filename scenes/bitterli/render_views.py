"""Re-render the input photos of an existing multi-view set (same cameras, same per-view seeds) with other sampling
settings, e.g. to remove render noise. Data generation only.

blender -b <gt.blend> --python-exit-code 1 --python mv_rerender.py -- DATA_DIR OUT_DIR SPP DENOISE(0|1) [VIEWS(comma)] [EXR(0|1)]

- cameras: DATA_DIR/transforms_{train,test}.json (Blender c2w); the per-view seed is the one mv_render.py used
  (seed * 100003 + view index), the exposure and every other setting come from blsettings.apply like mv_render.py.
- DENOISE 1: OpenImageDenoise with albedo + normal guides, accurate prefilter, highest quality (the guides are the
  renderer's own feature passes; only the Combined image is denoised).
- writes OUT_DIR/images/<view>.png (8-bit sRGB, as the original inputs); EXR 1 also writes OUT_DIR/linear/<view>.exr
  (linear Combined) for checking. The transforms and the meta of DATA_DIR are copied, the meta gains 'rerender'.
"""
import bpy, sys, os, json, time, shutil
from mathutils import Matrix

argv = sys.argv[sys.argv.index('--') + 1:]
DATA, OUT, SPP, DEN = argv[0], argv[1], int(argv[2]), int(argv[3])
VIEWS = argv[4].split(',') if len(argv) > 4 and argv[4] else None
EXR = len(argv) > 5 and argv[5] == '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blsettings  # noqa: E402

meta = json.load(open(os.path.join(DATA, 'mv_render_meta.json')))
sc = bpy.context.scene
blsettings.apply(sc, samples=SPP)
sc.render.resolution_x, sc.render.resolution_y = meta['width'], meta['height']
cy = sc.cycles
if DEN:
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    cy.denoising_prefilter = 'ACCURATE'
    if hasattr(cy, 'denoising_quality'):
        cy.denoising_quality = 'HIGH'
    if hasattr(cy, 'denoising_use_gpu'):
        cy.denoising_use_gpu = True
frames = {}
for split in ('train', 'test'):
    for f in json.load(open(os.path.join(DATA, 'transforms_%s.json' % split)))['frames']:
        frames[os.path.basename(f['file_path'])] = f['transform_matrix']
names = sorted(frames) if VIEWS is None else VIEWS
os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
if EXR:
    os.makedirs(os.path.join(OUT, 'linear'), exist_ok=True)
cam = sc.camera
seed = int(meta.get('seed', 1))
t0 = time.time()
for n, v in enumerate(names):
    cam.matrix_world = Matrix(frames[v])
    cy.seed = seed * 100003 + int(v[1:])
    bpy.ops.render.render(write_still=False)
    rr = bpy.data.images['Render Result']
    im = sc.render.image_settings
    if hasattr(im, 'media_type'):
        im.media_type = 'IMAGE'
    im.file_format = 'PNG'; im.color_mode = 'RGB'; im.color_depth = '8'
    rr.save_render(os.path.join(OUT, 'images', v + '.png'), scene=sc)
    if EXR:
        im.file_format = 'OPEN_EXR'; im.color_depth = '32'; im.exr_codec = 'ZIP'
        rr.save_render(os.path.join(OUT, 'linear', v + '.exr'), scene=sc)
    if n % 10 == 0:
        print('view', n, 'of', len(names), round(time.time() - t0, 1), 's', flush=True)
for split in ('train', 'val', 'test'):
    p = os.path.join(DATA, 'transforms_%s.json' % split)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, os.path.basename(p)))
meta['rerender'] = {'from': DATA, 'spp': SPP, 'denoise': bool(DEN), 'views': len(names), 'settings': blsettings.log(sc),
                    'seconds': round(time.time() - t0, 1)}
json.dump(meta, open(os.path.join(OUT, 'mv_render_meta.json'), 'w'), indent=1)
print('done', len(names), 'views in', round(time.time() - t0, 1), 's')
