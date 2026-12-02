"""One set of Cycles render settings for every Blender render on the benchmark side (scene build, GT-in-Blender,
evaluation) and for the measurement tools. Logged with every render.

Choices (one-line sources):
- GPU OptiX, adaptive sampling off, denoiser off: the denoiser is nonlinear and biased (a flat colour came out 6.6%
  too bright); adaptive sampling makes the noise per pixel depend on the image.
- clamps 0: clamping makes light contributions non-additive (R1 targets: up to 43% per block).
- 64 bounces of every kind: the Mitsuba targets use max_depth 65 (= 64 bounces) for every scene.
- caustics on, blur_glossy 0: the Mitsuba path tracer does not filter or drop caustic paths.
- Blackman-Harris 1.5 px: Cycles default (the Mitsuba targets use a 1 px tent; only sub-pixel edge shape differs).
- Standard view transform, no look, gamma 1, 8-bit PNG without dither: matches the target encoding
  (sRGB of 2^exposure * linear, round to nearest).
"""
import bpy

SETTINGS = {
    'device': 'OPTIX', 'adaptive': False, 'denoise': False,
    'max_bounces': 64, 'diffuse_bounces': 64, 'glossy_bounces': 64, 'transmission_bounces': 64,
    'volume_bounces': 8, 'transparent_max_bounces': 128,
    'clamp_direct': 0.0, 'clamp_indirect': 0.0, 'caustics': True, 'blur_glossy': 0.0,
    'filter': 'BLACKMAN_HARRIS', 'filter_width': 1.5,
    'view_transform': 'Standard', 'look': 'None', 'gamma': 1.0, 'dither': 0.0,
}


def setup_gpu(scene):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = SETTINGS['device']
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == SETTINGS['device']
        scene.cycles.device = 'GPU'
    except Exception as e:  # noqa: BLE001
        print('GPU setup failed', e)


def apply(scene, samples=None, seed=None, exposure=None):
    """Fixed settings; exposure None keeps the file's exposure."""
    s = SETTINGS
    scene.render.engine = 'CYCLES'
    setup_gpu(scene)
    cy = scene.cycles
    if samples is not None:
        cy.samples = int(samples)
    if seed is not None:
        cy.seed = int(seed)
    cy.use_animated_seed = False
    cy.use_adaptive_sampling = s['adaptive']
    cy.use_denoising = s['denoise']
    cy.max_bounces = s['max_bounces']
    cy.diffuse_bounces = s['diffuse_bounces']
    cy.glossy_bounces = s['glossy_bounces']
    cy.transmission_bounces = s['transmission_bounces']
    cy.volume_bounces = s['volume_bounces']
    cy.transparent_max_bounces = s['transparent_max_bounces']
    cy.sample_clamp_direct = s['clamp_direct']
    cy.sample_clamp_indirect = s['clamp_indirect']
    cy.caustics_reflective = s['caustics']
    cy.caustics_refractive = s['caustics']
    cy.blur_glossy = s['blur_glossy']
    cy.pixel_filter_type = s['filter']
    cy.filter_width = s['filter_width']
    vs = scene.view_settings
    scene.display_settings.display_device = 'sRGB'
    vs.view_transform = s['view_transform']
    vs.look = s['look']
    vs.gamma = s['gamma']
    if exposure is not None:
        vs.exposure = float(exposure)
    scene.render.dither_intensity = s['dither']
    scene.render.film_transparent = False
    scene.render.resolution_percentage = 100
    im = scene.render.image_settings
    im.file_format = 'PNG'
    im.color_mode = 'RGB'
    im.color_depth = '8'


def log(scene):
    cy = scene.cycles
    return {'samples': cy.samples, 'seed': cy.seed, 'res': [scene.render.resolution_x, scene.render.resolution_y,
            scene.render.resolution_percentage], 'exposure': scene.view_settings.exposure,
            'view': scene.view_settings.view_transform, 'denoise': cy.use_denoising,
            'adaptive': cy.use_adaptive_sampling, 'bounces': cy.max_bounces,
            'clamp': [cy.sample_clamp_direct, cy.sample_clamp_indirect], 'version': bpy.app.version_string}
