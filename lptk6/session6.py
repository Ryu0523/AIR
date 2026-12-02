"""lptk6 session: tools for an agent. Everything about brightness (strengths, colours, materials, whether a difference
matters) the tools measure and report, and you decide; geometry (directions, positions, sizes) you may measure
yourself (YOUR OWN GEOMETRY below). There is no fixed order: call any tool at any time; when an albedo looks wrong, go
back to the lights or the regions, refit, look again. Lights are never placed by the tools and never aligned to
fixture geometry.

Run it resident (server6.py) and call it with client6.py (help: this manual; help '["region"]': one tool's notes; a
failing call returns the traceback).

THE SCENE: one mesh of the room with no objects, names, materials or texture layout (surfaces that touch are stitched
together); the photos are the training views. Coordinates: a view is its name ('v0012'); pixel (x, y) of a photo has x
to the right, y down, origin at the top-left corner; lights and points use the scene's world coordinates (metres).

REGIONS (what is one material). Outline on a photo the surfaces that are one material; a region shares its highlight
(metallic, metal colour, roughness, the dielectric reflectance F0) over all its texels, while the diffuse colour stays
per texel. A region holds what the outline's view sees inside it; add the same surface seen in other views with more
outlines (region_edit). Everything you do not outline is the 'default' region (facts: not metal, matte).
    s.region(name, view, polygon=[[x, y], ...] | box=[x0, y0, x1, y1])   a new region
    s.region_edit(name, add=[outline, ...], remove=[outline, ...])      outline = {'view': v, 'polygon': ...}, {'view': v, 'box': ...}
    s.region_edit(name, put_back=[n, ...])  a glass region: groups n of the last map_glass() go back into the geometry
    s.region_remove(name)                 its surfaces go back to the default region
    s.region_facts(name, metal=, finish=, translucent=, glass=, uniform=)   what the region is (see FACTS)
    s.regions()                           every region: texels, faces, area, views that see it, facts
    s.map_regions(view)                   the regions in colour over the photo, with a legend
    s.map_glass()                         what your glass facts took out of the geometry, group by group (faces that touch),
                                          largest first: area, place in the room, facing, and one sheet of pictures
                                          (page=2, ... for the smaller groups)
    s.map_glass(view)                     the same over one photo: every pixel tinted whose first surface was taken out
FACTS settle what the photos cannot (the fits report what the photos leave open). Each is a tendency: among the
material solutions the photos cannot tell apart, the fit takes the one nearest to the fact; if the photos clearly
contradict it, the fit stops at the edge of what they allow and reports a contradiction (with how much it matters).
    metal=True / False            metal or not (dielectric). Say it for every region you outline: a dark metal and a
                                  dielectric highlight can look alike. It is held, not fitted: a metal has no diffuse
                                  layer at all, a non-metal no metal layer. The report says when the photos would fit
                                  better the other way (then check the region); for a region without the fact,
                                  'metallic_range_photos_allow' shows what the photos leave open
    finish='matte' | 'polished'   no highlight layer (F0 toward 0) | as smooth as the photos resolve
    translucent=True | 'sheer' | 'diffusing'
                                  a thin sheet that lets light through: curtains, cloth, paper or fabric shades, frosted
                                  sheets, blinds. 'sheer': you see shapes through it (a net curtain, voile): it only lets
                                  light straight through. 'diffusing': it glows but shows no shapes (a lamp shade, a
                                  frosted sheet, thick cloth): it only lets light through diffusely. True: both, when
                                  you cannot tell. Its photo = its own reflection + light coming through; it gets its own
                                  fit: one reflectance and two transmissions (straight, diffuse) per sheet. What is
                                  behind it where no photo saw (a window frame, the wall behind it) is taken as
                                  unknown, not guessed. It is taken to absorb nothing (reflection + transmission = 1):
                                  the photos fix the transmission times the light behind it, and this takes the least
                                  light that fits. How well this split is known shows in the error of the strength
                                  of the light behind the sheet
    mirror=True                   a mirror: no diffuse layer, perfectly smooth (the photos cannot resolve that), rays
                                  reflect on it. Only its reflectance is measured: what the photos show in it against
                                  the same surfaces photographed directly. For real mirrors, not for glossy paint
    glass=True | 'seen'          clear glass. True: only what is behind it shows (window panes). 'seen': the photos show
                                  the glass itself, its outline and its highlights (a drinking glass, a vase, a bottle, a
                                  lamp's globe or glass shade, glass balls); the export then draws it for the cameras, with
                                  its reflections. Left out of both, a glass object comes out solid, grey or black.
                                  Either way it is taken out of every ray,
                                  with its other face (a pane's back, a globe's inside) where the photos cannot tell it
                                  from the outline's surface. It is taken out face by face of the mesh: a face goes
                                  when most of its photographed texels are in the region, so a pane your outlines
                                  cover only in part stays in every ray's way (regions() says what a glass region
                                  still holds: 'still_in_geometry'). An outline added to a glass region is glass
                                  too. An outline on a photo holds everything that view sees inside it: beside a pane
                                  that is its frame, its sill and the wall of the window's recess, and where they fill
                                  most of a face that face goes with the glass and leaves a hole. An outline drawn
                                  where the glass is already out holds what is behind it (the next layer). Once out, a
                                  face is in no other tool's view: after the reload look at map_glass(), which lists
                                  everything taken out group by group with a picture of each; every group should be a
                                  pane or a glass object. A glass object's hidden faces (its inside, its far side) go
                                  with the faces you outline; outline it in every view that shows another side of it. region_edit(name, put_back=[group numbers]) puts the others back (or
                                  remove=[an outline on them in a view that shows them]). Applied at your next call that is not a region call (region, region_edit,
                                  region_facts): give
                                  all glass facts in a row, the scene reloads once (a few minutes the first time for a
                                  new glass set); the material fit is dropped and must be run again
    uniform='plain' | 'textured'  your judgement that the region's albedo is one colour (plain paint) or one stationary
                                  texture (wood, cloth): the light fit reads the brightness pattern inside it as light.
                                  Never on posters, paintings, gradients, stains
LOOKING (images are written to your work folder; open them)
    s.look(views=12)              your scene as export writes it, rendered from the photos' cameras, each picture next to its
                                  photo (after fit_materials(all=True); denoised, for your eyes, nothing is measured).
                                  A number: that many views, chosen to show together the most surface; or a list of names
    s.look_at(view, [x0, y0, x1, y1])   one place enlarged: the photo, your scene, your regions in colour
    s.views()                     view names and a labelled contact sheet of all views
    s.photo(view)                 one photo
    s.point(view, x, y) / s.points(view, [[x, y], ...])   region, 3D point, normal (facing the camera), photo value,
                                  (on a translucent region also 'behind': the first surface behind the sheet there)
                                  clipped, material (after fit_materials)
    s.extent(region)              bounding box and the area-weighted principal plane of the region's faces
    s.map_crop(view, region) / s.map_saturation(view) / s.map_crossview(view) / s.map_mirror(view)
YOUR OWN GEOMETRY (data only: these calls measure and judge nothing; files go to your work folder; the module
lpgeo.py in your work folder reads them and does the camera maths: import lpgeo; print(lpgeo.__doc__))
    s.cameras()                   every view's camera -> cameras.npz: names, c2w (n, 4, 4) camera to room (the camera
                                  looks along its -z, x to the right, y up), f (focal length in pixels), W, H.
                                  A room point P in a view: pc = (P - c2w[:3, 3]) @ c2w[:3, :3], depth = -pc[2],
                                  x = W / 2 + f pc[0] / depth, y = H / 2 - f pc[1] / depth; the centre of pixel
                                  (i, j) is (i + 0.5, j + 0.5)
    s.geometry(view)              the view's per-pixel geometry -> geom_<view>.npz: pos (H, W, 3) the room point each
                                  pixel shows (NaN: no surface), normal (H, W, 3) facing the camera, region (H, W)
                                  index into regions (-1: none), translucent (H, W), regions (names), and the camera
    s.cast(path, through=False)   your rays -> what they meet. path: an .npz in your work folder with O (n, 3) origins
                                  and D (n, 3) directions -> <path>_hits.npz: t (distance to the first surface, inf:
                                  none), pos, normal (facing the origin), region, regions. through=True: on through
                                  the regions you marked translucent (as the 'behind' of points). Clear glass you
                                  marked is not in the geometry
LAMPS AND LIGHTS
    s.patch(view, x, y) / s.patch(view, box=[...])   a lamp you see -> its clipped patch (+ image), whether it is clipped
                                  from every direction that sees it (a lamp) or only in some views (a reflection), and
                                  'extent': where the patch is and how large (centre, normal, sizes along its two main
                                  axes, room coordinates): the lamp as the photos show it; a light may start from it
    s.mark_lamp(light, view, x, y | box)   that patch is light `light` itself: the explicit light carries its light, and its
                                  radiance is evidence for that light (never its position or size)
    s.unmark_lamp(light)
    s.add_light(dict) / s.set_light(name, **values) / s.remove_light(name) / s.set_world(rgb) / s.lights()
        types: point (location), spot (location, direction, spot_size, spot_blend), area (location, direction, size
        [sx, sy], xaxis, shape 'rect' or 'disk': a disk fills the ellipse inside that rectangle, for round openings
        and round panels), sun (direction it travels, angle); a light strip or tube is a thin area light; 'x' = RGB
        strength (the fit sets it)
        An area light is, in your model and in the exported scene, an opaque surface that shines to one side with
        one radiance: what lies behind its face is hidden by it, from the cameras and from the room's light, and
        what stands in front of it shades it. So it goes where the surface that shines is, behind whatever the
        photos show in front of that surface: a window's light at the pane, with the frame, the bars and the sill
        in front of it (they stay in the picture and block part of the light, as in the photos), not on the
        room's side of the opening.
        add_light replies with 'within_1pct' / 'within_10pct': the share of the light's own light that meets
        geometry within 1% / 10% of 'distance', its typical distance to the photographed surfaces (frames and bars
        in front of a light block some of it and belong there; a light sunk into a wall or into its fixture is
        blocked too). For an area light, add_light and set_light also reply with 'behind_face', as do the fit
        report and export: the pixels of all photos that look at the light's face (the camera on its shining
        side, nothing in between), by what the photo shows there behind the face ('shows': nothing; a texel you
        marked as this lamp; one marked as another lamp; a clipped pixel; a pixel that is not clipped), and for
        the pixels that are not clipped the photos' median next to the light's 'radiance', how far behind the
        face their surfaces lie ('metres_behind' at 5 / 25 / 50 / 75 / 95 % of those pixels) and their regions.
        At all of these pixels the exported scene shows the light's face, not what is behind it. Under the
        scene's own lights the face carries the photos' own picture of that place (flat on the face, the same
        from every side; in a channel the photos clip, at least the light's radiance); under any other light the
        face is black. The surfaces you mark as a lamp show the cameras their photo in the same way, unless every
        photo sees them only through a light's face, and so does the sky where the photos look past the scene
        (the world's light in the room stays the fitted one). What the light sends into the room is its fitted strength either way. A
        pixel that is not clipped shows a surface whose brightness the photos know: the shining surface itself
        lies right behind the face; anything else there (a frame in front of the pane, the body of a fixture
        around its lamp) is hidden by your light: it is no longer a surface of the room. 'marked_in_front': of
        the texels you marked as this lamp, those that lie on the shining side of the face (inside its outline):
        how many, of how many, how far in front. The face hides only what is behind it: marked surfaces in front
        of it stand out of the face in the exported scene (pieces of the fixture sticking through a flat bright
        sheet) and stand between the light and the room. lights() gives the short form for every area light as
        it is now: 'face_pixels' (the photo pixels that look at its face), 'face_not_clipped' (the share of them
        that are not clipped), 'face_behind_m' (how far behind the face those show their surface, the median),
        'face_marked_in_front' (the marked texels in front of the face); set_light(name) with no values replies
        with all of it.
    s.fit(free) / s.try_fit(free)  free: [[light, param], ...]; params x (strength), location, direction, size, angle;
                                  ['world', 'x']. Evidence: the uniform regions (after fit_materials their diffuse part),
                                  the lamps you marked, the translucent regions. In the report:
                                  - every strength with its error, also in its own units. "does not tell this light
                                    from none": the photos cannot say how strong it is (0 fits as well as the upper
                                    end given); that is not "the light is not needed". Its profile shows what the
                                    evidence does with it at strengths that matter;
                                  - 'ties_released': what your tied lights would take each on its own, and how much
                                    better that fits (z above 2: the photos say they differ). The ties are kept;
                                  - 'brighter_than_white': the surfaces that are brighter than a white surface could
                                    be under your lights, as a share of all the light leaving the photographed
                                    surfaces, by region and by place. Your model reads that light from the photos,
                                    but nothing in it sends it, so the exported scene lacks it. Each place is a lamp
                                    or screen (mark_lamp and give it a light), part of something translucent you did
                                    not mark (add it to that region), or lit by a light that is missing or too weak;
                                  - 'behind_face', per area light: what the photos show behind its face, which the
                                    light hides in the export (see add_light).
                                  A fit with a light's geometry free takes minutes: strengths first, geometry only
                                  where the report or the maps ask for it
    s.compare([version, ..., 'now'])  lights of versions (numbers or labels) scored on the same evidence (two fits' own F are not comparable)
    s.tie_lights(b, a) / s.untie_lights(b)   light b is the same kind as light a (two windows onto the same daylight):
                                  lights with a surface (area lights) keep the same radiance, so their watts follow
                                  their areas; lights without one keep the same watts
    A light behind something translucent (a window behind a curtain): mark the sheet translucent, put the light behind
    it, fit it. A lamp inside a glass globe: mark the globe glass and put the light inside.
    'surface_views' in the report, per area light: what the photos show where the cameras look straight at the light's
    own surface (how many such points, the share that is clipped, the photos' median where they are not clipped), next
    to the light's radiance. The exported light is a surface that shines with that radiance: where the photos see its
    place darker and unclipped, no such light is there (give it another strength, shape or place, untie it, or use
    another kind of light; a light that stands for the sky seen through clear glass is the world).
    What the report says per translucent region ('curtains'): its reflectance and transmissions; 'tau_s_measured': the
    straight transmission measured where a photographed surface is seen through the sheet (held when the photos
    determine it; the reflectance then takes what is left: a sheet absorbs nothing); 'brighter_behind_share': the
    share of the light in its photos that is more than what is behind the sheet could send if it does not shine (a
    surface there sends at most what a white one would under your lights): a light behind it is missing, too small
    or too weak. The views of a light through a sheet fix its strength, not its outline: where a light is and how
    large is your judgement from the photos (`points` on a pixel of a translucent region also gives what is behind
    the sheet there; a marked patch's `extent`), and the fit moves a light only by the light it throws into the room; 'without_your_statement' (sheer /
    diffusing regions): what the photos give without it and the fit's F with and without (a much lower F without it
    says the statement does not fit the photos; it is kept, you decide).
    s.map_outlines(view, names=[...]) / s.map_missing_light(view) / s.map_uniform_residual(view, region)
    s.imprint(view, box=[...] | region=) / s.imprint_try(light, view, box=| region=, sure=True) / s.imprint_apply()
        for a light the uniform regions cannot fix (a spot whose pool falls on furniture or a patterned floor): you
        look at the albedo map (map_albedo) and judge "this area is one albedo; the pool / shadow / gradient I see in
        it is light". imprint: how strong that imprint is and which lights could explain it (ordered, measured).
        imprint_try: that light alone refitted (shape and strength) with your area as one more uniform group
        (sure=True) or only compared (sure=False): the imprint after, the change of every group's misfit, the side
        effects elsewhere. Not kept until imprint_apply()
MATERIALS (lights held)
    s.fit_materials(views=[...]) or s.fit_materials(all=True)
        per texel the albedo; per region metallic, metal colour, roughness, F0, with what the photos decide and how
        each fact was applied; per translucent region its reflectance and transmissions; per mirror its reflectance.
        The whole scene takes minutes (the reply gives the seconds per stage).
    s.map_albedo(view) / s.map_material(view, what)   what: metallic, roughness, F0, metal_colour, clipped
    s.render_check(views=None, spp=128)   the export rendered with Cycles from training views, compared with the photos
VERSIONS / EXPORT
    s.save(label) / s.versions() / s.rollback(id)   a version holds the state, the regions and the material fit
    s.export(path.blend)          the scene with the lights, world and the last full-scene material fit
"""
import os, sys, json, time, copy, hashlib, shutil, gc, math
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core4, adjust4, fitlights4, imprint4, lamps4, maps4, viewmap, regions6

PER_ROW = ('albedo', 'diffuse', 'metallic', 'roughness', 'F0', 'metal_colour', 'clipped', 'E', 'fit')
K_TWINS = 4                  # neighbours asked for when mapping texels by their centres (coincident twins: computation)
FIT_INTERNAL = ('cov', 'cov_groups', 'free_index')
KEEP_CHECKS = 3              # exported states kept under work/render_check (disk only)
LOOK_SPP = 256               # samples of the pictures of look / look_at (denoised; only how clean they are)
LOOK_AT_SCALE = 3            # look_at renders its view at so many times the photos' resolution (how closely one can look)
LOOK_AT_SPP = 48             # at that resolution, the samples of a finished frame of the film (denoised too)
LOOK_NOTE = ('open every picture and compare it with its photo, place by place. Anything that is not the same thing (a colour, '
             'a bright or dark patch, an edge that is ragged, something solid that should be see-through, something missing or '
             'extra, a lamp that is off, a surface that mirrors or does not) has a cause in your regions, facts or lights. '
             'look_at(view, box) shows a place enlarged with the regions there; points tells what a pixel is')
# what every light type needs (lights4.sample reads them)
LIGHT_FIELDS = {'point': ('location',), 'spot': ('location', 'direction'), 'area': ('location', 'direction', 'size'),
                'sun': ('direction',)}
DEFAULT_FACTS = {'metal': False, 'finish': 'matte', 'translucent': False, 'glass': False, 'mirror': False, 'uniform': None}
NEW_FACTS = {'metal': None, 'finish': None, 'translucent': False, 'glass': False, 'mirror': False, 'uniform': None}
FACT_VALUES = {'metal': (None, True, False), 'finish': (None, 'matte', 'polished'), 'translucent': (True, False, 'sheer', 'diffusing'),
               'glass': (True, 'seen', False), 'mirror': (True, False), 'uniform': (None, 'plain', 'textured')}
# calls that do not use the light model: after a region call they run without bringing it up to date first (STEP26: a
# region call recorded its outline and then recomputed the face fill and more, 11-16 s each in bedroom)
# Regions from a box in room coordinates: not offered (user, 2026-11-12, on outlining by room coordinates: "这个听起来也不靠谱").
# The code path stays for saved states; the calls refuse it. In the first bedroom run of the fourth full test the agent
# found it through the single-tool help and made every region from room boxes: that run is kept apart as a side run.
ROOM_BOXES = False
GLASS_NOTE = ('the glass set changed: it is taken out of the geometry at your next call that is not a region call (region, '
              'region_edit, region_facts): one scene reload for all the outlines and glass facts given in a row; the material fit '
              'is dropped then')
REGION_CALLS = ('region', 'region_edit', 'region_facts')      # calls that shape regions: a pending glass change waits for them
GLASS_GROUPS_NOTE = ('each group: faces your glass facts took out that touch each other, in the view that sees the group with '
                     'the most pixels (left the photo, right the same with the group tinted and outlined in yellow; other taken-out faces lightly tinted). '
                     'facing: the directions its faces look along, with their shares of its area. A pane is a flat sheet in '
                     'its window; a glass object is a closed shape of its own. A group that faces another way, lies inside the room, or is a whole surface behind the panes '
                     'is something else your outlines held (the wall of a recess, a sill, a frame, furniture in front of the '
                     'window, what the window looks out on): judge each from its picture. region_edit(name, put_back=[group '
                     'numbers]) puts groups back into the geometry; the numbers are those of this listing and change when the '
                     'glass set changes, so give every group you put back in one call. Later pages hold the smaller groups')
BEHIND_FACE_NOTE = ("the pixels of the photos that look at this light's face (the camera on its shining side, nothing in "
                    "between), by what they show behind it. An area light is an opaque shining surface in your model and in "
                    "the export: at these pixels the export shows the light's face, and what lies behind it is no longer a "
                    "surface of the room (manual: LAMPS AND LIGHTS, add_light)")
ROOM_BOX_NOTE = ("a region is outlined in a photo: give a view with a polygon or a box in pixels (several outlines in one "
                 "region_edit call are fine). Boxes in room coordinates are not offered.")
LIGHT_CALLS = {'region', 'region_edit', 'region_remove', 'region_facts', 'regions', 'map_regions', 'views', 'photo', 'point',
               'points', 'extent', 'map_crop', 'map_saturation', 'map_crossview', 'patch', 'mark_lamp', 'unmark_lamp', 'lights',
               'add_light', 'set_light', 'remove_light', 'set_world', 'tie_lights', 'untie_lights', 'versions', 'save',
               'cameras', 'geometry', 'cast', 'map_glass'}
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255],
                    [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0], [255, 215, 180]])


def _js(x):
    """JSON-safe copy (numpy -> lists, large arrays summarised)"""
    if isinstance(x, dict):
        return {str(k): _js(v) for k, v in x.items() if k not in ('rows', 'reflectance')}
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else {'array': list(x.shape)}
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if torch.is_tensor(x):
        return _js(x.detach().cpu().numpy())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _r(x, d=4):
    return np.round(np.asarray(x, float), d).tolist()


class Session6:
    def __init__(self, scene_dir, work, photos=None):
        self.scene_dir, self.work = scene_dir, work
        # the scene's own photos (the denoised renders: the method's input) unless another folder is given. (Until
        # STEP26 the renders before denoising, photos_raw, were the default for the per-view observations: their
        # noise dithers the 8-bit steps away. But where those renders are noisy the per-texel albedo is too: kitchen,
        # walls: spread 0.22 against 0.13, medians of walls / ceiling / cabinets 4-5% lower, and twice the light lost
        # where the export clips an albedo above 1.)
        self.photos = os.path.abspath(photos) if photos else None
        os.makedirs(work, exist_ok=True)
        self.t0 = time.time()
        self.state = {'regions': [{'name': 'default', 'facts': dict(DEFAULT_FACTS), 'outlines': [], 'glass_faces': []}],
                      'lights': [], 'world': [0.0, 0.0, 0.0], 'lamps': {}, 'ties': {}, 'photos': self.photos, 'tau_s': {},
                      'light_cov': None, 'sheets': {}, 'mirror_tint': {}}
        self._dirty = True
        self.vdir = os.path.join(work, 'versions'); os.makedirs(self.vdir, exist_ok=True)
        self.last_try = None; self.mat = None; self.S = None; self.M = None
        self.fits = []
        self.mat_gen = 0
        self.last_mat_views = None
        self.check_history = []
        self.reg_row = None
        self._load()

    # ------------------------------------------------------------------ state
    def _say(self, *a):
        print('[t+%.0fs]' % (time.time() - self.t0), *a)

    def _names(self):
        return [r['name'] for r in self.state['regions']]

    def _rid(self, name):
        n = self._names()
        if name not in n:
            raise ValueError('no region %r; regions: %s' % (name, n))
        return n.index(name)

    def _glass_faces(self):
        return sorted({int(f) for r in self.state['regions'] if r['facts'].get('glass') for f in r.get('glass_faces', [])})

    def _load(self, reg_row=None):
        """(re)load the scene for the current glass set. The regions follow the texels' 3D centres from the old scene
        (reg_row given: used as it is, for a version saved on this glass set); lamp patches follow their stored
        centres; the material fit is dropped (the texels changed)."""
        t0 = time.time()
        old = None
        if self.S is not None and reg_row is None and self.reg_row is not None:
            S = self.S
            old = {'C': S.texel_centres(), 'lab': self.reg_row.copy(), 'bface': S.base_face[S.fo], 'cell': S.cell.copy()}
            self.S = self.M = None; lamps4._cache.clear()
            gc.collect(); torch.cuda.empty_cache()
        elif self.S is not None:
            self.S = self.M = None; lamps4._cache.clear(); gc.collect(); torch.cuda.empty_cache()
        self.S = core4.Scene4(self.scene_dir, verbose=False, glass=self._glass_faces(), photos=self.photos)
        S = self.S
        if reg_row is not None and len(reg_row) == S.nobs:
            self.reg_row = np.asarray(reg_row, np.int32)
        elif old is not None:
            self.reg_row = self._map_labels(old)
        else:
            self.reg_row = np.zeros(S.nobs, np.int32)
        self.M = adjust4.Model(S, copy.deepcopy(self.state['lights']), world=self.state['world'])
        self.M.tau_s = {k: list(v) for k, v in (self.state.get('tau_s') or {}).items()}
        self.M.sheets = copy.deepcopy(self.state.get('sheets') or {})
        lc = self.state.get('light_cov')
        self.M.light_cov = None if not lc else {'free': [tuple(t) for t in lc['free']], 'cov': np.asarray(lc['cov'], float)}
        self.fL0 = S.fL.copy()
        self._vmaps = {}
        self.mat = None; self.mat_gen += 1
        lamp_rep = self._resolve_lamps()
        self._apply_labels()
        self._say('scene %s: %d faces, %d observed texels, %d views, glass faces %d (%.0fs)'
                  % (os.path.basename(self.scene_dir.rstrip('/\\')), len(S.F), S.nobs, len(S.vnames), len(S.glass), time.time() - t0))
        return {'seconds': round(time.time() - t0, 1), 'texels': int(S.nobs), 'glass_faces': len(S.glass), 'lamps': lamp_rep}

    def _map_labels(self, old):
        """the old scene's region of every texel carried to the new texels: the nearest old texel centre (among
        coincident twins the one on the same face of the full mesh), within a texel cell; texels that had no
        counterpart (seen behind glass taken out, or faces back from glass) take the region whose glass faces they
        are on, else the default region"""
        from scipy.spatial import cKDTree
        S = self.S
        Cn = S.texel_centres(); bf = S.base_face[S.fo]
        d, i = cKDTree(old['C']).query(Cn, k=K_TWINS, workers=-1)
        i = np.minimum(i, len(old['C']) - 1)
        same = np.isfinite(d) & (d == d[:, :1]) & (old['bface'][i] == bf[:, None])
        col = np.where(same.any(1), same.argmax(1), 0)
        n_ = np.arange(len(Cn))
        src = i[n_, col]; dd = d[n_, col]
        lab = np.where(dd <= np.maximum(S.cell, old['cell'][src]), old['lab'][src], 0).astype(np.int32)
        for rid, r in enumerate(self.state['regions']):
            gf = r.get('glass_faces') or []
            if gf and not r['facts'].get('glass'):
                lab[np.isin(bf, gf)] = rid
        return lab

    def _apply_regions(self):
        """the regions, translucent sheets, mirrors and lamp patches into the scene's labels (quick). What the light
        model keeps for them (the camera averages behind the sheets, the face fill, the cached measured light) is
        brought up to date by _ensure at the next call that uses the model."""
        S = self.S
        names = self._names()
        S.set_regions(self.reg_row, names, held=[i for i, r in enumerate(self.state['regions'])
                                                 if r['facts'].get('translucent') or r['facts'].get('mirror') or r['facts'].get('glass')])
        S.set_translucent([r['name'] for r in self.state['regions'] if r['facts'].get('translucent')])
        lnames = [nm for nm, rs in self.lamp_rows.items() if any(len(r) for r in rs)]
        if lnames:          # every lamp texel with the light it was marked as (a texel marked twice keeps the first)
            rr = np.concatenate([self._lamp_rows(nm) for nm in lnames])
            ll = np.concatenate([np.full(len(self._lamp_rows(nm)), i, np.int64) for i, nm in enumerate(lnames)])
            rows, first = np.unique(rr, return_index=True)
            S.set_emitter_rows(rows, lamp_of=ll[first], names=lnames)
        else:
            S.set_emitter_rows(None)
        mir = [i for i, r in enumerate(self.state['regions']) if r['facts'].get('mirror')]
        tint = self.state.get('mirror_tint') or {}
        S.set_mirrors(mir, [tint.get(names[i], [1.0, 1.0, 1.0]) for i in mir])
        self.M.sheet_mode = {r['name']: r['facts']['translucent'] for r in self.state['regions']
                             if r['facts'].get('translucent') in ('sheer', 'diffusing')}
        self._dirty = True

    def _ensure(self):
        """the light model up to date with the regions (after region calls): once, before a call that uses it"""
        core4.gpu_cap()       # PyTorch's share of the card: beyond it a call ends with an error, not in system memory
        # the face fill's albedo: the last material fit, when there is one (adjust4.Model.face_fill)
        self.M.fill_albedo = (self.mat['rows'], self.mat['albedo']) if self.mat is not None else None
        self._gloss_sync()
        if not getattr(self, '_dirty', True):
            return
        M = self.M
        M._key = None
        M.invalidate()
        M.refresh()
        self._dirty = False

    def _gloss_sync(self):
        """the highlight readings (core4.set_gloss) follow the session's material fit and lights: set from the fit the
        session holds (also after a rollback), dropped when it holds none, and the lights their light samples use
        brought up to date. Before every call (STEP26 section 44); a change drops the cached measured light."""
        S = self.S
        if not getattr(self, 'gloss_on', True):
            if getattr(S, 'gloss', None) is not None:
                S.set_gloss(None, None, None, None, None, None, None, None); self.M.invalidate()
            self._gloss_key = None
            return
        key = None if self.mat is None else (self.mat_gen, json.dumps(_js({'l': self.M.lights, 'w': np.asarray(self.M.world, float).tolist()}), sort_keys=True, default=float))
        if key == getattr(self, '_gloss_key', 0):
            return
        if self.mat is None:
            S.set_gloss(None, None, None, None, None, None, None, None)
        else:
            q = self.mat
            lamp = self._lamp_mask()[q['rows']]
            ok = ~lamp & ~np.asarray(q['clipped'], bool)
            m_ = np.asarray(q['metallic'], np.float32)[ok]
            S.set_gloss(q['rows'][ok], np.asarray(q['diffuse'], np.float32)[ok], m_, m_[:, None] * np.asarray(q['metal_colour'], np.float32)[ok],
                        np.asarray(q['F0'], np.float32)[ok], np.asarray(q['roughness'], np.float32)[ok] ** 2, self.M.lights, self.M.world)
        self._gloss_key = key
        self.M.invalidate()

    def _apply_labels(self):
        self._apply_regions()
        self._ensure()

    def _sync(self):
        self.state['lights'] = [adjust4._clean(L) for L in self.M.lights]
        self.state['world'] = np.asarray(self.M.world, float).tolist()
        self.state['tau_s'] = {k: np.asarray(v, float).tolist() for k, v in (getattr(self.M, 'tau_s', None) or {}).items()}
        self.state['sheets'] = _js(getattr(self.M, 'sheets', None) or {})
        lc = getattr(self.M, 'light_cov', None)
        self.state['light_cov'] = None if lc is None else {'free': [list(t) for t in lc['free']], 'cov': np.asarray(lc['cov'], float).tolist()}

    def _rows_of(self, names):
        ids = [self._rid(n) for n in ([names] if isinstance(names, str) else names)]
        return np.nonzero(np.isin(self.reg_row, ids))[0]

    def _lamp_mask(self):
        if getattr(self.S, 'emit_row_t', None) is not None:
            return self.S.emit_row_t.cpu().numpy()
        return np.zeros(self.S.nobs, bool)

    def _out(self, name):
        return os.path.join(self.work, name)

    # ------------------------------------------------------------------ lamp patches: stored as texel centres
    def _resolve_lamps(self):
        from scipy.spatial import cKDTree
        S = self.S
        self.lamp_rows, rep = {}, {}
        tree = None
        for light, ps in self.state['lamps'].items():
            for p in ps:
                cs = np.asarray(p.get('centres', []), np.float64).reshape(-1, 3)
                if not len(cs):
                    rows = np.zeros(0, np.int64)
                else:
                    if tree is None:
                        tree = cKDTree(S.texel_centres())
                    d, i = tree.query(cs, workers=-1)
                    ok = d <= S.cell[np.minimum(i, S.nobs - 1)]
                    rows = np.unique(i[ok])
                self.lamp_rows.setdefault(light, []).append(rows)
                rep.setdefault(light, []).append({'view': p['view'], 'texels_stored': int(len(cs)), 'texels': int(len(rows))})
        return rep

    def _lamp_rows(self, light):
        rs = [r for r in self.lamp_rows.get(light, []) if len(r)]
        return np.unique(np.concatenate(rs)) if rs else np.zeros(0, np.int64)

    def _lamp_views(self):
        return {n: self._lamp_rows(n) for n in self.state['lamps']}

    # ------------------------------------------------------------------ regions
    def _region_reply(self, rid, view=None, taken=None):
        S = self.S
        m = self.reg_row == rid
        faces = np.nonzero(S.reg_face == rid)[0]
        rep = {'region': self._names()[rid], 'texels': int(m.sum()), 'faces': int(len(faces)),
               'area_m2': round(float(S.Af[faces].sum()), 4), 'facts': self.state['regions'][rid]['facts']}
        if taken:
            rep['taken_from'] = taken
        if view is not None:
            k = regions6.view_index(S, view)
            rm = viewmap.rows_of_view(S, k)
            img = maps4.photo(S, S.vnames[k]).copy()
            sel = (rm >= 0) & m[np.maximum(rm, 0)]
            img[sel] = (0.45 * img[sel] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
            rep['image'] = maps4._save(img, self._out('region_%s_%s.png' % (rep['region'], S.vnames[k])))
        return rep

    def _shape_rows(self, o):
        o = regions6.check_shape(o)
        if 'view' in o:
            o['view'] = self.S.vnames[regions6.view_index(self.S, o['view'])]
        return o, regions6.outline_rows(self.S, o)

    def region(self, name, view=None, polygon=None, box=None, space=None):
        """a new region from an outline on one photo (polygon [[x, y], ...] or box [x0, y0, x1, y1] in pixels): the
        texels that view sees inside it. Texels already in another region move to this one (the reply says how many
        from which). Facts start open (metal, finish: not given)."""
        if name in self._names():
            return {'note': 'region %r exists: use region_edit' % name}
        if space is not None and not ROOM_BOXES:
            return {'note': ROOM_BOX_NOTE}
        if space is not None:
            o = {'space': space, 'view': view, 'polygon': polygon, 'box': box}
        else:
            o = {'view': view, 'polygon': polygon} if polygon is not None else {'view': view, 'box': box}
        o, rows = self._shape_rows(o)
        rid = len(self.state['regions'])
        self.state['regions'].append({'name': name, 'facts': dict(NEW_FACTS), 'outlines': [o], 'glass_faces': []})
        old = self.reg_row[rows]
        taken = {self._names()[int(u)]: int(c) for u, c in zip(*np.unique(old[old > 0], return_counts=True))}
        self.reg_row[rows] = rid
        self._apply_regions()
        self._say('region %s: %d texels from %s' % (name, len(rows), ('view %s' % o['view']) if 'view' in o else 'a box in the room'))
        return _js(self._region_reply(rid, o.get('view'), taken))

    def region_edit(self, name, add=None, remove=None, put_back=None):
        """more outlines: add=[{'view': v, 'polygon' | 'box': ...}, ...] joins what each view sees inside to the
        region; remove=[...] sends the region's texels inside them back to the default region. For a glass region,
        put_back=[group numbers of the last map_glass()] puts those groups of taken-out faces back into the geometry"""
        rid = self._rid(name)
        if not ROOM_BOXES and any(isinstance(o, dict) and o.get('space') is not None for o in list(add or []) + list(remove or [])):
            return {'note': ROOM_BOX_NOTE}
        n_add = n_rem = 0
        last = None
        back_g = 0
        if put_back:
            r = self.state['regions'][rid]
            lst = getattr(self, '_glass_listing', None)
            if not r['facts'].get('glass'):
                return {'note': 'put_back is for a glass region: it puts groups listed by map_glass() back into the geometry'}
            if lst is None or lst['sig'] != self._glass_sig():
                return {'note': 'the glass set is not the one of your last map_glass() listing (or there is no listing): the group '
                                'numbers follow the current set. Call map_glass() again and use its numbers'}
            nums = [int(g) for g in put_back]
            missing = [g for g in nums if (name, g) not in lst['faces']]
            if missing:
                return {'note': 'no group %s of region %r in the last map_glass() listing' % (missing, name)}
            drop = set()
            for g in nums:
                drop |= {int(q) for q in lst['faces'][(name, g)]}
            seen = [int(q) for q in (r.get('glass_seen') or r.get('glass_faces') or [])]
            r['glass_seen'] = [q for q in seen if q not in drop]
            r['glass_faces'] = [int(q) for q in (r.get('glass_faces') or []) if int(q) not in drop]
            # not taken again as the other side of glass that stays, until an outline of the region covers them (_flush_glass)
            r['glass_keep'] = sorted({int(q) for q in (r.get('glass_keep') or [])} | drop)
            r.setdefault('glass_put_back', []).append({'groups': nums, 'faces': len(drop), 'area_m2': round(float(sum(lst['area'][(name, g)] for g in nums)), 4)})
            back_g = len(drop)
            self._glass_listing = None
        for o in add or []:
            o, rows = self._shape_rows(o)
            self.reg_row[rows] = rid; n_add += len(rows); last = o.get('view', last)
            self.state['regions'][rid]['outlines'].append(o)
        back = 0
        for o in remove or []:
            o, rows = self._shape_rows(o)
            rows = rows[self.reg_row[rows] == rid]
            self.reg_row[rows] = 0; n_rem += len(rows); last = o.get('view', last)
            self.state['regions'][rid]['outlines'].append(dict(o, removed=True))
            back += self._glass_put_back(rid, o)
        self._apply_regions()
        back += back_g
        self._say('region %s: +%d -%d texels%s' % (name, n_add, n_rem, (', %d faces back from glass' % back) if back else ''))
        out = dict(self._region_reply(rid, last), added=n_add, removed=n_rem)
        if back:
            out['faces_put_back'] = back
        if self.state['regions'][rid]['facts'].get('glass') and (n_add or n_rem or back):
            # the glass set follows its region: without this an outline added to a glass region labelled the pane and
            # left it in every ray's way (found by an agent: only giving the glass fact again took it out)
            self._glass_dirty = True
            out['note'] = GLASS_NOTE
        return _js(out)

    def _glass_put_back(self, rid, o):
        """an outline removed from a glass region: the faces this region took out that the outline's view shows first in
        the full mesh leave its glass set (they are in no texel's region any more, so the texels alone cannot say it).
        Returns how many; they come back into the geometry with the next reload (_flush_glass)."""
        r = self.state['regions'][rid]
        if not r['facts'].get('glass') or 'view' not in o:
            return 0
        seen = [int(q) for q in (r.get('glass_seen') or r.get('glass_faces') or [])]
        if not seen:
            return 0
        k = regions6.view_index(self.S, o['view'])
        fid0 = self._full_fid(k); H, W = fid0.shape
        x0, y0, x1, y1 = regions6.bbox(o)
        ix0, iy0, ix1, iy1 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0))), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
        if ix1 <= ix0 or iy1 <= iy0:
            return 0
        yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
        f = fid0[iy0:iy1, ix0:ix1][regions6.inside(xx + 0.5, yy + 0.5, o)]
        hit = np.intersect1d(np.unique(f[f >= 0]), np.asarray(seen, np.int64))
        if len(hit):
            drop = set(int(q) for q in hit)
            r['glass_seen'] = [q for q in seen if q not in drop]
            r['glass_faces'] = [int(q) for q in (r.get('glass_faces') or []) if int(q) not in drop]
        return int(len(hit))

    def region_remove(self, name):
        """the region's texels go back to the default region; the region is deleted"""
        rid = self._rid(name)
        if rid == 0:
            return {'note': 'the default region cannot be removed'}
        reload = bool(self.state['regions'][rid]['facts'].get('glass'))
        lab = self.reg_row
        lab = np.where(lab == rid, 0, np.where(lab > rid, lab - 1, lab)).astype(np.int32)
        self.state['regions'].pop(rid)
        self.reg_row = lab
        self.state.get('mirror_tint', {}).pop(name, None)
        if reload:
            self._load()
        else:
            self._apply_regions()
        return {'removed': name, 'regions': self._names()}

    def region_facts(self, name, **facts):
        """what the region is (see FACTS in the manual): metal (true / false / null), finish ('matte' / 'polished' /
        null), translucent (true / false), glass (true / false), mirror (true / false), uniform ('plain' / 'textured' /
        null)"""
        rid = self._rid(name)
        f = self.state['regions'][rid]['facts']
        for k, v in facts.items():
            if k not in FACT_VALUES:
                return {'note': 'unknown fact %r; facts: %s' % (k, list(FACT_VALUES))}
            if v not in FACT_VALUES[k]:
                return {'note': 'fact %s takes %s, got %r' % (k, FACT_VALUES[k], v)}
        if rid == 0 and (facts.get('glass') or facts.get('translucent') or facts.get('mirror')):
            return {'note': 'the default region cannot be glass, translucent or a mirror: outline those surfaces'}
        g = dict(f, **facts)
        if sum(bool(g.get(k)) for k in ('glass', 'translucent', 'mirror')) > 1:
            return {'note': 'a region is at most one of glass, translucent, mirror'}
        was_glass = bool(f.get('glass'))
        kinds_before = (f.get('translucent'), bool(f.get('mirror')), was_glass)
        f.update(facts)
        glass_changed = bool(f.get('glass')) != was_glass
        if glass_changed:
            if not f.get('glass'):
                self.state['regions'][rid]['glass_seen'] = []
            self._glass_dirty = True
        if (f.get('translucent'), bool(f.get('mirror')), bool(f.get('glass'))) != kinds_before:
            self._apply_regions()             # the other facts only enter the fits: nothing to bring up to date
        self._say('region %s facts: %s' % (name, f))
        out = {'region': name, 'facts': f}
        if glass_changed or getattr(self, '_glass_dirty', False):
            out['note'] = GLASS_NOTE
        return _js(out)

    def _flush_glass(self):
        """apply the glass facts given since the last reload: per glass region its faces now (with those of earlier
        reloads) and the faces the photos cannot tell apart from them (the glass's other face, prep6.glass_closure);
        then one reload. Its faces: those most of whose texels are in it, and the faces no photo saw that belong to it
        as holes (core4.set_regions: the inside and the far side of a drinking glass, which no camera sees).
        Called before every tool call but region_facts (server6)."""
        if not getattr(self, '_glass_dirty', False):
            return None
        import prep6
        S = self.S
        regs = [i for i, r in enumerate(self.state['regions']) if r['facts'].get('glass')]
        for i in regs:
            r = self.state['regions'][i]
            now = S.base_face[np.nonzero(S.reg_face == i)[0]]
            old = r.get('glass_seen') or r.get('glass_faces') or []
            r['glass_seen'] = sorted({int(x) for x in old} | {int(x) for x in now})
            r['glass_keep'] = sorted({int(x) for x in (r.get('glass_keep') or [])} - {int(x) for x in now})
        if regs:
            keep = sorted({int(x) for i in regs for x in (self.state['regions'][i].get('glass_keep') or [])})
            out = prep6.glass_closure(self.scene_dir, [self.state['regions'][i]['glass_seen'] for i in regs], keep=keep)
            for i, g in zip(regs, out):
                self.state['regions'][i]['glass_faces'] = [int(x) for x in g]
        rep = self._load()
        for r in self.state['regions']:
            if not r['facts'].get('glass'):
                r['glass_faces'] = []; r['glass_seen'] = []; r['glass_keep'] = []
        self._glass_dirty = False
        return rep

    def regions(self):
        """every region: texels, faces, area, how many views see it, facts"""
        S = self.S
        cnt = np.bincount(self.reg_row, minlength=len(self.state['regions']))
        fcnt = np.bincount(S.reg_face, minlength=len(self.state['regions']))
        area = np.bincount(S.reg_face, S.Af, minlength=len(self.state['regions']))
        lab_o = self.reg_row[S.obs_row]
        key = np.unique(lab_o.astype(np.int64) * 4096 + S.obs_view.astype(np.int64))
        vseen = np.bincount(key // 4096, minlength=len(self.state['regions']))
        out = []
        for i, r in enumerate(self.state['regions']):
            out.append({'region': r['name'], 'texels': int(cnt[i]), 'faces': int(fcnt[i]), 'area_m2': round(float(area[i]), 4),
                        'views': int(vseen[i]), 'facts': r['facts'], 'outlines': len(r['outlines'])})
            if r['facts'].get('glass') and not getattr(self, '_glass_dirty', False):
                # glass is taken out face by face (a face when most of its photographed texels are in the region): what
                # the region still holds is glass the outlines cover only in part, and it is still in every ray's way
                faces_left = np.unique(S.fo[self.reg_row == i])
                out[-1]['still_in_geometry'] = {
                    'texels': int(cnt[i]), 'faces': int(len(faces_left)), 'taken_out_faces': int(len(r.get('glass_faces') or [])),
                    'note': 'texels of this glass region on faces that are still in the geometry: a face is taken out when most of '
                            'its photographed texels are in the region. Rays still meet these faces; outline the rest of each '
                            'pane (region_edit, in views that see it) to take it out'}
        return _js(out)

    def map_regions(self, view):
        """the regions in colour over the photo (default region left as it is), legend: region, texels in this view"""
        S = self.S
        k = regions6.view_index(S, view)
        rm = viewmap.rows_of_view(S, k)
        lab = np.where(rm >= 0, self.reg_row[np.maximum(rm, 0)], -1)
        img = maps4.photo(S, S.vnames[k]).copy()
        sel = lab > 0
        col = PALETTE[(lab[sel] - 1) % len(PALETTE)]
        img[sel] = (0.45 * img[sel] + 0.55 * col).astype(np.uint8)
        u, c = np.unique(lab[sel], return_counts=True)
        legend = [{'region': self._names()[int(i)], 'colour': PALETTE[(int(i) - 1) % len(PALETTE)].tolist(), 'pixels': int(n)}
                  for i, n in sorted(zip(u, c), key=lambda t: -t[1])]
        return _js({'path': maps4._save(img, self._out('regions_%s.png' % S.vnames[k])), 'legend': legend,
                    'default_pixels': int((lab == 0).sum())})

    def _full_fid(self, k):
        """view k's first face per pixel in the full mesh (no glass taken out; -1: no surface): the scene's own cache"""
        if getattr(self, '_fid_full', None) is None:
            self._fid_full = np.asarray(np.load(os.path.join(self.scene_dir, 'lptk3', 'views.npz'))['fid'])
        return self._fid_full[k]

    def _glass_sig(self):
        """the glass set as it is now, per glass region (to tell whether a listing of groups is still the current one)"""
        import hashlib
        return {r['name']: hashlib.md5(np.asarray(sorted({int(q) for q in (r.get('glass_faces') or [])}), np.int64).tobytes()).hexdigest()
                for r in self.state['regions'] if r['facts'].get('glass')}

    def _glass_groups(self):
        """the faces each glass region took out, in connected groups (faces of the full mesh that share a vertex), over
        all glass regions largest area first. Per group: region, its number in the region (1: the region's largest),
        face ids, area, share of the region's taken-out area, box in the room, principal directions of its
        area-weighted normals with their shares. code: group index per face of the full mesh (-1: none); pv[k, g]: the
        pixels of view k whose first surface in the full mesh is in group g"""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        if getattr(self, '_mesh_full', None) is None:
            m = np.load(os.path.join(self.scene_dir, 'lptk3', 'mesh.npz'))
            self._mesh_full = (np.asarray(m['V'], np.float64), np.asarray(m['F'], np.int64))
        V, F = self._mesh_full
        self._full_fid(0)
        fid = self._fid_full
        groups = []
        for rid, r in enumerate(self.state['regions']):
            gf = np.asarray(sorted({int(q) for q in (r.get('glass_faces') or [])}), np.int64)
            if not (r['facts'].get('glass') and len(gf)):
                continue
            tri = F[gf]
            cr = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
            A = 0.5 * np.linalg.norm(cr, axis=1)
            N = cr / np.maximum(2 * A, 1e-300)[:, None]
            uv, inv = np.unique(tri.reshape(-1), return_inverse=True)
            n = len(gf)
            g = coo_matrix((np.ones(3 * n, np.int8), (np.repeat(np.arange(n), 3), n + inv.reshape(-1))), shape=(n + len(uv), n + len(uv)))
            lab = connected_components(g, directed=False)[1][:n]
            o = np.argsort(lab, kind='stable')
            parts = np.split(o, np.nonzero(np.diff(lab[o]))[0] + 1)
            parts.sort(key=lambda p: -A[p].sum())
            tot = max(float(A.sum()), 1e-300)
            for no, p in enumerate(parts, 1):
                a = float(A[p].sum())
                P = V[tri[p].reshape(-1)]
                w, U = np.linalg.eigh((N[p] * A[p, None]).T @ N[p] / max(a, 1e-300))
                groups.append({'rid': rid, 'region': r['name'], 'group': no, 'faces': gf[p], 'area': a, 'share': a / tot,
                               'box': (P.min(0), P.max(0)), 'facing': [(float(w[j]), U[:, j]) for j in (2, 1, 0)]})
        groups.sort(key=lambda q: -q['area'])
        code = np.full(len(F), -1, np.int32)
        for i, q in enumerate(groups):
            code[q['faces']] = i
        pv = np.zeros((len(fid), len(groups)), np.int64)
        for k in range(len(fid)):
            fk = fid[k]; c = code[np.maximum(fk, 0)]; c = c[(fk >= 0) & (c >= 0)]
            if len(c):
                pv[k] = np.bincount(c, minlength=len(groups))
        return groups, code, pv

    def _map_glass_groups(self, page, per_page, cell=240, cols=3):
        from PIL import Image, ImageDraw, ImageFont
        S = self.S
        groups, code, pv = self._glass_groups()
        self._glass_listing = {'sig': self._glass_sig(), 'faces': {(q['region'], q['group']): q['faces'] for q in groups},
                               'area': {(q['region'], q['group']): q['area'] for q in groups}}
        if not groups:
            return {'groups': [], 'note': 'no glass region has taken faces out of the geometry'}
        per_page = max(1, int(per_page)); pages = -(-len(groups) // per_page); page = min(max(1, int(page)), pages)
        lo = (page - 1) * per_page
        try:
            font = ImageFont.load_default(size=14)
        except TypeError:                     # older Pillow: fixed-size bitmap font
            font = ImageFont.load_default()
        rows, tiles = [], []
        for gi in range(lo, min(lo + per_page, len(groups))):
            q = groups[gi]
            kb = int(pv[:, gi].argmax()); px = int(pv[kb, gi])
            row = {'region': q['region'], 'group': q['group'], 'faces': int(len(q['faces'])), 'area_m2': round(q['area'], 4),
                   'share_of_region': round(q['share'], 4),
                   'room_box': [np.round(q['box'][0], 3).tolist(), np.round(q['box'][1], 3).tolist()],
                   'facing': [[round(w_, 3), np.round(u_, 2).tolist()] for w_, u_ in q['facing'][:2]],
                   'views': int((pv[:, gi] > 0).sum()), 'view': None, 'pixels': 0}
            rows.append(row)
            if not px:
                continue
            fk = self._full_fid(kb)
            c = np.where(fk >= 0, code[np.maximum(fk, 0)], -1)
            ys, xs = np.nonzero(c == gi)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            row.update(view=S.vnames[kb], pixels=px, box=[x0, y0, x1, y1])
            img = maps4.photo(S, S.vnames[kb]); H, W = img.shape[:2]
            mg = max(x1 - x0, y1 - y0)               # as much of the photo around the group as the group is large
            X0, Y0, X1, Y1 = max(0, x0 - mg), max(0, y0 - mg), min(W, x1 + mg), min(H, y1 + mg)
            a = img[Y0:Y1, X0:X1].copy(); b = a.copy(); cc = c[Y0:Y1, X0:X1]
            col = PALETTE[(q['rid'] - 1) % len(PALETTE)]
            oth = (cc >= 0) & (cc != gi); me = cc == gi
            b[oth] = (0.78 * b[oth] + 0.22 * col).astype(np.uint8)
            b[me] = (0.45 * b[me] + 0.55 * col).astype(np.uint8)
            sc = cell / max(a.shape[0], a.shape[1])
            size = (max(1, int(round(a.shape[1] * sc))), max(1, int(round(a.shape[0] * sc))))
            how = Image.LANCZOS if sc < 1 else Image.NEAREST
            tile = Image.new('RGB', (2 * cell + 6, cell + 22), (45, 45, 45))
            pb = np.asarray(Image.fromarray(b).resize(size, how)).copy()
            mk = np.asarray(Image.fromarray(me).resize(size, Image.NEAREST))
            inner = mk.copy()                    # the group's outline: its pixels with a neighbour outside it
            inner[1:] &= mk[:-1]; inner[:-1] &= mk[1:]; inner[:, 1:] &= mk[:, :-1]; inner[:, :-1] &= mk[:, 1:]
            pb[mk & ~inner] = (255, 255, 0)
            tile.paste(Image.fromarray(a).resize(size, how), (0, 22)); tile.paste(Image.fromarray(pb), (cell + 6, 22))
            ImageDraw.Draw(tile).text((3, 3), '%s #%d   %s   %.2f m2' % (q['region'], q['group'], S.vnames[kb], q['area']), fill=(255, 255, 0), font=font)
            tiles.append(tile)
        path = None
        if tiles:
            nr = -(-len(tiles) // cols)
            sheet = Image.new('RGB', (cols * (2 * cell + 6) + (cols - 1) * 10, nr * (cell + 22) + (nr - 1) * 10), (0, 0, 0))
            for i, t in enumerate(tiles):
                sheet.paste(t, ((i % cols) * (2 * cell + 16), (i // cols) * (cell + 32)))
            path = maps4._save(np.asarray(sheet), self._out('glass_groups_p%d.png' % page))
        tot = sum(q['area'] for q in groups)
        upto = min(lo + per_page, len(groups))
        unseen = [q for i, q in enumerate(groups) if not pv[:, i].any()]
        per_reg = {}
        for q in groups:
            d = per_reg.setdefault(q['region'], {'region': q['region'], 'faces': 0, 'area_m2': 0.0, 'groups': 0})
            d['faces'] += int(len(q['faces'])); d['area_m2'] += q['area']; d['groups'] += 1
        for d in per_reg.values():
            d['area_m2'] = round(d['area_m2'], 4)
        return _js({'path': path, 'page': page, 'pages': pages, 'taken_out': list(per_reg.values()), 'groups': rows,
                    'up_to_here': 'groups 1-%d of %d (largest area first) hold %.4f of the taken-out area' % (upto, len(groups), sum(q['area'] for q in groups[:upto]) / max(tot, 1e-300)),
                    'no_view_sees_first': {'groups': len(unseen), 'area_m2': round(sum(q['area'] for q in unseen), 4)},
                    'note': GLASS_GROUPS_NOTE})

    def map_glass(self, view=None, page=1, per_page=12):
        """what your glass facts took out of the geometry. Once taken out a face is in no other tool's view (points,
        geometry, map_regions show what is behind it), so this is where to check that only glass went.
        map_glass(): the faces taken out in connected groups (faces that touch), largest area first: per group its
        area, where it is in the room, which way it faces, and a picture from the view that sees it with the most
        pixels (left the photo, right the group tinted); page / per_page for the next groups.
        map_glass(view): one photo with every pixel tinted whose first surface in the full mesh was taken out.
        Data only: which group is glass is your call (region_edit(name, put_back=[group numbers]) puts groups back)"""
        if view is None:
            return self._map_glass_groups(page, per_page)
        S = self.S
        k = regions6.view_index(S, view)
        fid0 = self._full_fid(k)
        img = maps4.photo(S, S.vnames[k]).copy()
        legend = []
        for i, r in enumerate(self.state['regions']):
            gf = r.get('glass_faces') or []
            if not (r['facts'].get('glass') and len(gf)):
                continue
            m = np.isin(fid0, np.asarray(gf, np.int64))
            col = PALETTE[(i - 1) % len(PALETTE)]
            img[m] = (0.4 * img[m] + 0.6 * col).astype(np.uint8)
            legend.append({'region': r['name'], 'colour': col.tolist(), 'pixels': int(m.sum()), 'faces_taken_out': int(len(gf))})
        return _js({'path': maps4._save(img, self._out('glass_%s.png' % S.vnames[k])), 'legend': legend,
                    'note': 'tinted: the surfaces this view would show first that your glass facts took out. map_glass() without a '
                            'view lists them group by group, each with a picture; put back what is not glass with '
                            'region_edit(name, put_back=[group numbers]) or region_edit(name, remove=[an outline on it])'})

    # ------------------------------------------------------------------ looking
    def views(self, thumb=160, cols=12):
        """the view names and a contact sheet of every view, each thumbnail labelled with its view name"""
        path = maps4.contact_sheet(self.S, self._out('views.png'), thumb=thumb, cols=cols)
        return {'views': list(self.S.vnames), 'contact_sheet': path, 'per_row': cols}

    def photo(self, view):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return {'path': maps4._save(maps4.photo(self.S, v), self._out('photo_%s.png' % v))}

    def _view_maps(self, k):
        c = self._vmaps
        if k not in c:
            if len(c) >= 16:
                c.pop(next(iter(c)))
            c[k] = (np.array(self.S.z['fid'][k]), np.array(self.S.z['pos'][k]))
        return c[k]

    def _behind_sheets(self, cam, P, f):
        """for the pixels whose surface (face f, point P) is in a translucent region: the first surface behind the
        sheet along the view ray. The ray goes on through every translucent face (a curtain has folds) until it meets
        a face that is not translucent, leaves the scene, or meets the face it just left (no progress).
        {index into P: {'point', 'region'} or {'surface': None}}"""
        S = self.S
        tm = getattr(S, 'translucent_obj_t', None)
        out = {}
        if tm is None or not len(f):
            return out
        import torch
        dev = tm.device
        ok = np.nonzero(f >= 0)[0]
        if not len(ok):
            return out
        ok = ok[tm[S.obj_t[torch.as_tensor(f[ok], device=dev)]].cpu().numpy()]
        if not len(ok):
            return out
        O = torch.as_tensor(P[ok], dtype=torch.float32, device=dev)
        D = O - torch.as_tensor(np.asarray(cam, np.float32), device=dev)
        D = D / D.norm(dim=1, keepdim=True)
        last = torch.as_tensor(f[ok], dtype=torch.int64, device=dev)
        live = torch.ones(len(ok), dtype=torch.bool, device=dev)
        Hb = torch.zeros_like(O); fb = torch.full((len(ok),), -1, dtype=torch.int64, device=dev)
        while bool(live.any()):
            j = live.nonzero().squeeze(1)
            Oj = O[j] + D[j] * (4 * S.offset_t(O[j]))
            th, pid = S.cast_t(Oj, D[j])
            hit = torch.isfinite(th)
            pid = torch.where(hit, pid, torch.full_like(pid, -1))
            Hj = Oj + D[j] * torch.where(hit, th, torch.zeros_like(th))[:, None]
            thru = hit & tm[S.obj_t[pid.clamp(min=0)]] & (pid != last[j])
            stop = hit & ~thru
            Hb[j[stop]] = Hj[stop]; fb[j[stop]] = pid[stop]
            O[j[thru]] = Hj[thru]; last[j[thru]] = pid[thru]
            live[j[~thru]] = False
        Hb, fb = Hb.cpu().numpy(), fb.cpu().numpy()
        names = self._names()
        for q, n in enumerate(ok):
            out[int(n)] = ({'point': _r(Hb[q], 5), 'region': names[int(S.reg_face[fb[q]])]} if fb[q] >= 0 else {'surface': None})
        return out

    def points(self, view, xy):
        """many pixels of one view: [[x, y], ...] -> per pixel region, 3D point, normal facing the camera, texel, photo
        value, clipped, material (after fit_materials); on a translucent region also 'behind': the first surface
        behind the sheet along the view ray (point, region): where what you see through the sheet is"""
        S = self.S
        k = regions6.view_index(S, view)
        xy = np.asarray(xy, float).reshape(-1, 2)
        fid_im, pos_im = self._view_maps(k); H, W = fid_im.shape
        x, y = xy[:, 0].astype(np.int64), xy[:, 1].astype(np.int64)
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        xc, yc = np.clip(x, 0, W - 1), np.clip(y, 0, H - 1)
        f = np.where(inside, fid_im[yc, xc], -1)
        P = pos_im[yc, xc].astype(np.float64)
        row = np.full(len(f), -1, np.int64)
        ok = f >= 0
        if ok.any():
            b1, b2 = S.bary(f[ok], P[ok]); t = S.texel_of(f[ok], b1, b2)
            i = np.minimum(np.searchsorted(S.tex_id, t), S.nobs - 1)
            row[np.nonzero(ok)[0]] = np.where(S.tex_id[i] == t, i, -1)
        cam = S.c2w[k][:3, 3]
        behind = self._behind_sheets(cam, P, f)
        mi = None
        if self.mat is not None and len(self.mat['rows']):
            mr = self.mat['rows']
            j = np.minimum(np.searchsorted(mr, np.maximum(row, 0)), len(mr) - 1)
            mi = np.where((row >= 0) & (mr[j] == row), j, -1)
        out = []
        for n in range(len(f)):
            res = {'x': int(x[n]), 'y': int(y[n])}
            if not inside[n]:
                res['surface'] = None; res['note'] = 'outside the image'
            elif f[n] < 0:
                res['surface'] = None
            else:
                N = S.Nf[f[n]]
                N = N if np.dot(cam - P[n], N) >= 0 else -N
                r = row[n]
                res.update({'region': self._names()[int(self.reg_row[r])] if r >= 0 else self._names()[int(S.reg_face[f[n]])],
                            'point': _r(P[n], 5), 'normal': _r(N, 4), 'texel': int(r)})
                if n in behind:
                    res['behind'] = behind[n]
                if r >= 0:
                    res.update({'photo': _r(S.cbound[r] if S.cens[r] else self.fL0[r], 4), 'clipped': bool(S.cens[r])})
                    if mi is not None and mi[n] >= 0:
                        i = mi[n]
                        res['material'] = {'albedo': _r(self.mat['albedo'][i], 4), 'metallic': round(float(self.mat['metallic'][i]), 3),
                                           'roughness': round(float(self.mat['roughness'][i]), 3), 'F0': round(float(self.mat['F0'][i]), 4),
                                           'metal_colour': _r(self.mat['metal_colour'][i], 3)}
            out.append(res)
        return _js(out)

    def point(self, view, x, y):
        return self.points(view, [[x, y]])[0]

    def extent(self, region):
        """a region's bounding box and the area-weighted principal plane of its faces: normal facing the cameras (the
        side the photos saw), offset (normal . p = offset), extents along the plane axes and the normal from the
        centre, sd (square roots of the second moment's eigenvalues), flatness (area-weighted |face normal . normal|)"""
        S = self.S
        rid = self._rid(region)
        fm = np.nonzero(S.reg_face == rid)[0]
        if not len(fm):
            return {'region': region, 'note': 'no faces in the geometry now'}
        V, F, Af, Nf = S.V, S.F[fm], S.Af[fm], S.Nf[fm]
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        g = (a + b + c) / 3
        A = float(Af.sum())
        mom = (np.einsum('ni,nj->nij', a, a) + np.einsum('ni,nj->nij', b, b) + np.einsum('ni,nj->nij', c, c)
               + 9 * np.einsum('ni,nj->nij', g, g)) * (Af / 12)[:, None, None]
        cen = (g * Af[:, None]).sum(0) / max(A, 1e-30)
        w, U = np.linalg.eigh(mom.sum(0) / max(A, 1e-30) - np.outer(cen, cen))
        n, u = U[:, 0], U[:, 2]
        rr = np.nonzero(self.reg_row == rid)[0]
        s = float((S.Nf[S.fo[rr]] * S.side[rr][:, None]).sum(0) @ n) if len(rr) else 0.0
        if s == 0.0:
            s = float((S.c2w[:, :3, 3].mean(0) - cen) @ n)
        n = n * (1.0 if s >= 0 else -1.0)
        v = np.cross(n, u)
        Pv = V[np.unique(F)] - cen
        ext = lambda ax: _r([(Pv @ ax).min(), (Pv @ ax).max()], 4)
        return _js({'region': region, 'faces': int(len(F)), 'area': round(A, 5), 'texels': int(len(rr)),
                    'bbox_min': _r(V[np.unique(F)].min(0), 4), 'bbox_max': _r(V[np.unique(F)].max(0), 4), 'centre': _r(cen, 4),
                    'plane': {'normal': _r(n, 4), 'offset': round(float(n @ cen), 4), 'axis_u': _r(u, 4), 'axis_v': _r(v, 4),
                              'extent_u': ext(u), 'extent_v': ext(v), 'extent_normal': ext(n), 'sd': _r(np.sqrt(np.maximum(w[::-1], 0)), 4),
                              'flatness': round(float((Af * np.abs(Nf @ n)).sum() / max(A, 1e-30)), 4)}})

    # ------------------------------------------------------------------ data for the agent's own geometry
    # STEP26 section 39 (user, 2026-11-12: "改，几何放开"): the agent may measure geometry itself (directions, positions,
    # sizes) with its own scripts. These calls hand out what the session already has (the views' per-pixel geometry, the
    # cameras, the ray caster); they measure nothing and judge nothing. Brightness stays with the tools.
    def cameras(self):
        """every view's camera -> WORK/cameras.npz: names (n,), c2w (n, 4, 4) camera to room (the camera looks along its
        -z, x to the right, y up), f (focal length in pixels), W, H. A room point P in a view:
        pc = (P - c2w[:3, 3]) @ c2w[:3, :3], depth = -pc[2], x = W / 2 + f * pc[0] / depth, y = H / 2 - f * pc[1] / depth;
        the centre of pixel (i, j) is (x, y) = (i + 0.5, j + 0.5). Data only"""
        S = self.S
        p = self._out('cameras.npz')
        np.savez(p, names=np.array(list(S.vnames)), c2w=np.asarray(S.c2w, np.float64), f=float(S.f), W=int(S.W), H=int(S.H))
        return {'path': p, 'views': int(len(S.vnames)), 'f': float(S.f), 'W': int(S.W), 'H': int(S.H)}

    def geometry(self, view):
        """one view's per-pixel geometry -> WORK/geom_<view>.npz: pos (H, W, 3) the room point each pixel shows (NaN: no
        surface), normal (H, W, 3) facing the camera, region (H, W) index into `regions` (-1: no surface), translucent
        (H, W): the pixel shows a region you marked translucent, regions (the names), c2w, f, W, H (as cameras). Clear
        glass you marked is not in the geometry: the pixel shows what is behind it. Data only"""
        S = self.S
        k = regions6.view_index(S, view); v = S.vnames[k]
        fid, pos = self._view_maps(k); H, W = fid.shape
        ok = fid >= 0
        P = np.where(ok[..., None], pos, np.nan).astype(np.float32)
        cam = np.asarray(S.c2w[k], np.float64)[:3, 3]
        N = np.zeros((H, W, 3), np.float32)
        nf = np.asarray(S.Nf[fid[ok]], np.float64)
        back = ((cam - pos[ok].astype(np.float64)) * nf).sum(1) < 0
        N[ok] = np.where(back[:, None], -nf, nf)
        reg = np.full((H, W), -1, np.int32)
        reg[ok] = S.reg_face[fid[ok]]
        rm = viewmap.rows_of_view(S, k); has = rm >= 0
        reg[has] = self.reg_row[rm[has]]
        tr = np.array([bool(r['facts'].get('translucent')) for r in self.state['regions']])
        p = self._out('geom_%s.npz' % v)
        np.savez_compressed(p, pos=P, normal=N, region=reg, translucent=(reg >= 0) & tr[np.maximum(reg, 0)],
                            regions=np.array(self._names()), c2w=np.asarray(S.c2w[k], np.float64), f=float(S.f), W=int(W), H=int(H))
        return {'path': p, 'view': v, 'pixels_with_surface': int(ok.sum()), 'regions': self._names()}

    def _cast(self, O, D, through=False, chunk=4_000_000):
        """the first surface along rays O + t D (numpy (n, 3)): t (inf: none) and the face (-1). through: the ray goes on
        through every translucent face until it meets one that is not, leaves the scene or meets the face it just left
        (the rule of _behind_sheets). Every segment starts the ray caster's own small offset along the ray."""
        S = self.S; dev = S.obj_t.device
        n = len(O)
        t_all = np.full(n, np.inf, np.float64); f_all = np.full(n, -1, np.int64)
        tm = getattr(S, 'translucent_obj_t', None) if through else None
        for a in range(0, n, chunk):
            o = torch.as_tensor(O[a:a + chunk], dtype=torch.float32, device=dev)
            d = torch.as_tensor(D[a:a + chunk], dtype=torch.float32, device=dev)
            d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-30)
            m = len(o)
            t_o = torch.full((m,), float('inf'), device=dev); f_o = torch.full((m,), -1, dtype=torch.int64, device=dev)
            cur = o.clone(); last = torch.full((m,), -1, dtype=torch.int64, device=dev)
            live = torch.ones(m, dtype=torch.bool, device=dev)
            while bool(live.any()):
                j = live.nonzero().squeeze(1)
                oj = cur[j] + d[j] * (4 * S.offset_t(cur[j]))
                th, pid = S.cast_t(oj, d[j])
                hit = torch.isfinite(th)
                pid = torch.where(hit, pid, torch.full_like(pid, -1))
                hj = oj + d[j] * torch.where(hit, th, torch.zeros_like(th))[:, None]
                thru = (hit & tm[S.obj_t[pid.clamp(min=0)]] & (pid != last[j])) if tm is not None else torch.zeros_like(hit)
                stop = hit & ~thru
                t_o[j[stop]] = ((hj[stop] - o[j[stop]]) * d[j[stop]]).sum(1); f_o[j[stop]] = pid[stop]
                cur[j[thru]] = hj[thru]; last[j[thru]] = pid[thru]
                live[j[~thru]] = False
            t_all[a:a + chunk] = t_o.double().cpu().numpy(); f_all[a:a + chunk] = f_o.cpu().numpy()
        return t_all, f_all

    def cast(self, path, through=False):
        """your rays -> what they meet. path: an .npz in your work folder with O (n, 3) origins and D (n, 3) directions
        (room coordinates, metres; D need not be normalised). Writes <path without .npz>_hits.npz: t (n,) the distance
        to the first surface along the ray (inf: none), pos (n, 3) that point (NaN: none), normal (n, 3) facing the
        ray's origin, region (n,) index into `regions` (-1: none), regions (the names). through=True: the ray goes on
        through the regions you marked translucent (every fold of a curtain) until it meets a surface that is not, as
        the 'behind' of points. Clear glass you marked is not in the geometry. Data only"""
        S = self.S
        p = os.path.abspath(path); w = os.path.abspath(self.work)
        try:
            inside = os.path.commonpath([p, w]) == w
        except ValueError:
            inside = False
        if not inside or not p.lower().endswith('.npz'):
            raise ValueError('cast: path must be an .npz file inside your work folder')
        z = np.load(p)
        O = np.asarray(z['O'], np.float64).reshape(-1, 3); D = np.asarray(z['D'], np.float64).reshape(-1, 3)
        if len(O) != len(D):
            raise ValueError('cast: O and D must have the same number of rows (%d, %d)' % (len(O), len(D)))
        t0 = time.time()
        t, f = self._cast(O, D, through=bool(through))
        hit = f >= 0
        Dn = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-30)
        P = np.where(hit[:, None], O + Dn * np.where(hit, t, 0.0)[:, None], np.nan)
        N = np.zeros((len(O), 3)); reg = np.full(len(O), -1, np.int32)
        if hit.any():
            nf = np.asarray(S.Nf[f[hit]], np.float64)
            N[hit] = np.where(((Dn[hit] * nf).sum(1) > 0)[:, None], -nf, nf)
            reg[hit] = S.reg_face[f[hit]]
            b1, b2 = S.bary(f[hit], P[hit]); tx = S.texel_of(f[hit], b1, b2)
            i = np.minimum(np.searchsorted(S.tex_id, tx), S.nobs - 1)
            good = S.tex_id[i] == tx
            idx = np.nonzero(hit)[0]
            reg[idx[good]] = self.reg_row[i[good]]
        out = p[:-4] + '_hits.npz'
        np.savez_compressed(out, t=t, pos=P, normal=N, region=reg, regions=np.array(self._names()))
        return {'path': out, 'rays': int(len(O)), 'met_a_surface': int(hit.sum()), 'seconds': round(time.time() - t0, 2)}

    def map_crop(self, view, region):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.crop(self.S, v, self._out('crop_%s_%s.png' % (v, region)), part=self._rid(region))

    def map_saturation(self, view):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.saturation(self.S, v, self._out('saturation_%s.png' % v))

    def map_crossview(self, view):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.crossview(self.S, v, self._out('crossview_%s.png' % v))

    def map_mirror(self, view):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.mirror(self.S, v, self._out('mirror_%s.png' % v), self.M)

    # ------------------------------------------------------------------ lamps
    def patch(self, view, x=None, y=None, box=None):
        """a lamp you see -> the texel under (x, y) and every clipped texel connected to it within its region (or every
        clipped texel in the box): which texels show the lamp; never where to put the light"""
        v = self.S.vnames[regions6.view_index(self.S, view)]
        p = lamps4.patch(self.S, v, x, y, box=box)
        img = maps4.photo(self.S, v).copy()
        rm = viewmap.rows_of_view(self.S, self.S.vnames.index(v))
        m = np.isin(rm, p['rows']) & (rm >= 0)
        img[m] = (0.4 * img[m] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
        p['path'] = maps4._save(img, self._out('patch_%s.png' % v))
        return _js(p)

    def mark_lamp(self, light, view, x=None, y=None, box=None):
        """that patch is light `light` itself: kept out of the measured light (the explicit light carries it), its
        radiance is evidence for that light"""
        v = self.S.vnames[regions6.view_index(self.S, view)]
        rows = np.asarray(lamps4.patch(self.S, v, x, y, box=box)['rows'], np.int64)
        self.state['lamps'].setdefault(light, []).append({'view': v, 'x': x, 'y': y, 'box': box,
                                                          'centres': np.round(self.S.texel_centres(rows), 6).tolist()})
        self.lamp_rows.setdefault(light, []).append(rows)
        self._apply_regions()
        return _js(dict({'texels': int(len(self._lamp_rows(light))), 'this_patch': int(len(rows)),
                         'extent': lamps4.extent(self.S, rows)}, **lamps4.by_direction(self.S, rows)))

    def unmark_lamp(self, light):
        self.state['lamps'].pop(light, None); self.lamp_rows.pop(light, None)
        self._apply_regions()
        return {'lamps': list(self.state['lamps'])}

    # ------------------------------------------------------------------ lights
    def lights(self):
        out = []
        for L in self.M.lights:
            q = adjust4._clean(L)
            bf = self._behind_face(L, note=False)
            if bf is not None:          # the short form: the reply stays a line per light (the client shows 20,000 characters)
                nc = bf.get('not_clipped') or {}
                q = dict(q, face_pixels=int(bf.get('pixels', 0)), face_not_clipped=round(float((bf.get('shows') or {}).get('not_clipped', 0.0)), 3),
                         face_behind_m=(nc.get('metres_behind') or [None] * 3)[2],
                         face_marked_in_front=int((bf.get('marked_in_front') or {}).get('texels', 0)))
            out.append(q)
        return _js(out + [{'name': 'world', 'x': self.M.world}])

    def add_light(self, light):
        L = dict(light); L.setdefault('x', [1.0, 1.0, 1.0])
        for k_ in ('behind_face', 'face_pixels', 'face_not_clipped', 'face_behind_m', 'face_marked_in_front'):
            L.pop(k_, None)                     # a light read with lights() and passed back
        need = LIGHT_FIELDS.get(L.get('type'))
        if 'name' not in L or need is None:
            return {'note': 'a light needs a name and a type, one of %s (a light strip or tube: a thin area light, size '
                            '[width, length] with xaxis across it)' % sorted(LIGHT_FIELDS)}
        missing = [k for k in need if k not in L]
        if missing:
            return {'note': 'a %s light needs %s; missing: %s' % (L['type'], list(need), missing)}
        if any(q['name'] == L['name'] for q in self.M.lights):
            return {'note': 'a light named %s exists' % L['name']}
        err = adjust4.domain_error(L)
        if err:
            return {'note': 'not added: %s: %s' % (L['name'], err)}
        self.M.lights.append(L); self._sync()
        bn = fitlights4.blocked_near(self.M, L)
        bf = self._behind_face(L)
        if bf is not None:
            bn = dict(bn or {}, behind_face=bf)
        return _js(bn)

    def _behind_face(self, L, note=True):
        """what the photos show behind an area light's face (lamps4.behind_face) next to the light's radiance: the
        surfaces the light hides in the model and in the export. Measured only; None for a light without a face"""
        if L.get('type') != 'area':
            return None
        # kept until the light's geometry, the regions or the lamp marks change (lights() asks for every light)
        S = self.S
        key = json.dumps([[np.asarray(L[k], float).tolist() if k in L else None for k in ('location', 'direction', 'size', 'xaxis')],
                          L.get('shape', 'rect'), L['name'], id(S), getattr(S, 'reg_gen', 0), hashlib.md5(np.ascontiguousarray(self.reg_row)).hexdigest(),
                          sorted((n_, int(len(self._lamp_rows(n_)))) for n_ in self.state['lamps'])])
        c = self.__dict__.setdefault('_bf_cache', {})
        if key not in c:
            if len(c) > 256:
                c.clear()
            c[key] = lamps4.behind_face(S, L)
        q = dict(c[key], radiance=fitlights4.lamp_radiance(L).tolist())
        if note:
            q['note'] = BEHIND_FACE_NOTE
        return q

    def set_light(self, name, **values):
        L = self.M.light(name)
        err = adjust4.domain_error(dict(L, **values))
        if err:
            return {'note': 'not set: %s: %s' % (name, err)}
        ties = self.state.get('ties', {})
        if 'x' in values and name in ties:
            return {'note': '%s is tied to %s: its strength follows that light (set that one, or untie_lights first)' % (name, ties[name])}
        for k, v in values.items():
            L[k] = v
        self.M.lights = [adjust4._clean(q) if q is L else q for q in self.M.lights]
        out = {'light': name}
        followers = self._apply_ties()
        if followers:
            out['tied_lights_follow'] = followers
        self._sync()
        bf = self._behind_face(self.M.light(name))
        if bf is not None:
            out['behind_face'] = bf
        return _js(out)

    def _apply_ties(self):
        """the tied lights take their leader's strength (the same radiance for lights with a surface, else the same
        power; as fit_lights applies a tie). Returns the names that changed."""
        by = {L['name']: L for L in self.M.lights}; out = []
        for b, a in self.state.get('ties', {}).items():
            if a in by and b in by:
                Aa, Ab = fitlights4._area_of(by[a]), fitlights4._area_of(by[b])
                x = list(np.asarray(by[a]['x'], float) * ((Ab / Aa) if (Aa and Ab) else 1.0))
                if not np.allclose(x, np.asarray(by[b]['x'], float), rtol=1e-9, atol=0):
                    by[b]['x'] = x; out.append(b)
        return out

    def _ties_released(self, free, groups, trans, ties):
        """measured for the report (the ties are kept): the same strength fit with the tied lights of this fit each on
        its own, from where the lights are now. Like a region's facts in the material fit: what the photos say about
        the agent's statement that these lights are of one strength."""
        lead = {a for b, a in ties.items()} & {f[0] for f in free if f[1] == 'x'}
        if not lead or any(f[1] in adjust4.GEOM for f in free):
            return None
        group = {a: [a] + [b for b, a2 in ties.items() if a2 == a] for a in lead}
        free2 = [f for f in free if f[1] == 'x'] + [(b, 'x') for a in lead for b in group[a][1:]]
        ties2 = {b: a for b, a in ties.items() if a not in lead}
        before = {L['name']: np.asarray(L['x'], float).copy() for L in self.M.lights}
        with self._diffuse_photos():
            r2 = fitlights4.fit_lights(self.M, free2, groups, bounds=False, apply=False, lamp_views=self._lamp_views(),
                                       translucent=trans, ties=ties2, quiet=True, profile=False)
        w3 = np.array([0.2126, 0.7152, 0.0722])
        out = {'F_total': [r2['score_fixed']['start']['total'], r2['score_fixed']['end']['total']], 'z': r2['z'], 'lights': {}}
        for q in r2['params']:
            if q['param'] == 'x' and any(q['light'] in g for g in group.values()):
                v = np.asarray(q['value'], float)
                out['lights'][q['light']] = {'x': v.tolist(), 'against_tied': float((v @ w3) / max(before[q['light']] @ w3, 1e-12)),
                                             'undecided': bool((q.get('linear') or {}).get('undecided', False))}
        return out

    def remove_light(self, name):
        self.M.lights = [L for L in self.M.lights if L['name'] != name]; self._sync()
        self.state['ties'] = {b: a for b, a in self.state.get('ties', {}).items() if name not in (a, b)}
        return {'lights': [L['name'] for L in self.M.lights]}

    def set_world(self, rgb):
        self.M.world = np.asarray(rgb, float); self._sync()
        return {'world': list(self.M.world)}

    def tie_lights(self, b, a):
        names = {L['name'] for L in self.M.lights}
        if a not in names or b not in names:
            return {'note': 'both lights must exist: %s' % sorted(names)}
        self.state.setdefault('ties', {})[b] = a
        return {'ties': self.state['ties']}

    def untie_lights(self, b):
        self.state.setdefault('ties', {}).pop(b, None)
        return {'ties': self.state['ties']}

    def uniform_groups(self):
        """{region: rows} of the regions with a uniform fact (light evidence), lamp patches and translucent left out"""
        lamp = self._lamp_mask()
        out = {}
        for rid, r in enumerate(self.state['regions']):
            if r['facts'].get('uniform') and not r['facts'].get('translucent'):
                rows = np.nonzero(self.reg_row == rid)[0]
                rows = rows[~lamp[rows]]
                if len(rows):
                    out[r['name']] = rows
        return out

    def _translucent_rows(self):
        lamp = self._lamp_mask()
        out = {}
        for rid, r in enumerate(self.state['regions']):
            if r['facts'].get('translucent'):
                rows = np.nonzero(self.reg_row == rid)[0]
                rows = rows[~lamp[rows]]
                if len(rows):
                    out[r['name']] = rows
        return out

    def _diffuse_photos(self):
        """while fitting lights: where the materials were fitted, the photo is replaced by its diffuse part (the photo
        minus the fitted highlights), so a glossy uniform region is light evidence without its highlights"""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            if self.mat is None:
                yield
                return
            S = self.S
            keep = S.fL
            fl = self.fL0.copy()
            r = self.mat['rows']; a = self.mat['diffuse']
            ok = np.isfinite(a).all(1) & (a > 0).all(1) & ~S.cens[r] & ~self._lamp_mask()[r]
            fl[r[ok]] = a[ok]
            S.fL = fl
            try:
                yield
            finally:
                S.fL = keep
        return ctx()

    def _mirror_rows(self):
        lamp = self._lamp_mask()
        out = {}
        for rid, r in enumerate(self.state['regions']):
            if r['facts'].get('mirror'):
                rows = np.nonzero(self.reg_row == rid)[0]
                rows = rows[~lamp[rows]]
                if len(rows):
                    out[r['name']] = rows
        return out

    def fit(self, free, apply=True):
        """fit the free light parameters ([[light, param], ...]) on the uniform regions, the marked lamps and the
        translucent regions. Then, once: the face fill under the fitted lights and sheets, and the report of clipped
        patches that are brighter than any lit surface could be"""
        free = [tuple(f) for f in free]
        groups = self.uniform_groups()
        trans = self._translucent_rows()
        if not groups and not trans:
            return {'note': 'no evidence yet: give some regions the fact uniform, or mark translucent regions'}
        names = {L['name'] for L in self.M.lights}
        ties = {b: a for b, a in self.state.get('ties', {}).items() if a in names and b in names}
        free = [f for f in free if f[0] not in ties or f[1] != 'x']
        with self._diffuse_photos():
            rep = fitlights4.fit_lights(self.M, free, groups, bounds=False, apply=apply, lamp_views=self._lamp_views(),
                                        translucent=trans, ties=ties)
            if apply and trans and any(f[1] in adjust4.GEOM for f in free):
                # a geometry fit sees a sample of the sheets' texels (work); the strengths of the lights that moved once
                # more on every sheet texel, which also gives the sheets' (a, tau_s, tau_d) everything else uses
                xs = list(dict.fromkeys((f[0], 'x') for f in free if f[0] not in ties))
                r2 = fitlights4.fit_lights(self.M, xs, groups, bounds=False, apply=True, lamp_views=self._lamp_views(),
                                           translucent=trans, ties=ties, quiet=True, profile=False)
                rep['curtains'] = r2.get('curtains', rep.get('curtains')); rep['tau_s'] = r2.get('tau_s', rep.get('tau_s'))
                rep['strengths_after_the_geometry'] = {
                    'note': 'the strengths of the lights that moved, fitted once more on every texel of the translucent regions',
                    'values': {q['light']: np.round(np.asarray(q['value'], float), 4).tolist() for q in r2['params']}}
                rep['lights'] = {nm: adjust4._clean(L) for nm, L in ((L['name'], L) for L in self.M.lights)}
        if ties and 'note' not in rep:
            rel = self._ties_released(free, groups, trans, ties)
            if rel is not None:
                rep['ties_released'] = rel
                print('   your ties released (measured; the ties are kept): F total %.6g -> %.6g (z %.1f: above 2 the photos say the tied '
                      'lights differ). Each light would then take, against its tied strength: %s' % (
                          rel['F_total'][0], rel['F_total'][1], rel['z'],
                          ', '.join('%s x%.2f%s' % (k_, v_['against_tied'], ' (not told from none)' if v_['undecided'] else '')
                                    for k_, v_ in rel['lights'].items())))
        if apply:
            self.M.refresh(fill=True)           # the sides no photo saw, under the fitted lights and sheets: once
            tr_ids = [i for i, r in enumerate(self.state['regions']) if r['facts'].get('translucent')]
            # not the lamp patches (the light carries them) nor the translucent sheets (the light behind makes them bright)
            # not the lamp patches (the light carries them), nor what does not reflect diffusely by the agent's own
            # statement: translucent sheets (the light behind makes them bright; they have their own report), mirrors
            no_ids = tr_ids + [i for i, r in enumerate(self.state['regions']) if r['facts'].get('mirror')]
            rec = np.concatenate(list(groups.values())) if groups else np.nonzero(~self._lamp_mask() & ~np.isin(self.reg_row, no_ids))[0]
            with self._diffuse_photos():
                btw = self.M.brighter_than_white(rec, exclude=self._lamp_mask() | np.isin(self.reg_row, no_ids), reg_row=self.reg_row, reg_names=self._names())
            rep['brighter_than_white'] = btw
            # the patches clipped in every photo that sees them: only a lower bound of their brightness is known, so their
            # share above is "at least" and may be many times too small (a lamp's own surface)
            rep['clipped_patches'] = self.M.clipped_patches(exclude=self._lamp_mask() | np.isin(self.reg_row, no_ids), top=12)
            if btw.get('places'):
                print('   where the light at %s comes from: your lights send %.1f%% of it there directly; at least %.1f%% comes from '
                      'surfaces that are brighter than a white surface could be under your lights (%.0f%% of that from texels clipped in '
                      'every photo); the rest is reflected between surfaces. So of the light that feeds them, about %.0f%% has no source '
                      'in your model: the exported scene will be darker by about that much. By the region it comes from: %s' % (
                          'the uniform regions' if groups else 'the photographed surfaces', 100 * btw['lights_share'], 100 * btw['share'],
                          100 * btw['clipped_share_of_it'], 100 * btw['without_a_source'],
                          ', '.join('%s %.0f%%' % (k_, 100 * v_) for k_, v_ in list(btw.get('by_region', {}).items())[:8])))
                for q_ in btw['places']:
                    print('      %4.1f%% of it from around %s (%s .. %s), region %s, %.2g times white%s' % (
                        100 * q_['share_of_it'], q_['centre'], q_['from'], q_['to'], q_['region'], q_['times_white'],
                        ', clipped' if q_['clipped_share'] > 0.5 else ''))
                cp_ = rep['clipped_patches']
                if cp_.get('largest_of_those'):
                    print('      clipped in every photo that sees them and at least this many times white (their real brightness is not known: '
                          'it can be far more, and then their share above is far too small): %s' % '; '.join(
                              '%s %d texels %s' % (q2['centre'], q2['texels'], ('x%.3g' % q2['at_least_this_many_times_white'])
                                                  if q2['at_least_this_many_times_white'] < 1e3 else 'with no light of the model on them')
                              for q2 in cp_['largest_of_those']))
                print('      (%d places; the %d listed hold %.0f%%; %.0f%% is spread thinly elsewhere. Each place is a lamp or screen '
                      '(mark_lamp, give it a light), a part of something translucent you did not mark, or lit by a light that is missing '
                      'or too weak)' % (btw['places_in_all'], len(btw['places']), 100 * btw['listed_share'], 100 * btw['spread_thinly_share']))
        self._sync()
        return _js({k: v for k, v in rep.items() if k not in FIT_INTERNAL})

    def try_fit(self, free):
        return self.fit(free, apply=False)

    def compare(self, versions):
        """the lights of saved versions (and 'now') scored on the same evidence with the same residual scales (those of
        the first in the list): F of each evidence kind, lower is better"""
        groups = self.uniform_groups()
        trans = self._translucent_rows()
        if not groups and not trans:
            return {'note': 'no evidence yet'}
        self._sync()
        states, labels = [], []
        for v in versions:
            st = self.state if str(v) == 'now' else json.load(open(os.path.join(self.vdir, 'v%03d.json' % self._version_id(v))))
            states.append(([dict(L) for L in st['lights']], np.asarray(st['world'], float)))
            labels.append(str(v))
        names = {L['name'] for L in self.M.lights}
        for lts, _ in states:                     # ties only between lights every compared version has
            names &= {L['name'] for L in lts}
        ties = {b: a for b, a in self.state.get('ties', {}).items() if a in names and b in names}
        with self._diffuse_photos():
            rep = fitlights4.fit_lights(self.M, [('world', 'x')], groups, bounds=False, apply=False,
                                        lamp_views=self._lamp_views(), translucent=trans, ties=ties, compare=states, quiet=True)
        return _js({'compare': [dict(version=lab, **q) for lab, q in zip(labels, rep['compare'])],
                    'note': 'same evidence and scales (of the first version); lower F is better'})

    def map_outlines(self, view, names=None):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return _js(maps4.outlines(self.M, v, self._out('outlines_%s.png' % v), names=names))

    def map_missing_light(self, view):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.missing_light(self.M, v, self._out('missing_light_%s.png' % v))

    def map_uniform_residual(self, view, region):
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.group_residual(self.M, v, self._out('uniform_%s_%s.png' % (region, v)), self.uniform_groups().get(region, []))

    def _area(self, view=None, box=None, region=None):
        if box is not None:
            return regions6.outline_rows(self.S, {'view': self.S.vnames[regions6.view_index(self.S, view)], 'box': list(box)})
        return self._rows_of(region)

    def imprint(self, view=None, box=None, region=None):
        rows = self._area(view, box, region)
        with self._diffuse_photos():
            m = imprint4.measure(self.M, rows)
            c = imprint4.candidates(self.M, rows)
        return _js({'measure': m, 'candidates': c})

    def imprint_try(self, light, view=None, box=None, region=None, sure=True, params=None):
        rows = self._area(view, box, region)
        with self._diffuse_photos():
            res = imprint4.try_light(self.M, light, self.uniform_groups(), rows, sure=sure, params=params, lamp_views=self._lamp_views())
        self.last_try = res
        if res['trial'] is not None and view is not None:
            v = self.S.vnames[regions6.view_index(self.S, view)]
            res['side_map'] = maps4.side(self.M, v, self._out('side_%s_%s.png' % (light, v)), light, res['trial'])
        return _js({k: v for k, v in res.items() if k != 'F_per_group'})

    def imprint_apply(self):
        if self.last_try is None:
            return {'note': 'nothing tried'}
        imprint4.apply(self.M, self.last_try); self._sync()
        return {'kept': self.last_try['light']}

    # ------------------------------------------------------------------ materials
    def _signature(self):
        s = {k: self.state.get(k) for k in ('lights', 'world', 'tau_s', 'regions', 'lamps', 'photos')}
        h = hashlib.md5(json.dumps(_js(s), sort_keys=True, default=float).encode())
        h.update(np.ascontiguousarray(self.reg_row).tobytes())
        return h.hexdigest()[:12]

    def _mat_status(self):
        if self.mat is None:
            return None
        sig = self._signature()
        cur = [f['fit'] for f in self.fits if f['signature'] == sig]
        fit = self.mat['fit']
        return {'texels': int(len(fit)), 'share_of_observed': round(len(fit) / self.S.nobs, 4),
                'fitted_under_current_lights_regions_and_facts': round(float(np.isin(fit, cur).mean()), 4) if len(fit) else None}

    def fit_materials(self, views=None, all=False):
        """per texel the albedo, per region the highlight (lights held): views (a list) or all=True (the whole scene).
        The reply: per region the fitted values, what the photos leave open, how each fact was applied (and any
        contradiction with how much of the photo it concerns), the translucent fits, the seconds per stage."""
        import bake6
        S = self.S
        if all:
            scope = 'all'
        elif views:
            scope = [views] if isinstance(views, str) else list(views)
            scope = [S.vnames[regions6.view_index(S, v)] for v in scope]
        else:
            scope = self.last_mat_views or [S.vnames[0]]
        if scope == 'all':
            rows = np.arange(S.nobs)
        else:
            rows = np.unique(np.concatenate([viewmap.rows_seen(S, S.vnames.index(v)) for v in scope]))
        self.last_mat_views = scope
        rows = rows[~self._lamp_mask()[rows]]
        facts = {i: dict(r['facts']) for i, r in enumerate(self.state['regions'])}
        albedo_prev = (self.mat['rows'], self.mat['albedo']) if self.mat is not None else None
        b = bake6.bake(self.M, rows, facts=facts, translucent=self._translucent_rows(), mirrors=self._mirror_rows(),
                       albedo_prev=albedo_prev, second_pass=getattr(self, 'gloss_on', True))
        if b['mirrors']:                 # the mirrors' measured reflectance, for every later ray that meets them
            for nm_, q in b['mirrors'].items():
                self.state.setdefault('mirror_tint', {})[nm_] = [float(v) for v in q['reflectance']]
            names_ = self._names()
            mir = [i for i, r in enumerate(self.state['regions']) if r['facts'].get('mirror')]
            S.set_mirrors(mir, [self.state['mirror_tint'].get(names_[i], [1.0, 1.0, 1.0]) for i in mir])
            self.M.invalidate()
        self._sync()                     # the sheets the bake may have fitted (lights held)
        fid = 1 + max([f['fit'] for f in self.fits], default=0)
        new = {'rows': rows, 'albedo': b['albedo'], 'diffuse': b['diffuse'], 'metallic': b['metallic'], 'roughness': b['roughness'],
               'F0': b['F0'], 'metal_colour': b['metal_colour'], 'clipped': b['clipped'], 'E': b['E'],
               'fit': np.full(len(rows), fid, np.int32)}
        self.fits.append({'fit': fid, 'views': scope, 'signature': self._signature(), 'texels': int(len(rows))})
        if self.mat is None or scope == 'all':
            self.mat = new
        else:
            old = self.mat
            k = ~np.isin(old['rows'], rows)
            allr = np.concatenate([old['rows'][k], rows]); o = np.argsort(allr, kind='stable')
            mat = {'rows': allr[o]}
            for key in PER_ROW:
                mat[key] = np.concatenate([np.asarray(old[key])[k], np.asarray(new[key]).astype(np.asarray(old[key]).dtype)])[o]
            self.mat = mat
        self.mat['translucent'] = b['translucent']
        self.mat['regions'] = b['regions']
        self.mat['mirrors'] = b['mirrors']
        self.mat_gen += 1
        np.savez_compressed(self._out('materials.npz'), **{k: self.mat[k] for k in ('rows',) + PER_ROW})
        summ = []
        names = self._names()
        for u, r in sorted(b['regions'].items(), key=lambda t: -t[1]['texels']):
            m_ = S.part_row[rows] == u
            d = {'region': names[u], 'texels_fitted': int(r['texels']), 'albedo_median': np.round(np.median(b['albedo'][m_], 0), 3).tolist() if m_.any() else None,
                 'metallic': round(r['metallic'], 3), 'metal_colour': r['metal_colour'] if r['metallic'] > 0.01 else None,
                 'roughness': round(r['roughness'], 3), 'F0': round(r['F0'], 4), 'highlight_share_of_photo': r['highlight_share_of_photo'],
                 'roughness_below_resolution': r['alpha_below_resolution']}
            if 'metallic_range_photos_allow' in r:
                d['metallic_range_photos_allow'] = r['metallic_range_photos_allow']
                d['metal_or_not_decided_by_photos'] = r['metal_or_not_decided_by_photos']
            if r.get('facts'):
                d['facts'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()} for f in r['facts']]
            d['texels'] = int(m_.sum())          # the region's texels in this fit (texels_fitted: the sample its shared values were fitted on)
            if u == 0 and (r['F0'] > 0 or any('highlight layer' in str(f.get('contradiction', '')) for f in r.get('facts', []))):
                # STEP26 section 44 part 11: the default region is everything not outlined, fitted as ONE matte material
                d['note'] = ('the photos show highlights among the surfaces you did not outline. They are all fitted as ONE material here '
                             '(matte, or one highlight layer shared by everything in it), so a glossy surface among them (the rest of a floor '
                             'or a table top your region does not cover, a worktop, a tile, a painted door) does not get the highlight layer '
                             'it needs and keeps its highlights in its albedo, two to three times too bright. map_crossview shows where the '
                             'brightness changes with the view: outline those surfaces as regions, or add them to the region they belong to.')
            summ.append(d)
        kinds = {k_: int(c) for k_, c in zip(*np.unique(b['kind'].astype(str), return_counts=True))}
        tr = {k_: {q_: v_ for q_, v_ in t_.items() if q_ != 'seen_through'} for k_, t_ in b['translucent'].items()}
        return _js({'views': scope, 'texels': int(len(rows)), 'kinds': kinds, 'regions': summ, 'translucent': tr,
                    'mirrors': b['mirrors'], 'E_median': b['E_median'], 'seconds': round(b['seconds'], 1),
                    'seconds_per_stage': b['times'], 'materials_now': self._mat_status()})

    def map_albedo(self, view):
        if self.mat is None:
            return {'note': 'fit_materials first'}
        v = self.S.vnames[regions6.view_index(self.S, view)]
        return maps4.albedo_check(self.M, v, self._out('albedo_%s.png' % v), self.mat['rows'], self.mat['albedo'])

    def map_material(self, view, what):
        if self.mat is None:
            return {'note': 'fit_materials first'}
        S = self.S
        v = S.vnames[regions6.view_index(S, view)]
        rm = viewmap.rows_of_view(S, S.vnames.index(v))
        full = np.full(S.nobs, np.nan, np.float32)
        if what == 'metal_colour':
            v3 = np.zeros((S.nobs, 3), np.float32); v3[self.mat['rows']] = self.mat['metal_colour'] * (self.mat['metallic'][:, None] > 0)
            img = viewmap.enc(np.clip(viewmap.paint(rm, v3), 0, 1))
        else:
            val = {'metallic': self.mat['metallic'], 'roughness': self.mat['roughness'], 'F0': self.mat['F0'] / 0.16,
                   'clipped': self.mat['clipped'].astype(np.float32)}[what]
            full[self.mat['rows']] = val
            img = viewmap.enc(np.clip(viewmap.paint(rm, np.repeat(np.nan_to_num(full)[:, None], 3, 1)), 0, 1))
        path = maps4._save(np.concatenate([maps4.photo(S, v), img], 1), self._out('material_%s_%s.png' % (what, v)))
        return {'path': path, 'scale': 'F0 / 0.16' if what == 'F0' else '0..1'}

    # ------------------------------------------------------------------ render check
    def _mat_key(self):
        h = hashlib.md5(self._signature().encode())
        for f in ('export4.py', 'export_blend4.py', 'render4.py', 'lamps4.py'):
            with open(os.path.join(HERE, f), 'rb') as fh:
                h.update(fh.read())
        for k in ('rows',) + tuple(k for k in PER_ROW if k != 'fit'):
            h.update(np.ascontiguousarray(self.mat[k]).tobytes())
        return h.hexdigest()[:12]

    def _export_mat(self, blend, d):
        import export4
        os.makedirs(d, exist_ok=True)
        lm = self._lamp_mask()
        lamp = np.nonzero(lm)[0]
        mat = self.mat
        drop = lm[mat['rows']]
        if drop.any():
            mat = dict({k: np.asarray(mat[k])[~drop] for k in ('rows',) + PER_ROW}, translucent=mat.get('translucent', {}))
        st = dict(self.state, translucent=[r['name'] for r in self.state['regions'] if r['facts'].get('translucent')], glass=[])
        lamp_E = None
        if len(lamp):
            rt = torch.as_tensor(lamp, device=self.S.C_t.device)
            lamp_E = self.M.E(rt).cpu().numpy()
        seen = [(r['name'], r.get('glass_faces') or []) for r in self.state['regions'] if r['facts'].get('glass') == 'seen']
        return export4.export_state(self.S, st, mat, d, blend, emitter_rows=lamp, emitter_E=lamp_E, glass_seen=seen)

    def _check_scene(self):
        """the scene exactly as export writes it, in a folder of its own per state: the .blend, the state's key, the
        folder, and the seconds the export took (0: this state was there already); older ones are cleared away"""
        key = self._mat_key()
        root = os.path.join(self.work, 'render_check')
        d = os.path.abspath(os.path.join(root, key))
        blend = os.path.join(d, 'scene.blend')
        t = time.time()
        if not os.path.exists(blend):
            out = self._export_mat(blend, d)
            if not (isinstance(out, dict) and out.get('ok')):
                raise RuntimeError('export for the check failed: %s' % str(out)[:500])
            ds = sorted([x for x in os.listdir(root) if os.path.isdir(os.path.join(root, x)) and x != key],
                        key=lambda x: -os.path.getmtime(os.path.join(root, x)))
            for x in ds[KEEP_CHECKS:]:
                shutil.rmtree(os.path.join(root, x), ignore_errors=True)
        return blend, key, d, round(time.time() - t, 1)

    def _look_render(self, names, scale=1):
        import render4
        blend, key, d, t_exp = self._check_scene()
        files, rep = render4.render(self.S, blend, names, os.path.join(d, 'look'), LOOK_SPP if scale == 1 else LOOK_AT_SPP, denoise=True, scale=scale)
        return files, {'export': t_exp, 'blender': rep.get('blender_seconds', 0.0)}

    def look(self, views=12):
        """LOOK at your result: your scene exactly as export writes it, rendered from photos' cameras, each next to its
        photo. For your eyes only: the pictures are denoised, nothing is measured. views: a number n = the n views that
        together show the most of the photographed surfaces (each one adds the most that the ones before do not show;
        'surface_seen' is the share they reach), or a list of view names. Needs a material fit of the whole scene."""
        import render4
        if self.mat is None or len(self.mat['rows']) < self.S.nobs // 2:
            return {'note': 'fit_materials(all=True) first: this shows the whole scene'}
        S = self.S
        t0 = time.time()
        self._sync()
        out = {}
        if isinstance(views, (int, np.integer)):
            vi, share = render4.cover_surface(S, int(views))
            names = [S.vnames[k] for k in vi]; out['surface_seen'] = round(share, 3)
        else:
            names = list(dict.fromkeys(S.vnames[regions6.view_index(S, v)] for v in ([views] if isinstance(views, str) else views)))
        files, sec = self._look_render(names)
        ims = []
        for v in names:
            ph8 = render4.photo(S, v)[0]
            ims.append(maps4.look_panels([('photo ' + v, ph8, True), ('your scene', viewmap.enc(np.load(files[v])), True)],
                                         os.path.join(self.work, 'look', 'look_%s.png' % v), 776))
        return _js(dict(out, images=ims, seconds=dict(sec, total=round(time.time() - t0, 1)), note=LOOK_NOTE))

    def look_at(self, view, box):
        """a closer look: the box [x0, y0, x1, y1] of one view enlarged, side by side: the photo, your scene (rendered
        at three times the photo's resolution, so it shows what a viewer who comes closer sees; left out before a
        material fit of the whole scene) and your regions in colour over the photo. The legend names the regions
        inside the box."""
        import render4
        S = self.S
        k = regions6.view_index(S, view); v = S.vnames[k]
        x0, y0, x1, y1 = [float(q) for q in box]
        ph8 = render4.photo(S, v)[0]
        H, W = ph8.shape[:2]
        a, b, c, d_ = max(0, int(math.floor(x0))), max(0, int(math.floor(y0))), min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
        if c - a < 2 or d_ - b < 2:
            return {'note': 'the box must be [x0, y0, x1, y1] in pixels inside the %d x %d photo' % (W, H)}
        cut = lambda im: im[b:d_, a:c]
        rm = viewmap.rows_of_view(S, k)
        lab = cut(np.where(rm >= 0, self.reg_row[np.maximum(rm, 0)], -1))
        col = np.zeros(lab.shape + (3,)); sel = lab > 0
        col[sel] = PALETTE[(lab[sel] - 1) % len(PALETTE)]
        over = cut(ph8).astype(float)
        over[sel] = 0.45 * over[sel] + 0.55 * col[sel]
        panels = [('photo ' + v, cut(ph8), True)]
        sec = None
        if self.mat is not None and len(self.mat['rows']) >= S.nobs // 2:
            self._sync()
            files, sec = self._look_render([v], scale=LOOK_AT_SCALE)
            k3 = LOOK_AT_SCALE
            panels.append(('your scene', viewmap.enc(np.load(files[v]))[b * k3:d_ * k3, a * k3:c * k3], True))
        panels.append(('your regions', over.astype(np.uint8), False))
        u, n_ = np.unique(lab, return_counts=True)
        legend = [{'region': self._names()[int(i)] if i >= 0 else 'no surface',
                   'colour': PALETTE[(int(i) - 1) % len(PALETTE)].tolist() if i > 0 else None, 'pixels': int(q)}
                  for i, q in sorted(zip(u, n_), key=lambda t: -t[1])]
        w = 1560 // len(panels)                       # the size of the picture that comes back (display)
        p = maps4.look_panels(panels, os.path.join(self.work, 'look', 'at_%s_%d_%d_%d_%d.png' % (v, a, b, c, d_)), w)
        return _js({'path': p, 'legend': legend, 'seconds': sec})

    def render_check(self, views=None, spp=128):
        """the scene exactly as export writes it rendered with Cycles from training views under the photos' settings,
        compared with the photos (measurement only). views: None = a few views covering every region with fitted
        texels; a number n = that many; or a list of view names. Per region and per view: render / photo ratios, 8x8
        block statistics; one image per view: photo | render | log(render / photo)."""
        import render4
        if self.mat is None or not len(self.mat['rows']):
            return {'note': 'fit_materials first'}
        S = self.S
        t0 = time.time()
        self._sync()
        lm = self._lamp_mask()
        rows = self.mat['rows'][~lm[self.mat['rows']]]
        fitted = np.zeros(S.nobs, bool); fitted[rows] = True
        nlab = len(self.state['regions'])
        C = render4.visible_counts(S, rows, self.reg_row, nlab)
        if views is None or isinstance(views, (int, np.integer)):
            vi, share = render4.cover_views(C, n=None if views is None else int(views))
        else:
            vs = [S.vnames[regions6.view_index(S, v)] for v in ([views] if isinstance(views, str) else views)]
            vi = [S.vnames.index(v) for v in dict.fromkeys(vs)]
            share = C[vi].max(0) / np.maximum(C.max(0), 1)
        names = [S.vnames[k] for k in vi]
        blend, key, d, t_exp = self._check_scene()
        files, rrep = render4.render(S, blend, names, os.path.join(d, 'renders'), spp)
        T, Tall = render4.Tally(), render4.Tally()
        pdir = os.path.join(self.work, 'render_check')
        panels = {}
        for v in names:
            rm = viewmap.rows_of_view(S, S.vnames.index(v))
            ph8, P, clip = render4.photo(S, v)
            ok = (rm >= 0) & ~clip
            ok[ok] = fitted[rm[ok]]
            R = np.load(files[v]).astype(np.float64)
            lab = np.where(ok, self.reg_row[np.maximum(rm, 0)], -1)
            T.add(v, lab, R, P); Tall.add(v, np.where(ok, 0, -1), R, P)
            panels[v] = maps4.render_panels(ph8, R, P, lab, os.path.join(pdir, 'check_%s.png' % v), title=v)
        rn = self._names()
        p_all = max(Tall.sums(0)[1], 1e-12)
        objs = []
        for l_ in sorted(T.px):
            sr, sp = T.sums(l_)
            objs.append(dict({'region': rn[l_], 'excess': round((sr - sp) / p_all, 5), 'view_share': round(float(share[l_]), 3)}, **T.stats(l_)))
        objs.sort(key=lambda e: -abs(e['excess']))
        per_view = [{'view': v, 'ratio_all': ra, 'image': panels[v], 'regions': [[rn[l_], r_, n_] for l_, (r_, n_) in sorted(pv.items(), key=lambda t: -t[1][1])]}
                    for v, ra, pv in T.view_ratios()]
        rep = {'views': names, 'spp': int(spp), 'all': Tall.stats(0), 'regions': objs, 'per_view': per_view,
               'seconds': {'export': t_exp, 'blender': rrep.get('blender_seconds', 0.0), 'total': round(time.time() - t0, 1)},
               'note': render4.SUMMARY_NOTE}
        self.check_history.append({'key': key, 'views': names, 'spp': int(spp), 'all': rep['all']})
        json.dump(_js(rep), open(os.path.join(d, 'report_s%d.json' % spp), 'w'), indent=1, default=float)
        return _js(rep)

    # ------------------------------------------------------------------ versions, export
    def save(self, label=''):
        self._sync()
        vid = len([f for f in os.listdir(self.vdir) if f.startswith('v') and f.endswith('.json')]) + 1
        snap = dict(copy.deepcopy(self.state), label=label, time=time.time() - self.t0, nobs=int(self.S.nobs))
        snap['sheets_current'] = bool(self.M.sheets) and getattr(self.M, 'sheets_key', None) == self.M.sheet_key()
        extra = {'reg_row': self.reg_row}
        if self.mat is not None:
            for k in ('rows',) + PER_ROW:
                extra['mat_' + k] = self.mat[k]
            snap['mat_json'] = _js({'translucent': self.mat.get('translucent', {}), 'regions': self.mat.get('regions', {}),
                                    'mirrors': self.mat.get('mirrors', {}), 'fits': self.fits})
        np.savez_compressed(os.path.join(self.vdir, 'v%03d.npz' % vid), **extra)
        json.dump(_js(snap), open(os.path.join(self.vdir, 'v%03d.json' % vid), 'w'), indent=1, default=float)
        return {'version': vid, 'materials': self.mat is not None}

    def _version_id(self, v):
        """a version by its number, or by the label it was saved with (the latest with that label)"""
        try:
            return int(v)
        except (TypeError, ValueError):
            ids = [q['version'] for q in self.versions() if q['label'] == v]
            if not ids:
                raise ValueError('no version with the number or label %r: %s' % (v, [(q['version'], q['label']) for q in self.versions()]))
            return max(ids)

    def versions(self):
        out = []
        for f in sorted(os.listdir(self.vdir)):
            if f.startswith('v') and f.endswith('.json'):
                v = json.load(open(os.path.join(self.vdir, f)))
                out.append({'version': int(f[1:4]), 'label': v.get('label'), 'lights': len(v['lights']),
                            'regions': [r['name'] for r in v['regions']], 'materials': 'mat_json' in v})
        return out

    def rollback(self, version):
        """back to a saved version: state, regions and material fit (the current state is not saved by this)"""
        version = self._version_id(version)
        v = json.load(open(os.path.join(self.vdir, 'v%03d.json' % int(version))))
        z = np.load(os.path.join(self.vdir, 'v%03d.npz' % int(version)))
        glass_before = self._glass_faces()
        self.state = {k: copy.deepcopy(v[k]) for k in ('regions', 'lights', 'world', 'lamps', 'ties', 'tau_s', 'light_cov',
                                                       'sheets', 'mirror_tint') if k in v}
        self.state['photos'] = self.photos
        self.state.setdefault('sheets', {}); self.state.setdefault('mirror_tint', {})
        for r in self.state['regions']:              # versions saved before a fact existed
            for k_, d_ in NEW_FACTS.items():
                r['facts'].setdefault(k_, d_)
        if self._glass_faces() != glass_before:
            self._load(reg_row=z['reg_row'])
        else:
            self.reg_row = z['reg_row'].astype(np.int32)
            self.M.lights = copy.deepcopy(self.state['lights']); self.M.world = np.asarray(self.state['world'], float)
            self.M.tau_s = {k: list(q) for k, q in (self.state.get('tau_s') or {}).items()}
            self.M.sheets = copy.deepcopy(self.state.get('sheets') or {})
            self.M.sheets_key = None                 # refitted when first needed unless a light fit comes first
            self._resolve_lamps()
            self._apply_labels()
        # STEP26 section 32: the sheets saved with a version are the ones its lights and regions were fitted with (one
        # sheet result through the light fit, the bake and the export). Marked stale here, the next bake fitted them
        # again with the lights held, and that fit splits reflection and diffuse transmission differently (bedroom: a
        # curtain 0.43 / 0.575 / 0 from the light fit came back as 0.25 / 0.53 / 0.22). They are stale only if they were
        # when the version was saved (a version saved before this flag: current when it has sheets).
        self.M.sheets_key = self.M.sheet_key() if v.get('sheets_current', bool(self.M.sheets)) else None
        self.mat = None
        if 'mat_rows' in z.files and len(z['mat_rows']) and int(v.get('nobs', -1)) == self.S.nobs:
            self.mat = {k: z['mat_' + k] for k in ('rows',) + PER_ROW}
            mj = v.get('mat_json', {})
            self.mat['translucent'] = mj.get('translucent', {}); self.mat['regions'] = {int(k): q for k, q in mj.get('regions', {}).items()}
            self.mat['mirrors'] = mj.get('mirrors', {})
            self.fits = mj.get('fits', [])
        self.mat_gen += 1
        return {'version': int(version), 'materials': self.mat is not None}

    def export(self, out_blend):
        """the scene in Blender with the lights, world and the last full-scene material fit (fit_materials(all=True))"""
        if self.mat is None or len(self.mat['rows']) < self.S.nobs // 2:
            return {'note': 'fit_materials(all=True) first'}
        self._sync()
        d = os.path.dirname(os.path.abspath(out_blend)) or self.work
        out = self._export_mat(os.path.abspath(out_blend), d)
        bf = {L['name']: self._behind_face(L, note=False) for L in self.M.lights if L['type'] == 'area'}
        bf = {k: v for k, v in bf.items() if v.get('pixels')}
        if bf:
            out['behind_face'] = bf; out['behind_face_note'] = BEHIND_FACE_NOTE
        return _js(out)
