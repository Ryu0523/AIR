# The Bitterli rooms of the experiments

Three of the four rooms come from [Benedikt Bitterli's rendering resources](https://benedikt-bitterli.me/resources/):
the kitchen is "Country Kitchen" by Jay-Artist (CC BY 3.0), the bedroom "Bedroom" by SlykDrako (CC0), the classroom
"Japanese Classroom" by NovaZeeke (CC BY 3.0). The scene files are not in this repository; `make_scene.py` rebuilds
the scene folders of the experiments from the downloads
(`https://benedikt-bitterli.me/resources/mitsuba/kitchen.zip`, `bedroom.zip`, `classroom.zip`). The fourth room, the
apartment, is not a Bitterli scene and cannot be rebuilt from here.

```
python scenes/bitterli/make_scene.py kitchen PATH/TO/kitchen SCENES/kitchen
python lptk3/prep.py SCENES/kitchen
python lptk3/make_normals.py SCENES/kitchen SCENES/kitchen/_build/bare/scene.blend
```

`PATH/TO/kitchen` is the unpacked download in its Mitsuba version: the folder with `scene_v3.xml`, `models/` and
`textures/`. Each download has its own licence file (the kitchen is CC BY 3.0); it applies to what you build from it.

| step | script | what it does |
|---|---|---|
| 1 | `build_blend.py` (with `mixml.py`) | the scene as a Blender file with its materials and lights. Kitchen: with the lamps that were switched on for the experiments (`lights_on_kitchen.json`). Classroom: lit anew, by a sun through the windows and ceiling panels (`lights_classroom.json`, `apply_lights.py`) |
| 2 | `render_views.py` | the photos: the 132 cameras of `cameras_<room>.json`, 640 x 360, Cycles, a seed per view; once as rendered (`photos_raw/`) and once denoised (`images/`, which the tools read) |
| 3 | `bare_scene.py` | the geometry alone: every mesh becomes an object `geo_NNN`; materials, names, lights and the world are removed, since names and materials would tell which faces are glass or lamps |
| 4 | `make_merged.py` | one mesh, without UV maps and attributes (their islands would outline the original objects) |
| 5 | `stitch.py` | the mesh cut along every line where its surfaces touch or pass through each other (Blender's exact self-intersection); nothing is moved or deleted |

The result is a scene folder as the main README describes (`scene.blend`, `cameras.json`, `images/`,
`photos_raw/`). `_build/` in it keeps the intermediate files; `_build/gt.blend` is the true scene with its materials
and lights, for evaluation only.

Rendering takes most of the time: on an RTX A6000 the 132 photos took about 20 minutes as rendered and 20 minutes
denoised per room (the classroom's photos as rendered use 4096 samples and take longer). The stitching takes from
seconds (classroom) to four minutes (bedroom). `--views v0000,v0001` renders only the named views, for a quick try.

Checked against the scene folders of the experiments, for each of the three rooms, with one view rendered (Blender
5.2.3, the same machine): the stitched mesh is the same, vertex for vertex; the photo as rendered differs in no pixel
by more than one grey level; the denoised photo is equal in 94 to 96 % of its pixels and one grey level off in the
rest. The other 131 views of each room were not rendered again for this check.
