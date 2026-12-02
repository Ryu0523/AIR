# AIR: Agentic inverse rendering of indoor lighting and materials

**[Project page](https://ryu0523.github.io/cmu_16823_project/)** · **[Video](https://ryu0523.github.io/cmu_16823_project/#video)**

![The kitchen in four stages: the bare geometry that is given, the recovered lights, the recovered materials, and the scene rendered again](media/teaser.jpg)

Given photos of a room from known cameras and the room's geometry, this program recovers the room's lights and the
material of every surface, as a Blender scene that can be rendered again, also under new lights.

An LLM agent (Claude Opus 5.5) does the part that needs judgement. It looks at the photos, proposes the lights (a
window, a ceiling lamp, the sun), outlines regions of one material and states what photos cannot decide (metal or
not, matte or polished, glass, mirror). A tool set does everything numerical: it fits the strengths and colours of the
lights and the per-texel materials from the photos, and reports for every proposal what the photos support,
contradict or leave open. The agent then looks at its scene next to the photos, lists what differs, finds the causes
and corrects them.

![Overview of the method: the agent proposes and judges, the tool set fits and checks](media/method.png)

| folder | what it is |
|---|---|
| `lptk6/`, `lptk3/` | the tool set: scene preparation, a server that holds one scene, and 31 tools (regions and facts, lamps and lights, fits, pictures, save and export) |
| `agent/` | `run.py`, which runs the agent on a scene through the Claude API, and the agent's task text `prompt.md` ([agent/README.md](agent/README.md)) |
| `scenes/bitterli/` | rebuilds the rooms of the experiments from Bitterli's scene files ([scenes/bitterli/README.md](scenes/bitterli/README.md)) |

## Results

Four rooms (a kitchen, a bedroom and a classroom from [Bitterli's rendering resources](https://benedikt-bitterli.me/resources/),
and an apartment), 132 photos each. The recovered scene is rendered from held-out cameras and compared with the true
scene: under the lighting of the photos, and under three new lightings (the test of whether lights and materials were
separated). PSNR in dB, median over the views, mean over the rooms and, for the new lighting, over the three set-ups.

| | original lighting | new lighting |
|---|---|---|
| baseline: the same agent without the tools (it works in Blender with scripts of its own) | 25.94 | 23.78 |
| agent with the tools | **27.54** | **30.47** |
| upper bound: the true scene rendered again with another random seed | – | 34.97 |

![The kitchen under a new lighting at two held-out views: the true scene, the baseline, ours](media/relit.jpg)

The kitchen under one of the new lightings, at two held-out views. The
[project page](https://ryu0523.github.io/cmu_16823_project/#results) shows every room under every lighting.

[![The film: four rooms, from the bare geometry to a scene that can be rendered again](media/video.jpg)](https://ryu0523.github.io/cmu_16823_project/#video)

The film (two minutes, no sound) goes through the four rooms: for each light and each kind of surface, what the agent
set, what it tried and what the tools fitted. The picture links to it on the project page.

## Requirements

- An NVIDIA GPU. The ray tracer is Mitsuba 3 in its `cuda_ad_rgb` variant. The work was done on an RTX A6000 (48 GB);
  the largest of our four rooms needed about 31 GB during the material fit.
- [Blender](https://www.blender.org) (5.2 LTS was used). The tools start it for the scene preparation, the pictures
  and the export. Set the environment variable `LP_BLENDER` to the program if `blender` is not on the `PATH`.
- Python 3.11 with PyTorch (CUDA) and the packages of `requirements.txt`, in one environment. Among them is the Claude
  Agent SDK, which brings its own Claude Code binary of about 400 MB.
- For the agent: a Claude API key, and on Windows [Git for Windows](https://git-scm.com/download/win).
- Everything was developed and run on Windows 11. Other systems were not tried.

## Install

```
git clone https://github.com/Ryu0523/cmu_16823_project.git
cd cmu_16823_project
pip install torch --index-url https://download.pytorch.org/whl/cu128     # the build for your CUDA
pip install -r requirements.txt
```

Everything runs in this one environment (Python 3.11 was used).

## Prepare a scene

A scene is a folder:

```
SCENE/
  scene.blend      the room's geometry and nothing else: one mesh object (join yours), no lights, no world light,
                   no materials. The export adds the lights and materials to a copy of this file.
  cameras.json     {"camera_angle_x": horizontal field of view in radians,
                    "frames": [{"view": "v0000", "transform_matrix": 4x4 camera-to-world}, ...]}
                   Blender's camera convention: x to the right, y up, the camera looks along -z.
  images/          v0000.png, v0001.png, ...: one photo per frame, all of one size, 8-bit sRGB
```

The photos are read as radiance through the sRGB curve at exposure 0, and a pixel at 255 counts as clipped. Renders
must therefore be saved with the Standard view transform (not Filmic or AgX) and without render noise; real photos
must be brought to that form (linear response, one exposure for all views). Our rooms had 132 views of 640 x 360
pixels each.

```
python lptk3/prep.py SCENE            # the mesh and, per view, which surface every pixel sees   -> SCENE/lptk3/
python lptk3/make_normals.py SCENE    # optional: shading normals, so that curved surfaces are not lit as facets
python lptk6/build_caches.py SCENE    # optional: the texel grid and the radiance cache, ahead of the first run
```

`prep.py` takes about a minute. The caches take longer and need the GPU; the tool server builds them at its first
start when they are missing. For our rooms they are 2 to 12 GB each.

### Example: a room of the experiments, from Bitterli's scenes

The kitchen, the bedroom and the classroom of the experiments are "Country Kitchen" by Jay-Artist (CC BY 3.0),
"Bedroom" by SlykDrako (CC0) and "Japanese Classroom" by NovaZeeke (CC BY 3.0), as published by Benedikt Bitterli.
The scene files are not in this repository; the scene folder is built from the download. For the kitchen:

1. Download the scene in its Mitsuba version and unpack it:
   <https://benedikt-bitterli.me/resources/mitsuba/kitchen.zip> (`bedroom.zip`, `classroom.zip` for the other two).
   You get a folder `kitchen/` with `scene_v3.xml`, `models/` and `textures/`.
2. Build the scene folder. This converts the scene to Blender, renders the 132 photos from our cameras, removes
   materials and names, joins everything into one mesh and stitches it; about three quarters of an hour on an
   RTX A6000, nearly all of it rendering:

   ```
   python scenes/bitterli/make_scene.py kitchen PATH/TO/kitchen SCENES/kitchen
   ```
3. Prepare it for the tools:

   ```
   python lptk3/prep.py SCENES/kitchen
   python lptk3/make_normals.py SCENES/kitchen SCENES/kitchen/_build/bare/scene.blend
   ```
4. Run the agent on it (next section): `python agent/run.py --scene SCENES/kitchen --work RUNS/kitchen_1`

[scenes/bitterli/README.md](scenes/bitterli/README.md) describes each step. The fourth room, the apartment, is not
one of Bitterli's scenes and cannot be rebuilt this way.

## Run the agent

```
export ANTHROPIC_API_KEY=...          # PowerShell: $env:ANTHROPIC_API_KEY = "..."
python agent/run.py --scene SCENE --work RUNS/room_1
```

`--work` is a new folder; the agent works in it. The program starts the tool server, gives the agent its task, and
when the agent has finished saves and exports the state once more and stops the server. In the work folder
afterwards:

| file | |
|---|---|
| `final.blend` with `albedo_atlas.png`, `metal_atlas.png`, `params_atlas.png`, `lamp_atlas.png`, `sky.exr` | the result: the room with the lights and the materials; open it in Blender (Cycles) |
| `versions/` | the states the agent saved (`--from RUNS/room_1 3` starts another run from version 3) |
| `agent_log.txt`, `final_message.txt`, `server.log` | what the agent said and called, its own report of the run, every call the tool server carried out |

The task has a time limit, `--minutes 60 --reserve 15` by default: the agent is told to stop working on the scene
after 45 minutes and to have saved and exported by 60, and it keeps these times itself. More in
[agent/README.md](agent/README.md): the key (a key file, a key scoped to an organization), what the agent may do,
cost.

## The tools without the agent

The server holds one scene; every tool is one call:

```
python lptk6/server6.py SCENE RUNS/manual             # prints "lptk6 server ready"; leave it running
python lptk6/client6.py RUNS/manual help              # the manual
python lptk6/client6.py RUNS/manual views             # a contact sheet of the photos
python lptk6/client6.py RUNS/manual region '["wall", "v0012"]' '{"box": [10, 20, 200, 180]}'
python lptk6/client6.py RUNS/manual shutdown
```

`agent/prompt.md` is the agent's task text; together with the manual it describes the whole procedure: regions and
their facts, lamp marks and lights, the fit of the lights, the fit of the materials, the review of the result against
the photos, saving and exporting.

## Test

```
python agent/tests/smoke_api.py [--key-file KEY.txt] [--workspace wrkspc_...]
```

Five steps with the real API and a stand-in tool server (no GPU, about ten to twenty cents).

## Limits

- The geometry is an input and is taken as exact; the method does not reconstruct it.
- Thin translucent things are handled badly: sheer curtains turn grey with ragged edges, glass lampshades turn dark.
- Tested on four synthetic rooms only, with exact geometry and noise-free renders; real photographs were not tried.
- The regions of one material, which the agent outlines on the photos, are not accurate: their borders are ragged, and
  a small thing that is missed gets the wrong material (the wine glasses of the kitchen came out opaque until they
  were outlined as glass). Pictures are on the [project page](https://ryu0523.github.io/cmu_16823_project/#limits).

## License

MIT, see [LICENSE](LICENSE).
