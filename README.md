# Agentic inverse rendering of indoor lighting and materials

Given photos of a room from known cameras and the room's geometry, this program recovers the room's lights and the
material of every surface, as a Blender scene that can be rendered again, also under new lights.

An LLM agent (Claude Opus 5.5) does the part that needs judgement. It looks at the photos, proposes the lights (a
window, a ceiling lamp, the sun), outlines regions of one material and states what photos cannot decide (metal or
not, matte or polished, glass, mirror). A tool set does everything numerical: it fits the strengths and colours of the
lights and the per-texel materials from the photos, and reports for every proposal what the photos support,
contradict or leave open. The agent then looks at its scene next to the photos, lists what differs, finds the causes
and corrects them.

| folder | what it is |
|---|---|
| `lptk6/`, `lptk3/` | the tool set: scene preparation, a server that holds one scene, and 31 tools (regions and facts, lamps and lights, fits, pictures, save and export) |
| `agent/` | `run.py`, which runs the agent on a scene through the Claude API, and the agent's task text `prompt.md` ([agent/README.md](agent/README.md)) |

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

## What is not here, and limits

- The four rooms of the report. They were made from other people's assets; this repository has no scene data.
- The evaluation (rendering held-out views and new lightings against ground truth).
- The results of the report were made in two steps: a first run of the agent, then separate reviewer agents that
  compared pictures of the result with the photos, and a second run that worked through their list. Here the review
  is part of the one task: the agent looks at its own result, writes the list and corrects the causes. Apart from
  this, the time limit and one sentence that named folders of the development machine, the task text is the one of
  the report's runs. Results in this one-run form have not been measured yet.
- The geometry is an input and is taken as exact. The method does not reconstruct it.
- Nothing confines the agent or stops it at the time limit: the task text tells it to stay in its work folder and to
  keep the times, and it runs shell commands with your user's rights. Use a container, a virtual machine or a
  restricted account where that matters.
- `lptk6/` and `lptk3/` are copied from the development repository unchanged, except for the path of Blender and
  three other machine-specific lines; their comments refer to design notes that are not included.

## License

MIT, see [LICENSE](LICENSE).
