# Retake: changing the camera in a recorded shot

This Python pipeline takes six seconds of a single video, estimates the camera and the main person's motion, and builds a shared 3D scene. You can move a virtual camera in that scene, review a clay render in Blender, then ask HappyWan to turn the guide into footage. The original performance stays on the same timeline.

**The 3D guide and the generated video are different artifacts.** A model can reproduce the original framing, miss a gesture or invent a surface that was never visible. The last part of the pipeline measures those failures against both the source and the guide.

[Technical walkthrough](docs/pipeline.md) · [Agent and MCP instructions](AGENTS.md) · [Camera request](examples/orbit.json) · [MIT license](LICENSE)

## How it works

| Boundary | What happens | What to inspect before continuing |
|---|---|---|
| Prepare | FFmpeg cuts a local movie to 144 frames at 24 fps. | `segment.mp4` and the frames at 0, 72 and 143. Choose a continuous shot with one clear subject. |
| Track | GPT-6.3 Astra inventories the scene. SAM 3D Body and SAM 3.1 masks identify and follow the subject. | `shot/masks/` during crossings. A nonempty mask can track the wrong person. |
| Reconstruct | MoGe-3 supplies depth. Local feature matching, camera fitting and body interpolation place the actor, SAM 3D Objects meshes and floor in one coordinate system. | `raw/camera_path.json`, `raw/shot_metrics.json` and `world.json`. Estimated metres are not ground truth. |
| Add detail | Five source views constrain the set. Face Mesh, garment masks, attached props and procedural geometry add visible motion and detail. | `raw/scene_survey.json`, `raw/set_detail.json` and face coverage. Some hidden surfaces are guesses. |
| Move the camera | Blender renders the same scene from a preset or keyframed camera, including sparse class masks. | `shot/previz-<take>.mp4`. Check foot contact, face direction, parallax and occlusions before buying a render. |
| Generate | HappyWan receives the guide as its primary video. You choose what additional evidence it receives. | `shot/compare_<take>.mp4`: source, guide and result on one clock. |
| Measure | Segmentation, tracking and background features compare the result to both cameras. Local HTML brings the clips and reports together. | `raw/camera_audit_<take>.json` and `shot/gallery.html`. A missing warning does not certify a good take. |

The [stage reference](docs/pipeline.md) explains all 16 stages, coordinate transforms, fallback assumptions, smoothing, face and speech timing, reference selection, evaluation and recovery.

## Set up a checkout

Use Python 3.11 or 3.12 on a POSIX system, [uv](https://docs.astral.sh/uv/), FFmpeg with `libx264` and `ffprobe`, and [Blender](https://www.blender.org/download/) with Cycles and H.264 support. Use Blender 5.2 as a reference. Set `RETAKE_BLENDER` to the executable if it is not on `PATH`.

From the repository root:

```sh
uv sync --locked --python 3.11
. .venv/bin/activate
export RETAKE_WORKSPACE="$HOME/retake-work"
mkdir -p "$RETAKE_WORKSPACE/inputs"
python -m retake call doctor
python -m retake tools
```

The workspace should be a dedicated, trusted directory **outside this checkout**. Paths in tool results are relative to the named project directory. `doctor` checks local dependencies and host policy; it does not authenticate or send requests.

**Local work:** preparation, status, camera previews on an existing reconstruction, Blender export and gallery generation. **Remote, potentially billable work:** reconstruction, video editing and measurement. These require an authorized [fal account](https://docs.fal.ai/) with access to the listed models and remote functions. The SDK uses your existing fal credentials. Never put credentials in a project, request or MCP configuration file.

## Run one shot

### 1. Prepare locally

Put a video you have permission to process at `$RETAKE_WORKSPACE/inputs/walk.mp4`. Leave at least six seconds from the selected start time.

```sh
python -m retake call prepare '{"project":"walk","source":"inputs/walk.mp4","start_seconds":0}'
python -m retake call status '{"project":"walk"}'
```

Review `$RETAKE_WORKSPACE/walk/segment.mp4`. A different source or cut needs a new project name. Nothing has been uploaded.

For the **Wedding aisle** example, the [pinned preset](examples/wedding-aisle.json) identifies [the source post](https://x.com/joeatkins99/status/2134380722786107516), the exact file hash and start frame 143. Copy the preset into `inputs/` beside an authorized, byte-identical `wedding-aisle-2134380722786107516.mp4`. Use `{"project":"aisle","source":"inputs/wedding-aisle.json"}` with `prepare` and omit `start_seconds`. No footage is bundled or fetched automatically.

### 2. Reconstruct in checkpoints — paid

Each command below that uses `--allow-paid` can upload media and incur charges. `approve: true` is a separate per-call decision, not a spending cap. Check the [data sent to each service](docs/pipeline.md#what-leaves-the-machine) first. Do not paste an entire sequence unattended.

```sh
python -m retake --allow-paid call reconstruct '{"project":"walk","until":"subject","approve":true}'
```

Inspect `raw/subject_track.json` and `shot/masks/`. If the actor is right, continue the same project. `until` is inclusive; `camera` and `shot` are useful intermediate stops for difficult footage.

```sh
python -m retake --allow-paid call reconstruct '{"project":"walk","until":"finish","approve":true}'
```

The checkpoint advances after each successful stage. `finish` creates the dressed `shot.json`; it does **not** order a video. Keep the workspace in place: scene manifests use absolute asset paths.

### 3. Preview a camera locally

```sh
python -m retake call preview - < examples/orbit.json
python -m retake call preview '{"project":"walk","take":"overhead","preset":"high"}'
python -m retake call export_scene '{"project":"walk"}'
```

The [orbit request](examples/orbit.json) moves 40° right and 12° up while closing from 3 to 2 metres, then follows the subject. Offsets are relative to the **moving original camera**. Omit every distance to preserve source framing. Presets are `high`, `side_left`, `side_right` and `arc`. Review the actual move rather than relying on its name.

`preview` returns the guide path, measured camera ranges, `review_id` and `planned_inputs`. The plan uses **local paths** in place of future upload URLs. It is built by the same code that constructs the live request. By default a new tool-created take uses `frames`.

| `references` | What HappyWan receives in addition to the guide, prompt and three stills |
|---|---|
| `frames` | No second video. Useful when the old camera keeps leaking into the result. |
| `segment` | The simultaneous silent source cut as a second video. |
| `performance` | A synchronized face crop and, when available, source audio. Requires reliable face tracking and permission to send the voice. |

With `match_view: true`, **render** requests one camera-matched 2K JPEG from [Nano Banana 3](https://fal.ai/models/google/nano-banana-3/edit/api) and pays for a mask check. The accepted image replaces the three stills. `preview` reports `generate_matched_still` and `matched_still_model` before you approve the cost. An already submitted video keeps its original reference.

For a new camera or new reference settings, choose a new take name. `export_scene` is optional; keep the `.pc2` motion files beside `shot/scene.blend`.

#### Optional: add photographed scenery to a guide

For a small camera move, try [the near-camera example](examples/splats.json). `splats` is **off by default**. It reprojects color and depth from the existing survey locally. Blender still supplies the people, their motion and areas with insufficient evidence. It cannot recover the back of an unseen building. For a large turn or overhead view, start with the ordinary Blender guide.

Only this option needs Node.js 22.12+, npm and WebGL2. Use local Chrome or Chromium, or a parked WebKit page when running inside Tern on macOS. `RETAKE_CHROME` selects a specific browser executable. Install the pinned packages once. Preview needs loopback, not internet access:

```sh
npm ci --ignore-scripts --prefix Pipeline/splats
python -m retake call doctor
python -m retake call preview - < examples/splats.json
```

Inspect `optional.splats` in `doctor`, then watch `shot/previz-near_splats.mp4`. Compare `splat_coverage.first_second` and `last_second`: each is the fraction of non-person pixels getting at least half their color from the splats, **not** a quality score. For an A/B comparison, use the same keys under another take name with `splats: false`. [How support and fallback work](docs/pipeline.md#optional-gaussian-scenery).

### 4. Render only the reviewed take — paid

Watch `shot/previz-orbit.mp4` and inspect its plan. To recover the ID, call `preview` with just the project and take. Paste the ID from the reviewed response when prompted. A stale ID, changed camera or changed guide stops before submission.

```sh
printf 'Reviewed orbit ID: '; read -r REVIEW_ID
python -m retake --allow-paid call render "{\"project\":\"walk\",\"take\":\"orbit\",\"review_id\":\"$REVIEW_ID\",\"approve\":true}"
```

Watch `shot/compare_orbit.mp4`. Check especially the first and last steps, mouth closures, hand contact and whether background parallax matches the guide. The source audio is muxed locally when available.

### 5. Evaluate and review

Measurement is a separate **paid** decision. The gallery is local and can also be created without measurements.

```sh
python -m retake --allow-paid call measure '{"project":"walk","take":"orbit","approve":true}'
python -m retake call gallery '{"project":"walk"}'
```

Open `$RETAKE_WORKSPACE/walk/shot/gallery.html`. Flagged takes remain available for review but are excluded from the primary grid. If a run stops, call `status` and read [how to resume](docs/pipeline.md#resuming-without-losing-evidence) before doing anything billable. Never delete a pending receipt to force a retry.

## Using an agent or contributing

The [agent guide](AGENTS.md) contains a stdio MCP configuration, the tool contract, approval rules and recovery decisions. The low-level scripts under `Pipeline/` are for implementation work; the raw `takes` stage can submit **all** active cameras and does not implement the tool host's approval policy.

Run `python -m unittest discover -s checks -v` for offline checks. For a contribution, include a reproducible input description, the affected stage and an observable before/after result. Useful areas include long occlusions, camera drift, static background people, facial timing and tests for copied framing. Do not attach private source media, signed URLs or account data.

The [MIT license](LICENSE) covers this code and documentation. It does not grant rights to input footage, hosted models, third-party software or generated likenesses. Check those rights and the service terms separately.
