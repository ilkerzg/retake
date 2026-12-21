# From one source shot to a new camera

Retake builds a moving 3D guide from a single video, then asks a video model to
render that guide as footage. These are two different results. The guide has an
explicit camera matrix for every frame. The generated pixels have **no guarantee**
of following those matrices. Review the guide before paying to render it, and
compare the result with both the guide and the source.

Start with the [README](../README.md) for setup and execution. All artifact paths
below are relative to one project directory; `T` stands for a take name.

## The evidence boundary

- **Recorded:** source pixels, timestamps and, when present, audio. The working
  frames are resampled and compressed copies, not original sensor samples.
- **Estimated from those pixels:** masks, landmarks, depth, focal length, meshes,
  camera motion and ground. A reprojection error measures agreement with image
  observations. It cannot establish the true distance to a wall or person.
- **Completed by assumption:** unseen surfaces, out-of-frame limbs, continued
  architecture, clothing thickness and contact between observations. A surface
  can look convincing in the source view and be wrong from the side.
- **Generated:** the final appearance and motion, including anything newly
  exposed by the camera. Generated views are not fed back as source survey data.

Choose a continuous shot with a clear main person in frame 0, a textured static
background and some visible floor. Cuts, zooms, mirrors, crowds crossing the
subject and fast motion blur put different parts of the reconstruction at risk.

## Clock and coordinates

[Preparation](../Pipeline/prepare.py) writes `project.json`, a silent
`segment.mp4` and `shot/frames/000.jpg` through `143.jpg`. The cut is six seconds
at 24 fps. Frame `f` starts at `start_seconds + f / 24` on the source clock;
frame 143 starts at 5.9583 seconds into the cut. Any remaining source frame rate
information is not the timebase for camera keys. The default long edge is capped
at 1280 pixels, respecting rotation and rounding both dimensions to even numbers.

- Image coordinates are in working pixels, origin upper left, x right, y down.
  Boxes use `[left, top, right, bottom]`. The centered pinhole model has one
  `focalPixels`. The shared projection helper uses `(W/2, H/2)`. The consistency
  rasterizer subtracts half a pixel when sampling at integer pixel centers.
- The scene starts in the first camera's frame: x right, y up, looking along −z.
  A `path` entry is a row-serialized 4×4 **camera-to-scene** matrix. Its first
  three columns give right, up and back; the last gives camera position. Invert
  it to project scene points. Positive optical depth is `−z` in camera space.
- `world.json` gives a ground point and normal. The normal need not be scene y.
  Survey fields ending in `_ground_m` use the local ground basis recorded in
  `raw/scene_detail.json`, with the ground point as origin and normal as up.
- Arrays and camera keys start at 0. Blender starts at 1. For example,
  `previz-T-classes-0002.png` describes scene frame 1, not frame 2.

## Stage ledger

[The runner](../Pipeline/run.py) executes the following stages in order. Use
`run.log` to locate the last completed boundary. A stage can leave partial files
or outstanding remote requests even when it did not finish.

| # | Stage | Work and useful boundary artifacts |
|---|---|---|
| 1 | `upload` | Send the segment and selected JPEGs to fal storage. `raw/uploads.json` maps project files to URLs and hashes. |
| 2 | `inventory` | Describe frame 0, choose a subject and fit visible people. Inspect `inventory_000.json` and `assets/body_000_*.ply`. |
| 3 | `subject` | Match the chosen box to a body, track it through the segment and record `subject_id` in `project.json`. See `shot/masks/*.png` and `raw/subject_track.json`. |
| 4 | `depth` | Estimate depth and mask all people every six frames through 138, plus 142. See `assets/moge_depth_*.npy` and `shot/people/*.png`. |
| 5 | `bodies` | Fit the masked subject every `body_step` frames (default 2). Meshes are `assets/shot_body_*.ply`; joint and camera metadata are in `raw/body_shot_*.json`. |
| 6 | `camera` | Solve background motion and depth scale between keyframes. `raw/camera_path.json` contains poses, links and closure checks. |
| 7 | `world` | Establish scale and ground in `world.json`. Check `raw/world_metrics.json` for the floor method. |
| 8 | `scene` | Inventory frames 0, 72 and 142, place additional people and object GLBs, and reconcile repeats in `world.json`. See `objects_requested_*.json` and `raw/world_metrics_*.json`. |
| 9 | `shot` | Build `shot.json` with the original camera and shared motion. Inspect `assets/dancer_shot.npy`, `assets/joints_shot.npy` and `raw/shot_metrics.json`. |
| 10 | `look` | Describe appearance and lighting from frames 0, 72 and **143**. Store the paragraph as `look` in `project.json`. |
| 11 | `detail` | Update `shot.json` with set pieces, props, face and wardrobe. Write `raw/scene_detail.json`, `raw/attached_props.json`, `raw/face_performance.json`, `raw/wardrobe.json` and `raw/sound.json`. |
| 12 | `survey` | Register observations from frames 0, 36, 72, 108 and 142. Inspect `raw/scene_survey.json` and cropped masks in `assets/survey/`. |
| 13 | `finish` | Dress the shared set. Preserve `raw/base_set.json`, write `raw/dressed_shot.json` and `raw/set_detail.json`, and install the finished job as `shot.json`. |
| 14 | `takes` | Build `takes/T.json`, render `shot/previz-T.mp4`, submit the edit and assemble `shot/retake_T.mp4` and `shot/compare_T.mp4`. Also export `shot/scene.blend` with motion caches. |
| 15 | `measure` | Detect and track people in returned footage, compare camera and motion, and write per-take reports under `raw/`. This stage can incur new charges. |
| 16 | `gallery` | Build `shot/gallery.html` and eligible comparison grids such as `shot/takes_grid.mp4`. Missing or flagged takes can be absent from the primary grid. |

**`finish` is before video synthesis, not before paid inference.** The `takes`
stage can submit one take while preparing another. A later failure does not
cancel earlier submissions. Do not use this stage just to inspect geometry.

## What leaves the machine

The following describes the normal data flow, not a retention policy. Treat the
project, receipts, prompts, media URLs and review files as sensitive.

| Remote work | Inputs |
|---|---|
| `openrouter/router/vision` with `openai/gpt-6.3-astra` | Source frame URLs, instructions and, for later inventories, earlier object lists. Produces descriptions, boxes, associations and appearance text. |
| SAM 3.1 image/video RLE and SAM 3 image RLE | Source or output images/video, labels, point or box prompts. The survey uses SAM 3 for box refinement. |
| `fal-ai/sam-3/3d-body`, `fal-ai/sam-3/3d-objects`, `microsoft/moge-3` | Source images, plus subject masks or object boxes where applicable. |
| [MediaPipe Face Mesh on fal](../Pipeline/face_track.py) | Video URL and, when supplied, expected face locations. This includes the source and can include generated or corrected clips. Landmark arrays return to `raw/`. |
| Optional [remote Cycles](../Pipeline/fal_cycles.py) | Worker code, render job and packaged scene assets. Local Blender is the default; it does not make the other stages local. |
| Optional [`google/nano-banana-3/edit`](https://fal.ai/models/google/nano-banana-3/edit/api) | A midpoint guide image with source appearance evidence, followed by remote person segmentation of the proposed still. |
| `alibaba/happy-wan/prime/edit-video` | Guide, prompt, stills and mode-specific references described below. |

The standard upload is the cut and selected frames, not the entire source file.
`later` sends additional footage outside the cut. `performance` can send a face
close-up and the actual voice. Measurement sends sampled output frames and can
pass the returned video URL to another model. Check permissions for each use.

## Reconstructing a shared performance

<a href="media/tracking.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="media/tracking-still.jpg">
    <img width="100%" src="media/tracking.webp" alt="Wedding aisle: the tracked silhouette, fitted body and virtual camera move on a shared frame clock">
  </picture>
</a>

[Tracking and camera path · MP4](media/tracking.mp4) · The left panel shows the
mask in image coordinates. The middle panel shows the fitted body. The right
panel shows the new camera moving around that performance in scene coordinates.

### Tracking, camera and scale

[Subject selection](../Pipeline/subject.py) favors the largest projected body
whose nose lies in the chosen box. Two interior points seed video segmentation.
The source mask keeps the largest connected component of the combined result.
More than 10% empty frames stops the stage. A nonempty mask can still follow the
wrong person: inspect it before, during and after crossings.

[Camera tracking](../Pipeline/camera_path.py) excludes expanded people masks,
matches SIFT features and lifts earlier pixels into 3D using depth away from
discontinuities. Missing depth is `NaN`. The first solve fixes the focal length
at the median of the depth model's estimates. PnP with RANSAC estimates the next
pose; shared depths register the next map to the chain.

A weak or implausibly large move can become `turned only` (zero translation) or
`weak: step limited`. The solver tries up to three prior keys before giving up.
Inspect `links`, `closure` and `long_closure`: a small median pixel miss on each
short link can coexist with a large discrepancy between direct and chained poses.
A missing direct match is not evidence of zero drift.

[World calibration](../Pipeline/world_base.py) compares nearest projected body
depths with frame-0 depth inside the subject mask. At least 100 shared pixels
are required. `metresPerMogeMetre` converts the initial depth scale into the
body model's scale. These are **model-relative metres**, not surveyed distances.
A different plausible body size can give nearly the same image.

The floor search excludes people and favors a plane near the lowest body point
with a normal close to the spine. With insufficient plane support it guesses a
floor there, perpendicular to the spine. For a standing fit with unseen ankles,
consistent evidence can change the global scale of the set and camera travel.
This does not measure foot contact or pin feet to the ground on every frame.

### Motion between observations

[Shot construction](../Pipeline/build_shot_job.py) interpolates camera centers
linearly and rotations spherically. It holds the last pose past the final key,
so frame 143 normally uses the camera at 142. Body motion needs a frame-0 fit,
at least one later fit and consistent mesh topology. `dancer` is the internal
name of the primary actor, independent of what the person is doing.

The solver reconciles each body's focal estimate with the shot lens, smooths
log distance along viewing rays and transforms the fits into the shared scene.
It separates trunk motion from local pose. Vertices often outside the picture
receive stronger smoothing; being in frame does **not** prove visibility behind
another object. Candidate smoothing widths are judged against mask overlap
between fits and the 90th-percentile error of projected upper-body joints.

Vertices and joints use the same linear interpolation and endpoint holds.
`frames_missing` includes intentionally unsampled frames. Check long gaps,
`steadying`, `left_right_continuity` and ground clearance, not just median IoU.
Possible limb swaps are reported, not guaranteed to be corrected. Background
people generally remain static; this is not a motion solve for every person.

![The phone shot from above: point visibility, Blender guide and generated high angle at frame 65](media/visibility.webp)

**Why a high angle can shake.** In the street call, amber vertices projected
inside the source frame in fewer than 5% of sampled poses. Blue vertices were
in frame more often, but may still have been occluded. The high camera exposes
the legs, so small changes in the estimated pose can become visible foot jitter.
Check the [two guides and results](media/street.mp4) before blaming the video
model: if the feet already slide in the guide, revisit the fit first.

### Occlusion and dressing

[Scene extension](../Pipeline/extend_world.py) associates later observations
with existing objects, excludes people from object depth estimates and avoids
treating a cropped edge as a measured boundary. Repeated furniture can still be
duplicated or fused. A single GLB is an estimate of the entire object.

[The survey](../Pipeline/scene_survey.py) dilates the combined subject and people
masks before sampling the set. It ranks up to seven labels per view for text
segmentation and revisits weak matches with boxes. `mask_iou` compares bounds,
not a manually traced contour. A box without an accepted mask can supply interior
depth samples but is not itself an object silhouette. Missing centers stay null.
Same-label observations near one another in 3D can share a track; two items in
the same view cannot enter the same track.

[Wardrobe](../Pipeline/wardrobe.py) votes in body-vertex space and infers hidden
panels and thickness. [Attached props](../Pipeline/attached_props.py) follow the
body; hands can still intersect them. [Finishing](../Pipeline/scene_finish.py)
checks the survey's source and camera fingerprints, then applies procedural
venue, floral, street, interior, object, costume and face detail where supported.
Inspect `replaced`, `layout`, inferred seats and the `set_detail.lock` text in
`shot.json`. Scene-specific rules can add plausible but incorrect geometry or
prompt details. A successful finish checks assets and motion, not physical truth.

![Four Blender layers at frame 53: the subject and floor, seating, other people, then flowers and foliage](media/set.webp)

The blue actor is the same fit in each panel. All four renders use the same
camera and frame. The seating, guests and flower beds show how much of the
overhead view depends on inferred geometry rather than measured surfaces.

[Face motion](../Pipeline/face_motion.py) checks landmarks against the projected
head. At least 75% valid frames activate `assets/performance.npy` and a 512×512
synchronized `shot/face.mp4`. Unsupported expressions fade rather than freezing
indefinitely. The crop retains projected near-face accessories. Detector depth
is not metric. If coverage is insufficient, use `frames` rather than forcing a
performance reference.

## Specifying and inspecting a camera

[Camera keys](../Pipeline/add_take.py) use `[frame, around°, over°, distance]`:

```json
[[0, 0, 0, 3.0], [72, 40, 12, 2.0], [143, 40, 12, 2.0]]
```

At 0 seconds the camera is 3 scene metres from the smoothed body center. At
1.5 seconds (frame 36) the offsets are 20° right and 6° up, at 2.5 metres.
At 3 seconds they reach 40° right and 12° up, at 2 metres. They then hold.
**The camera need not stop:** each offset is relative to the original camera at
that frame, about a moving pivot. The pivot is the mean of actor vertices with
Gaussian smoothing (sigma 6 frames), not the nose or the floor contact point.

The [crane descent](media/crane.mp4) uses a different pair of keys:
`[0, 72, 53, 9.6]` and `[143, -7, -3.5, 3.7]`. The last number is the
distance to the pivot, **not** the camera height shown in the video. Height
comes from projecting the camera position onto the fitted ground normal.

Keys must be strictly increasing integer frames in 0–143. Values ease between
keys with smoothstep and hold outside the keyed interval. Use positive distances
throughout to aim at the pivot with ground-relative roll, or `null` throughout
to rotate the original framing and retain its radius. Do not mix modes. A numeric
distance with zero angles can already reframe the shot. Check `raw/take_T.json`
for height, radius and downward angle ranges; there is no collision avoidance.

[Blender](../BlenderWorker/scene_previz.py) renders clay or optional vertex color
(`paint`) in Cycles. It also renders sparse visible-class images at Blender frames
2, 14, …, 134. Red is the actor, yellow other people, green flowers, blue plants,
magenta built geometry, black floor and white background. These are diagnostic
labels, not extra inputs to HappyWan. Keep `shot/scene-*.pc2` beside
`shot/scene.blend`: the cameras are keyed, but animated vertices live in caches.

### Optional Gaussian scenery

`preview` accepts `splats: true` for a new take. The default remains a clay
guide. This is a local appearance pass, not a new reconstruction model or a
trained radiance field. It works best near the source viewpoint.

1. [Fusion](../Pipeline/splat_field.py) pairs each survey view with its source
   RGB, calibrated MoGe depth, camera and masks. Dilated subject and crowd masks
   exclude moving people. Across rows containing a crowd, only distant samples
   enter the background layer, even inside object masks. This conservative
   guard can omit real scenery and cannot correct every missing person mask.
   Missing or inconsistent evidence stops the request; a fully occluded view
   contributes no samples.
2. Pixel centers are back-projected into the shared world. Later views fill
   holes without repainting an already observed surface. Ground samples are
   flattened to the fitted plane and elongated along grazing rays. Segmented
   flowers form a separate layer. Blue sky without measured depth is treated
   as a distant backdrop, not a metric surface.
3. [Gaussian Splat Lite](https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite)
   renders those layers through the requested camera matrices in a temporary
   WebGL2 page. The [capture worker](../Pipeline/splats/capture.mjs) binds only
   to `127.0.0.1` on a random port for this job. A random path scopes access to
   local modules and the field buffers. It closes its own page and server when
   finished. No source or guide is sent to a remote service during preview.
4. [Composition](../Pipeline/splat_guide.py) uses the visible Blender classes
   on every supported frame. Actor and guest pixels remain Blender pixels.
   Sparse alpha, thin slivers and incompatible surface labels suppress color.
   The contribution fades from 30° to 60° away from the nearest observed
   camera direction. At 60° or more it is zero. This is a heuristic: a large
   translation can still expose a disocclusion at a small rotation.
5. `splat_coverage` reports the mean fraction of non-person pixels with at
   least 50% splat weight, plus the first and last second, field point count
   and number of entirely Blender frames. `takes/T.done` also records `by_frame`.
   Coverage does not measure correctness. If nothing contributes, the original
   Blender bitstream is preserved. Renderer failures are errors, not valid
   zero-coverage results.

A matching, content-checked clay camera may supply the base movie. Temporary
dense masks do not increase the sparse measurement schedule. The exported
`.blend` contains the actual geometry and cameras, not the composited colors.
`preview` binds the survey, masks, depth, renderer code and lockfile to this
take only. Review the resulting MP4 and plan; it is this MP4 that becomes
Video 1, with no new reference slot or extra paid stage. Use local Cycles
for this option, not painted or borrowed raw jobs.

## HappyWan inputs and conditional repairs

Video 1 is always the rendered guide. The request specifies `720p` and
`audio: false`. The prompt combines camera prose, the project look, reference
instructions and any set lock. Camera matrices and meshes are not sent to the
video editor as geometric constraints. Normally the stills are frames 0, 72 and
143. `references` selects what else the editor sees:

| Mode | Additional reference | Trade-off |
|---|---|---|
| `segment` | The simultaneous silent segment as Video 2. | Strong appearance and gesture evidence; may pull framing back to the source. Default if the field is omitted. |
| `frames` | No Video 2. | Less competing camera motion; fewer cues for expressions and changing appearance. |
| `later` | A silent clip requested for six seconds starting 6.5 seconds after the cut **starts**. | Requires extra source footage. Appearance, people or setting may have changed. |
| `performance` | The synchronized face crop and, if available, `shot/source_audio.wav`. | Requires an active face track. The crop is expression evidence, not the intended shot scale. |

The runner's generated default takes explicitly choose `performance` when the
face track is active, otherwise `frames`. This differs from omitting the field.

**Optional framing repair:** `match_view` replaces the normal stills with one
[camera-matched midpoint image](../Pipeline/view_reference.py). Nano Banana 3
edits the guide with source stills or an aligned masked actor, returning one 2K JPEG.
The image receipt is keyed by model and inputs. Resuming an already submitted
video reuses its exact accepted still without ordering another image.
It costs an image edit and a mask check before video submission. The check rejects
aspect changes, poor guide overlap (IoU below 0.60), a source advantage above
0.08 or detected background copying on a substantial turn. Inspect
`raw/photo_check_T.json`. Passing one frame does not validate an entire arc.

**Conditional performance repair:** `assets/happywan_T.mp4` remains the raw
return. At the project rate, a result one to four frames short is eligible for
[clock correction](../Pipeline/take_clock.py) only if facial evidence, including
late mouth motion, favors compressed time over a cut. At matching dimensions,
[speech recovery](../Pipeline/speech_detail.py) can transfer visible same-time
mouth detail when speech is flattened, or [eye recovery](../Pipeline/blink_detail.py)
can repair spurious closures from nearby generated frames. A retimed clip skips
mouth transfer. Candidates are uploaded and re-tracked; lack of measured
improvement leaves the prior version in use. Check `raw/assembled_T.json` and
any `timing_T`, `speech_T` or `eyes_T` reports in `raw/`.

[Assembly](../Pipeline/take_media.py) muxes available source audio locally for
all modes, without stretching the voice. A short return can stay short. The
comparison is source, guide, result from left to right and stops at the shortest
video. Check the actual final duration and last syllable separately.

## Reading quality reports

![Crane shot: guide frame 125, result frame 124, and the projected body and tracked person outlined on the result](media/audit.webp)

In the [crane shot](media/crane.mp4), the best alignment pairs output frame
124 with guide frame 125. Blue traces the projected body and gold traces the
person tracked in the result. Look at the feet: the contours separate even
when the torso lines up. Median silhouette IoU over the 141 returned frames
was **0.737** at that offset. The comparison uses the measured shift; it does
not add the three missing frames or change playback speed.

1. [Body](../Pipeline/measure_retake.py) — `raw/measure_T.json`. Sparse SAM
   detections identify one person against both cameras. Competing candidates
   can make identity ambiguous. A video track is checked against non-prompt
   detections; median agreement below 0.50 is a mismatch. Inspect coverage and
   `tracker_status` first. IoU is intersection divided by union; null means no
   measurement, not zero. The projected body alone ignores foreground blockers.
2. Timing — the alignment search maps returned frame `f` to
   `round(f × scene_fps / returned_fps) + shift`, trying −4 through +4. A positive
   shift compares with a **later** scene frame. This diagnosis does not retime
   the movie. Check unshifted playback and short-term center motion as well.
3. [Visible classes](../Pipeline/measure_classes.py) — `raw/classes_T.json`.
   Invented and missing shares compare person pixels with visible guide classes
   using a spatial margin. They are not person counts. Sky is a bright-blue
   proxy in the result. Missing class frames can leave only sparse person checks.
4. [Camera audit](../Pipeline/camera_audit.py) — `raw/camera_audit_T.json`.
   Look for source-like framing, stationary background features across regions,
   and, where available, face direction inconsistent with the requested turn.
   Similar silhouettes can conceal a failed orbit. No warning is not a pass.
5. `raw/performance_T.json` compares mouth, blink, brow and smile signals at
   playback timestamps for performance takes. Check paired coverage. Correlation
   can be unavailable for nearly constant signals and does not verify identity.
6. [Consistency](../Pipeline/measure_consistency.py) — `raw/consistency.json`
   compares color differences on shared projected surfaces when at least two
   measured takes have no current camera warning. Read sample counts and the
   within-source baseline. Lighting and projection errors also change color.

## Resuming without losing evidence

- Keep one writer per project. Inspect `run.log`, the relevant report and any
  outstanding requests before restarting. Preserve `raw/`, `params/` and the
  original inputs. Do not assume a stopped process means no charge occurred.
- [Endpoint receipts](../Pipeline/fal_call.py) bind a job name to the exact model
  and parameters, including URLs. `raw/NAME.json.pending` with a request ID can
  resume the same request. Without an ID, reconcile with fal history first.
  Never delete a pending receipt to force a retry. Separate remote functions
  such as landmark extraction do not use this request ledger.
- `takes/T.done` binds the scene, worker, geometry, keys and paint choice to the
  job and guide hashes. It is not a video receipt. For changed geometry, camera,
  prompt or references after submission, preserve the old take and use a new
  name. Do not rename a receipt or overwrite the original guide.
- Some upstream stages reuse files by existence. A changed source, cut or focal
  assumption needs a separate project, not a partial overwrite. For a survey
  fingerprint mismatch, resolve the source or camera change before surveying
  again. For bad novel views, check masks, floor, camera links and guide first:
  another video edit cannot make an incorrect guide geometrically correct.
