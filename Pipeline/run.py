#!/usr/bin/env python3
"""Runs the Retake pipeline on a project, from its 144 frames to re-rendered takes, resuming where it stopped.

usage: RETAKE_PROJECT=<dir> run.py <last step> [<first step>]
       RETAKE_PROJECT=<empty dir> run.py --studio <movie> <start seconds>
       RETAKE_PROJECT=<dir> run.py studio [<first step>]

prepare.py must have run. Paid calls are keyed by name and exact inputs; a pending
receipt is resumed rather than submitted again. Progress is printed as lines
"STEP <name> ..." and written to <project>/run.log.

Steps: upload, inventory, subject, depth, bodies, camera, world, scene, shot, look, detail, survey, finish, takes, measure, gallery.
The studio target stops after finish, with an editable Blender file, before any paid video render.
"""
import concurrent.futures, fcntl, glob, json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if __name__ == '__main__' and sys.argv[1:2] == ['--studio']:
    if len(sys.argv) != 4:
        sys.exit('Choose a movie, a start time and an empty destination folder.')
    source = Path(sys.argv[2]).resolve()
    if not source.is_file() or source.suffix.lower() == '.json':
        sys.exit('Choose a readable local movie.')
    subprocess.run([sys.executable, str(Path(HERE, 'prepare.py')), str(source), sys.argv[3]],
                   stdout=subprocess.DEVNULL, check=True)
    sys.argv[1:] = ['studio']

import lib
from lib import ROOT, N, PROJECT
import take_media as media
from gallery import group, review_warning
from executables import blender_path

PY = sys.executable
BLENDER = blender_path()
PREVIZ = os.path.join(os.path.dirname(HERE), 'BlenderWorker', 'scene_previz.py')
STEPS = ['upload', 'inventory', 'subject', 'depth', 'bodies', 'camera', 'world', 'scene', 'shot', 'look', 'detail', 'survey', 'finish', 'takes', 'measure', 'gallery']
KEYS = list(range(0, N, 6)) + ([N - 2] if (N - 2) % 6 else [])           # frames whose depth is read
SCENE_KEYS = [0, 72, N - 2]                                              # frames whose objects and people are built
BODY_STEP = PROJECT.get('body_step', 2)                                    # the subject is fitted on every such frame
ASTRA = {'model': 'openai/gpt-6.3-astra', 'temperature': 0, 'reasoning': True,
         'system_prompt': 'You are a layout supervisor preparing a 3D previsualisation of a filmed shot. You answer with valid JSON and nothing else.'}
upload_lock = threading.Lock()
log_file = open(f'{ROOT}/run.log', 'a')


def say(*parts):
    line = time.strftime('%H:%M:%S ') + ' '.join(str(p) for p in parts)
    print(line, flush=True)
    log_file.write(line + '\n')
    log_file.flush()


def script(name, *args):
    done = subprocess.run([PY, os.path.join(HERE, name), *map(str, args)], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f'{name}: {done.stderr[-1200:] or done.stdout[-1200:]}')
    return done.stdout


def upload(paths):
    with upload_lock:
        for start in range(0, len(paths), 12):
            script('fal_upload.py', *paths[start:start + 12])
        return json.load(open(f'{ROOT}/raw/uploads.json'))


def url(relative):
    """Where the file is on fal's storage. A file that changed since it was uploaded goes up again."""
    ledger = lib.raw('uploads')
    if not ledger.get(relative, {}).get('verified') or ledger[relative]['sha256'] != media.digest(Path(ROOT, relative)):
        ledger = upload([f'{ROOT}/{relative}'])
    return ledger[relative]['url']


def call(name, model, params):
    out = Path(ROOT, 'raw', name + '.json')
    if not out.exists():
        parameters = Path(ROOT, 'params', name + '.json')
        media.store(parameters, params)
        script('fal_call.py', name, model, parameters)
    record = lib.raw(name)
    if record.get('model_id') != model or record.get('params') != params:
        raise ValueError(f'{name}: these inputs differ from the existing receipt. Give the changed job a new name.')
    if 'result' not in record:
        raise RuntimeError(f'{name}: {str(record.get("error"))[:400]}')
    return record


def result(name, model, params):
    return call(name, model, params)['result']


def fetch(pairs):
    flat = [x for pair in pairs if not os.path.exists(f'{ROOT}/{pair[1]}') for x in pair]
    for start in range(0, len(flat), 24):
        script('fetch.py', *flat[start:start + 24])


def together(function, items, workers=6):
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, items))


def blender(*args):
    done = subprocess.run([BLENDER, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1', '--python', *map(str, args)], capture_output=True, text=True)
    if 'Traceback' in done.stdout or 'Traceback' in done.stderr or done.returncode != 0:
        raise RuntimeError('Blender: ' + (done.stdout + done.stderr)[-800:])
    return done.stdout


def astra_json(name, prompt, images, tokens=9000):
    text = result(name, 'openrouter/router/vision', dict(ASTRA, prompt=prompt, image_urls=images, max_tokens=tokens))['output']
    return json.loads(text[text.index('{'): text.rindex('}') + 1])


def frame(k):
    return f'shot/frames/{k:03d}.jpg'


SHAPE = '''Return JSON only, in this shape:
{
  "objects": [
    {
      "id": "snake_case_unique",%s
      "label": "two to four words a segmentation model understands",
      "kind": "person" | "object" | "vegetation" | "structure",
      "box": [x_min, y_min, x_max, y_max],
      "nearness": 1,
      "moves": true,
      "description": "shape, materials, colours, and what part of it is hidden in this frame"
    }
  ],
  "notes": ["anything a previz artist must know"]
}'''
RULES = '''- "box" is tight around the visible part of the thing, in pixels of the picture it is listed from.
- "nearness" ranks the things from the camera outward: 1 is the nearest.
- One entry per separate physical thing: each piece of furniture, each plant, each wall, counter or doorway, each person who can be told apart (at most 20, nearest first; then one entry for the rest of a group).
- Things a person wears or holds (glasses, a phone, a bag on the shoulder) belong to that person: do not list them.
- Include things that are partly hidden or cut by the frame edge.
- Do not include the floor, the ceiling or the sky in "objects".'''


def first_prompt():
    w, h = lib.W, lib.H
    return f'''This is the first frame of a 6 second shot. The picture is {w} pixels wide and {h} pixels high; x runs right and y runs down from the top left corner.

We are rebuilding this scene in 3D, one object at a time, so it can be filmed again from a different camera position. List every physical thing a 3D rebuild needs.

{SHAPE % (chr(10) + '      "main_subject": false,')}

Rules:
- Exactly one entry has "main_subject": true: the person the shot is about, the one a viewer watches.
{RULES}'''


def later_prompt(k, earlier):
    w, h = lib.W, lib.H
    lists = '\n\n'.join(f'These were listed from Image {n + 1} (boxes are in Image {n + 1}):\n{json.dumps(things)}' for n, (_, things) in enumerate(earlier))
    subject = lib.load_project()['subject_id']
    extra = chr(10) + '      "already_listed": "id from the lists above if this is the same physical thing seen again, otherwise null",'
    return f'''{len(earlier) + 1} frames of one continuous 6 second shot. {', '.join(f'Image {n + 1} is frame {f}' for n, (f, _) in enumerate(earlier))}, and Image {len(earlier) + 1} is frame {k}, of {N}. All pictures are {w} pixels wide and {h} pixels high; x runs right and y runs down from the top left corner.

We are rebuilding this scene in 3D, one object at a time, so it can be filmed again from a different camera position.

{lists}

Now list every physical thing a 3D rebuild needs that is visible in Image {len(earlier) + 1}.

{SHAPE % extra}

Rules:
- The person the shot is about is "{subject}" in the first list: give them that id in "already_listed".
- Be strict with "already_listed" for everything else: use an id only when you can tell it is the same physical thing, judging by its place among its neighbours. When unsure, use null.
{RULES}'''


def step_upload():
    wanted = sorted(set(KEYS) | set(range(0, N, BODY_STEP)) | set(SCENE_KEYS) | {N - 1})
    upload([f'{ROOT}/segment.mp4'] + [f'{ROOT}/{frame(k)}' for k in wanted])


def step_inventory():
    if not os.path.exists(f'{ROOT}/inventory_000.json'):
        data = astra_json('inventory_000', first_prompt(), [url(frame(0))])
        json.dump(data, open(f'{ROOT}/inventory_000.json', 'w'), indent=1)
    people = result('body_000', 'fal-ai/sam-3/3d-body', {'image_url': url(frame(0)), 'include_mhr_params': True, 'include_3d_keypoints': False, 'export_meshes': True})
    fetch([(m['url'], f'assets/body_000_{i}.ply') for i, m in enumerate(people['meshes'])])
    say('   inventory of frame 0:', len(json.load(open(f'{ROOT}/inventory_000.json'))['objects']), 'things;', len(people['meshes']), 'bodies')


def step_subject():
    report = Path(ROOT, 'raw/subject_track.json')
    if report.exists() and all(Path(ROOT, f'shot/masks/{i:03d}.png').is_file() for i in range(N)):
        if len(lib.raw('subject_track')['frames_without_the_subject']) > .1 * N:
            raise RuntimeError('Source tracking lost the subject. Review the mask prompts before continuing.')
        return
    found = json.loads(script('subject.py', 'prompts'))
    result('sam_subject', 'fal-ai/sam-3-1/video-rle', {'video_url': url('segment.mp4'), 'point_prompts': found['point_prompts'], 'return_object_rles': True,
                                                       'max_num_objects': 4, 'apply_mask': False})
    say('   subject', found['subject_id'], script('subject.py', 'masks').strip())


def depth_map(k):
    if not os.path.exists(f'{ROOT}/assets/moge_depth_{k:03d}.npy'):
        cloud = result(f'moge_{k:03d}', 'microsoft/moge-3', {'image_url': url(frame(k)), 'export_glb': False, 'export_ply': True, 'apply_mask': True})
        fetch([(cloud['point_cloud']['url'], f'tmp/moge_{k:03d}.ply')])
        script('moge_depth.py', k, f'{ROOT}/tmp/moge_{k:03d}.ply')
        os.remove(f'{ROOT}/tmp/moge_{k:03d}.ply')


def step_depth():
    def one(k):
        depth_map(k)
        if not os.path.exists(f'{ROOT}/shot/people/{k:03d}.png'):
            record = call(f'sam_people_{k:03d}', 'fal-ai/sam-3-1/image-rle', {'image_url': url(frame(k)), 'prompt': 'person', 'apply_mask': False,
                                                                           'return_multiple_masks': True, 'max_masks': 32})
            if 'result' in record:
                script('people_mask.py', k)
    together(one, KEYS)
    say('   depth maps', len(glob.glob(f'{ROOT}/assets/moge_depth_*.npy')), 'of', len(KEYS))


def step_bodies():
    frames = list(range(0, N, BODY_STEP))
    upload([f'{ROOT}/shot/masks/{f:03d}.png' for f in frames])

    def one(f):
        if os.path.exists(f'{ROOT}/assets/shot_body_{f:03d}.ply'):
            return
        record = call(f'body_shot_{f:03d}', 'fal-ai/sam-3/3d-body', {'image_url': url(frame(f)), 'mask_url': url(f'shot/masks/{f:03d}.png'),
                                                                     'include_mhr_params': True, 'include_3d_keypoints': False, 'export_meshes': True})
        meshes = record.get('result', {}).get('meshes') or []
        if meshes:
            fetch([(meshes[0]['url'], f'assets/shot_body_{f:03d}.ply')])
    together(one, frames)
    fitted = len(glob.glob(f'{ROOT}/assets/shot_body_*.ply'))
    say('   subject fitted on', fitted, 'of', len(frames), 'frames')
    if not os.path.exists(f'{ROOT}/assets/shot_body_000.ply'):
        raise RuntimeError('no body for the subject in frame 0')


def step_camera():
    if not os.path.exists(f'{ROOT}/raw/camera_path.json'):
        script('camera_path.py')
    summary = json.load(open(f'{ROOT}/raw/camera_path.json'))['summary']
    say('   camera turns %.1f degrees and moves %.2f m; matches agreeing per step at least %d; landing %.2f px off' % (
        summary['turns_degrees'], summary['ends_m_from_start'], summary['agree_min'], summary['miss_px_median']))


def step_world():
    if not os.path.exists(f'{ROOT}/world.json'):
        script('world_base.py')
    ground = json.load(open(f'{ROOT}/raw/world_metrics.json'))['ground']
    say('   ground:', ground['method'], '| camera %.2f m above it, pitched %.1f degrees down' % (ground['camera_height_m'], ground['camera_pitch_down_degrees']))


def step_scene():
    earlier = []
    for k in SCENE_KEYS:
        marker = f'{ROOT}/raw/world_metrics_{k:03d}.json'
        if not os.path.exists(f'{ROOT}/inventory_{k:03d}.json'):
            data = astra_json(f'inventory_{k:03d}', later_prompt(k, earlier), [url(frame(f)) for f, _ in earlier] + [url(frame(k))])
            json.dump(data, open(f'{ROOT}/inventory_{k:03d}.json', 'w'), indent=1)
        inventory = json.load(open(f'{ROOT}/inventory_{k:03d}.json'))['objects']
        new = [{'id': o['id'], 'label': o['label'], 'kind': o['kind'], 'box': o['box']} for o in inventory if not o.get('already_listed')]
        if not os.path.exists(marker):
            people = result(f'body_{k:03d}', 'fal-ai/sam-3/3d-body', {'image_url': url(frame(k)), 'include_mhr_params': True, 'include_3d_keypoints': False, 'export_meshes': True})
            fetch([(m['url'], f'assets/body_{k:03d}_{i}.ply') for i, m in enumerate(people['meshes'])])
            script('extend_world.py', 'plan', k)
            wanted = json.load(open(f'{ROOT}/objects_requested_{k:03d}.json'))
            if wanted:
                built = result(f'objects_{k:03d}', 'fal-ai/sam-3/3d-objects', {
                    'image_url': url(frame(k)), 'prompt': None, 'export_textured_glb': False, 'seed': 7,
                    'box_prompts': [{'object_id': w['object_id'], 'x_min': w['box'][0], 'y_min': w['box'][1], 'x_max': w['box'][2], 'y_max': w['box'][3]} for w in wanted]})
                files = built['individual_glbs'] or [built['model_glb']]
                fetch([(g['url'], f'assets/object_{k:03d}_{i:02d}.glb') for i, g in enumerate(files)])
                blender(os.path.join(HERE, 'dump_glbs.py'), '--', f'{ROOT}/tmp/objects_{k:03d}.npz', *[f'{ROOT}/assets/object_{k:03d}_{i:02d}.glb' for i in range(len(files))])
            out = script('extend_world.py', 'place', k)
            say(f'   frame {k}:', out.strip().split('\n')[-1])
        earlier.append((k, new if k else [{'id': o['id'], 'label': o['label'], 'kind': o['kind'], 'box': o['box']} for o in inventory]))
    world = json.load(open(f'{ROOT}/world.json'))
    if world['models'] and not os.path.exists(f'{ROOT}/raw/tidy_world.json'):
        blender(os.path.join(HERE, 'dump_glbs.py'), '--', f'{ROOT}/tmp/world_models.npz', *[m['glb'] for m in world['models']])
        say('   tidy:', script('tidy_world.py').strip().split('\n')[0])


def step_shot():
    if not os.path.exists(f'{ROOT}/shot.json') or not os.path.exists(f'{ROOT}/assets/joints_shot.npy'):
        script('build_shot_job.py')
    say('   ', script('refresh_shot.py').strip())
    metrics = json.load(open(f'{ROOT}/raw/shot_metrics.json'))
    fit = metrics['dancer_against_mask']
    low = metrics['dancer_lowest_point_above_ground_m']
    say('   subject against mask: IoU %.2f, %.0f%% inside; lowest point above ground %.2f to %.2f m' % (fit['iou_median'], 100 * fit['body_inside_mask_median'], low['min'], low['max']))


def step_look():
    if 'look' in lib.load_project():
        return
    prompt = '''Three frames of one shot. A video model will be given a white clay 3D previsualisation of this same scene, filmed from another camera, and must render it as real footage. Write the paragraph that tells it how everything looks.

Return JSON only: {"look": "..."}

Rules for the paragraph:
- At most 110 words, plain sentences, present tense.
- Start with the person the shot is about: build, hair, face, clothes, shoes, anything they hold. Call them "the main person".
- Then the other people, then the objects and furniture, the walls or surroundings, the floor, and the light.
- Colours and materials for everything. No camera words, no story, no names.'''
    data = astra_json('look', prompt, [url(frame(0)), url(frame(72)), url(frame(N - 1))], tokens=3000)
    lib.save_project(look=data['look'])
    say('   look:', data['look'])


def step_detail():
    import accessories
    from wardrobe import layers
    if not Path(ROOT, 'assets/joints_shot.npy').exists():
        step_shot()
    together(depth_map, SCENE_KEYS)
    script('tidy_world.py')
    script('refresh_shot.py')
    say('   ', script('scene_detail.py').strip())
    images = [url(frame(k)) for k in SCENE_KEYS]
    data = astra_json('inventory_accessories', accessories.prompt(lib.W, lib.H, SCENE_KEYS), images, tokens=4500)
    media.store(Path(ROOT, 'raw/accessories.json'), data)
    say('   ', script('attached_props.py').strip())
    source = url('segment.mp4')
    targets = []
    if len(lib.raw('body_000')['result']['metadata']['people']) > 1:
        script('face_motion.py', 'targets', 'original')
        targets.append(Path(ROOT, 'tmp/face_targets_original.npy'))
    say('   ', script('face_track.py', 'source', source, media.digest(Path(ROOT, 'segment.mp4')), *targets).strip().splitlines()[-1])
    say('   ', script('face_motion.py', 'build').strip().splitlines()[-1])
    def garment(args):
        k, image, layer = args
        result(f'wardrobe_{layer}_{k:03d}', 'fal-ai/sam-3-1/image-rle', {
            'image_url': image, 'prompt': layer, 'apply_mask': False, 'return_multiple_masks': True, 'max_masks': 8})
    together(garment, [(k, image, layer) for k, image in zip(SCENE_KEYS, images) for layer in layers(PROJECT['look'])])
    say('   ', script('wardrobe.py').strip())
    say('   ', script('refresh_shot.py', '--detail').strip())
    say('   Source audio:', 'synchronized' if media.extract_audio() else 'no audio stream')


def step_survey():
    say('   ', script('scene_survey.py').strip())


def step_finish():
    say('   ', script('scene_finish.py').strip())


def default_takes():
    job = json.load(open(f'{ROOT}/shot.json'))
    import numpy as np
    original = np.array(next(t for t in job['takes'] if t['name'] == 'original')['path'])
    vertices = np.load(job['animated'][0]['vertices'], mmap_mode='r')
    arms = [original[f][:3, 3] - np.asarray(vertices[f]).mean(axis=0) for f in range(0, N, 12)]
    distance = float(np.median([np.linalg.norm(arm) for arm in arms]))
    last = N - 1
    # A close shot already looks down at the middle of the body, so the high take is set by the
    # angle it ends at, not by how much is added to the original camera's own.
    normal = np.array(job['ground']['normal'])
    already = float(np.median([np.degrees(np.arcsin(arm @ normal / np.linalg.norm(arm))) for arm in arms]))
    far = round(max(1.8 * distance, 1.5), 1)

    def up_to(degrees):
        return round(float(np.clip(degrees - already, 5, 80)), 1)
    # Keep the elevated camera on the speaking side of a turned head. The
    # opposite choice can show nothing but the back of the head for six seconds.
    from face_motion import head_axes
    joints = np.load(Path(ROOT, 'assets/joints_shot.npy'))
    nose, axes, _ = head_axes(joints)
    direction = float(np.median(np.einsum('fi,fi->f', original[:, :3, 0], axes[:, :, 2])))
    sign = -1 if direction < 0 else 1
    ref = 'performance' if lib.raw('face_performance')['active'] else 'frames'
    elevated = 'left' if sign < 0 else 'right'
    high = [[0, 47*sign, up_to(43), far], [last, 68*sign, up_to(49), far]]
    if ref == 'performance':
        # Looking down 45 degrees at a standing speaker and a server bending
        # over a table are not equivalent. Test both the head and the lens on
        # the actual motion, and retain the steepest readable move.
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial.transform import Rotation
        samples = np.arange(0, N, 4)
        t = samples/last
        t = t*t*(3-2*t)
        pose = original[samples]
        pivot = gaussian_filter1d(vertices.mean(axis=1), 6, axis=0, mode='nearest')[samples]
        arm = pose[:,:3,3] - pivot
        arm *= far/np.linalg.norm(arm,axis=1,keepdims=True)
        right = pose[:,:3,0] - np.outer(pose[:,:3,0]@normal, normal)
        right /= np.linalg.norm(right,axis=1,keepdims=True)
        def choose(keys):
            start, stop = keys
            yaw, rise = np.deg2rad([np.interp(t,[0,1],[start[k],stop[k]]) for k in (1,2)])
            back = Rotation.from_rotvec(yaw[:,None]*normal).apply(Rotation.from_rotvec(-rise[:,None]*right).apply(arm))/far
            side = np.cross(normal,back)
            side /= np.linalg.norm(side,axis=1,keepdims=True)
            to_camera = pivot + far*back - nose[samples]
            distance = np.linalg.norm(to_camera,axis=1)
            facing = np.sum(axes[samples,:,2]*to_camera,axis=1)/distance
            depth = np.sum(to_camera*back,axis=1)
            xy = np.column_stack([np.sum(to_camera*axis,axis=1) for axis in (side,np.cross(back,side))])
            margin = (.5*depth[:,None]*np.asarray(job['size'])/job['focalPixels']-abs(xy)).min(axis=1)
            visibility = np.mean((facing > np.cos(np.deg2rad(60))) & (margin > .10))
            return round(float(visibility),2), float(np.mean(back@normal)), float(np.mean(facing))
        options = [high] + [
            [[0, start*sign, up_to(tilt), far], [last, (start+14)*sign, up_to(tilt+3), far]]
            for tilt in (43,40,36,32) for start in (39,25,14)]
        if choose(high)[0] < .86:
            high = max(options,key=choose)
    return [dict(t, detailed=True, references=ref) for t in [
        {'name': 'side_right', 'title': 'Right side', 'keys': [[0, 38, 6, None], [last, 38, 6, None]],
         'camera': 'a right-side view, 38 degrees to the right of the source camera'},
        {'name': 'side_left', 'title': 'Left side', 'keys': [[0, -45, 5, None], [last, -45, 5, None]],
         'camera': 'a left-side view, 45 degrees to the left of the source camera'},
        {'name': 'arc', 'title': 'Camera arc', 'keys': [[0, -25 * sign, 0, None], [132, 65 * sign, 8, None], [last, 65 * sign, 8, None]],
         'camera': f'a smooth 90-degree arc around the main person to the {elevated}, with real background parallax'},
        {'name': 'high', 'title': 'High angle', 'keys': high,
         'camera': f'an elevated tracking view from the {elevated}, looking down from above the head. Keep the visible face, hands and surroundings at exactly the scale shown in the guide'},
    ]]


def take_prompt(take):
    """What HappyWan is told. A take may ask for other references than the usual ones:
    "frames" gives it three frames of the footage and no video, "later" a later part of the
    source clip as Video 2 instead of the very moment the previz shows."""
    references = take.get('references', 'segment')
    camera, look = take['camera'], lib.PROJECT['look']
    if references == 'performance':
        sound = ' Audio 1 is the exact simultaneous soundtrack. Match syllable timing to the voice when the person speaks.' if media.has_sound() else ''
        return (f'Render Video 1 as a single real live-action shot: {camera}. '
                'Video 1 is the ONLY source of viewpoint, lens, crop, framing, body pose and spatial layout. '
                'Replace its 3D guide with a photographic rendering. Preserve exactly its head size, head orientation, '
                'hands, gestures, contact with held objects, feet, background perspective and motion at every frame. '
                'Never cut, zoom or switch to a reference camera. Video 2 is a tightly cropped synchronized face study, '
                'not a shot or a camera. Transfer that same identity, expression and facial motion at the same instant into '
                'the pose of Video 1. Follow each lip opening and closure, smile, blink, brow movement and gaze change, '
                'including moments when the mouth is still. Never rotate the head to reveal an occluded face.' + sound +
                ' Use the still images only for identity, clothing, materials and light, never for composition. ' + look +
                ' Keep the same objects throughout. Natural motion, real skin, no extra people, no text, no split screen, no clay.')
    if take.get('match_view') and references == 'segment':
        return ('Replace the white materials of Video 1 with real people, clothing, surfaces and light. '
                'Film every frame through Video 1’s lens: ' + camera + '. '
                'The photograph is the target view at the middle of the shot. Maintain its perspective and scale as '
                'the camera moves. Preserve the horizon, foreground, background parallax, body poses, footing, '
                'occlusion and composition of Video 1. Video 2 shows the same instant from a DIFFERENT camera: use '
                'it only to identify people, fabrics, light and gestures. Never restore the scenery or viewing angle '
                'from Video 2. Keep the full camera move, no cuts, no new zoom, no text and no clay. ' + look)
    if take.get('splats'):
        opening = ('Video 1 is a 3D guide filmed from a new camera position: ' + camera + '. '
                   'Keep the mannequins’ poses and the parallax of any photographic scenery. '
                   'Complete the untextured areas as one seamless live-action shot. ')
        things = 'Match the materials and light of each object to %s, without changing the guide camera. '
    elif take.get('paint'):
        opening = ('Video 1 is a 3D previsualisation of a real place and moment, filmed from a new camera position: ' + camera + '. '
                   'Smooth mannequins stand in for people and plain models for everything else, each roughly painted in the colours of the real thing. Render Video 1 as real photographic footage. ')
        things = 'Every plain object in Video 1 is one of the real things seen in %s: give it that thing\'s real appearance, the same from whatever side the camera sees it. '
    else:
        opening = ('Video 1 is a white clay 3D previsualisation of a real place and moment, filmed from a new camera position: ' + camera + '. '
                   'Smooth white mannequins stand in for people and plain white models for everything else. Render Video 1 as real photographic footage. ')
        things = 'Every white object in Video 1 is one of the real things seen in %s: give it that thing\'s real appearance, the same from whatever side the camera sees it. '
    keep = 'Keep exactly what Video 1 gives, frame for frame: the camera path and framing, where every person and object stands, and every pose and movement of the main person\'s body, arms, legs and head. '
    if references == 'frames':
        opening = opening.replace('the camera of Video 2', 'the camera that took the images')
        source = 'The images are frames of real footage of the same place and the same moment, filmed from another position. Take all appearance from them: ' + look + ' '
        things %= 'the images'
    elif references == 'later':
        opening = opening.replace('the camera of Video 2', 'the camera that took the images')
        source = ('Video 2 is real footage of the same place and the same person a few seconds later, filmed from another position, and the images are frames of the moment Video 1 shows. '
                  'Take all appearance from them, and neither camera nor movement: ') + look + ' '
        things %= 'Video 2'
    else:
        source = 'Video 2 is the real footage of the same place and the same moment, filmed from another position, and the images are frames of it. Take all appearance from them: ' + look + ' '
        things %= 'Video 2'
    return (opening + keep + source + things +
            'Do not add people, furniture, walls or plants that Video 1 does not show. '
            'The grey lines ruled on the floor of Video 1 are only a guide to its perspective: the real floor has no such lines. '
            'Where Video 1 shows empty floor, show the real floor; where it shows empty dark background, continue the real surroundings. '
            'Photorealistic, natural skin, cloth and hair, natural motion blur. No mannequins, no clay, no white figures, no text.')


def paint_scene():
    """Colours for a painted previz: every vertex takes the colour the footage shows on it."""
    world = json.load(open(f'{ROOT}/world.json'))
    if 'colour' in world['ground'] and os.path.exists(f'{ROOT}/assets/colours/dancer.npy'):
        return
    depth_map(0)
    job = json.loads(Path(ROOT, 'shot.json').read_text())
    detailed, finished = job.get('detailed'), job.get('set_detail')
    script('colour_scene.py')
    script('refresh_shot.py', *(['--detail'] if detailed else []))
    if finished:
        step_finish()


def later_reference():
    """Six seconds of the source clip after the segment, as footage of the look that is not the moment itself."""
    out = f'{ROOT}/reference_later.mp4'
    if not os.path.exists(out):
        w, h = lib.W, lib.H
        rate = PROJECT['framesPerSecond']
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(PROJECT['start_seconds'] + N / rate + 0.5), '-i', PROJECT['source'], '-t', str(N / rate),
                        '-vf', f'fps={rate},scale={w}:{h}', '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p', '-an', out], check=True)
    return 'reference_later.mp4'


def active_takes():
    chosen = [t for t in PROJECT['takes'] if not group(t)]
    names = set()
    for t in chosen:
        name = t['name']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in names or name == 'original':
            raise ValueError(f'Invalid or duplicate take name: {name}')
        names.add(name)
    if not chosen:
        raise ValueError('No active takes')
    return chosen


def preview(take, scene, renderer=None):
    name = take['name']
    path = Path(ROOT, 'takes', name + '.json')
    stamp = path.with_suffix('.done')
    clip = media.SHOT / f'previz-{name}.mp4'
    if media.preview_record(scene, take):
        return
    key = media.take_digest(scene, take)
    if Path(ROOT, f'raw/retake_{name}.json').exists() or Path(ROOT, f'raw/retake_{name}.json.pending').exists():
        raise ValueError(f'{name}: this take already has a paid render with different or unversioned geometry. Archive it and choose a new name.')
    say('   previz', name, script('add_take.py', name, json.dumps(take['keys']), *(['paint'] if take.get('paint') else [])).strip())
    source = take.get('previz_of')
    record = {'key': key, 'job': media.digest(path)}
    if take.get('splats'):
        if source or take.get('paint') or renderer is not None:
            raise ValueError('Splat previews require a local, unpainted Blender camera job.')
        import splat_guide
        # A previously reviewed clay pass with this exact camera can supply the base.
        base = next((media.SHOT / f"previz-{t['name']}.mp4" for t in PROJECT.get('takes', [])
                     if t['name'] != name and not group(t) and not t.get('paint') and not t.get('splats')
                     and t['keys'] == take['keys'] and media.preview_record(scene, t)), None)
        record['splat_coverage'] = splat_guide.render(media, path, base, lambda job: blender(PREVIZ, '--', job))
    elif source:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', source) or source == name:
            raise ValueError(f'{name}: invalid previz source')
        other = media.SHOT / f'previz-{source}.mp4'
        saved = json.loads(Path(ROOT, f'takes/{source}.done').read_text())
        if saved['key'] != key or saved['sha256'] != media.digest(other):
            raise ValueError(f'{name}: borrowed previz has different geometry or camera keys')
        shutil.copyfile(other, clip)
    elif renderer is not None:
        renderer(path)
    else:
        blender(PREVIZ, '--', path)
    from measure_classes import video_info
    size, count, fps = video_info(clip)
    if size != (lib.W, lib.H) or count != N or abs(fps - PROJECT['framesPerSecond']) > .001:
        raise ValueError(f'{name}: incomplete or mistimed Blender render')
    media.store(stamp, dict(record, sha256=media.digest(clip)))


def step_takes():
    if 'takes' not in lib.load_project():
        lib.save_project(takes=default_takes())
    chosen = active_takes()
    if any(t.get('paint') for t in chosen):
        paint_scene()
    if any(t.get('detailed') for t in chosen) and not json.loads(Path(ROOT, 'shot.json').read_text()).get('detailed'):
        raise ValueError('Run the detail stage before rendering detailed takes.')
    scene = media.shot_digest(PREVIZ)
    renders = []
    backend = os.environ.get('RETAKE_CYCLES','local')
    renderer = None
    if backend == 'fal':
        def renderer(path):
            subprocess.run([PY, '-u', str(Path(HERE,'fal_cycles.py')), str(path)],
                           check=True, timeout=1200)
    elif backend != 'local':
        raise ValueError('RETAKE_CYCLES must be local or fal.')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for take in chosen:
            for job in renders:
                if job.done():
                    job.result()
            preview(take, scene, renderer)
            renders.append(pool.submit(render_take, take))
        media.export_scene(chosen, scene, blender, PREVIZ)
        for job in renders:
            job.result()


HAPPYWAN = 'alibaba/happy-wan/prime/edit-video'


def edit_plan(take, camera):
    """Describe local inputs without uploading, creating a reference still or submitting a job."""
    name = take['name']
    references = take.get('references', 'segment')
    if PROJECT.get('registered_stage') and references != 'segment':
        raise ValueError('This registered stage only accepts the pinned source segment.')
    if references not in ('segment', 'frames', 'later', 'performance'):
        raise ValueError(f'{name}: unsupported reference mode {references}')
    prompt = take_prompt(take)
    set_lock = camera.get('set_detail', {}).get('lock')
    if set_lock:
        prompt += ' ' + set_lock + ' Preserve occlusion, contact shadows and parallax. No camera-facing replacements.'
    if take.get('match_view'):
        stills = []
        if references != 'segment':
            prompt = ('Image 1 shows the intended live-action appearance at the midpoint of Video 1. '
                      'Hold this exact subject scale and viewpoint, not the framing of any other reference. ' + prompt)
    else:
        stills = [frame(k) for k in (0, N//2, N-1)]
    params = {'video_url': f'shot/previz-{name}.mp4', 'reference_image_urls': stills,
              'prompt': prompt, 'resolution': '720p', 'audio': False}
    if references == 'performance':
        if not lib.raw('face_performance')['active']:
            raise ValueError(f'{name}: no reliable face track; use the frames reference mode')
        params['reference_video_urls'] = ['shot/face.mp4']
        if media.has_sound():
            params['reference_audio_urls'] = ['shot/source_audio.wav']
    elif references != 'frames':
        params['reference_video_urls'] = ['reference_later.mp4' if references == 'later' else 'segment.mp4']
    return params


def render_take(take, *, reviewed_guide=None):
    name = take['name']
    references = take.get('references', 'segment')
    camera = json.loads(Path(ROOT, f'takes/{name}.json').read_text())
    params = edit_plan(take, camera)
    if take.get('match_view'):
        from view_reference import target
        params['reference_image_urls'] = [target(take, camera)]
    else:
        params['reference_image_urls'] = [url(path) for path in params['reference_image_urls']]
    guide = params['video_url']
    if reviewed_guide and media.digest(media.ROOT / guide) != reviewed_guide:
        raise ValueError('The reviewed guide changed during reference preparation.')
    params['video_url'] = url(guide)
    if reviewed_guide and lib.raw('uploads')[guide]['sha256'] != reviewed_guide:
        raise ValueError('The guide upload does not match the reviewed movie.')
    if references == 'later':
        later_reference()
    for field in ('reference_video_urls', 'reference_audio_urls'):
        if field in params:
            params[field] = [url(path) for path in params[field]]
    video = result(f'retake_{name}', HAPPYWAN, params)['video']
    raw = f'assets/happywan_{name}.mp4'
    fetch([(video['url'], raw)])
    silent = Path(ROOT, raw)
    if references == 'performance':
        from measure_classes import video_info
        from take_clock import conform
        size, count, rate = video_info(silent)
        if 0 <= N - count <= 4 and abs(rate - PROJECT['framesPerSecond']) < .001:
            script('face_motion.py', 'targets', name)
            targets = Path(ROOT, f'tmp/face_targets_{name}.npy')
            native = Path(ROOT, f'raw/landmarks_{name}.native.npz')
            script('face_track.py', name + '.native', video['url'], media.digest(silent), targets)
            corrected = conform(name, silent, native, size, count, rate)
            if corrected != silent:
                uploaded = url(str(corrected.relative_to(ROOT)))
                say('   corrected source clock:', name, count, '→', N)
                if size == (lib.W,lib.H):
                    script('face_track.py', name+'.timed', uploaded, media.digest(corrected), targets)
                    native = Path(ROOT, f'raw/landmarks_{name}.timed.npz')
            silent = corrected
            if size == (lib.W,lib.H):
                from speech_detail import recover
                silent = recover(name, corrected, native, targets, url, script)
                if silent != corrected:
                    say('   restored speaker movement:', silent.name)
    media.assemble(name, silent, media.has_sound())
    say('   rendered', name)


def step_measure(selected=None, *, compare=True):
    def one(take):
        name = take['name']
        out = media.SHOT / f'retake_{name}.mp4'
        measurement = media.measurement_id(name)
        movie, video_url = media.measured_video(name)
        frames = json.loads(script('measure_classes.py', 'frames', name, out))
        upload([f'{ROOT}/tmp/check_{measurement}_{f:03d}.jpg' for f in frames])
        def check(f):
            result(f'check_{measurement}_person_{f:03d}', 'fal-ai/sam-3-1/image-rle', {
                'image_url': url(f'tmp/check_{measurement}_{f:03d}.jpg'), 'prompt': 'person', 'apply_mask': False,
                'return_multiple_masks': True, 'max_masks': 32})
        together(check, frames, workers=3)
        points = json.loads(script('measure_retake.py', 'prompts', name, out))['point_prompts']
        tracker = '-'
        if points:
            result(f'sam_retake_{measurement}', 'fal-ai/sam-3-1/video-rle', {'video_url': video_url, 'point_prompts': points,
                   'return_object_rles': True, 'max_num_objects': 4, 'apply_mask': False})
            tracker = f'{ROOT}/raw/sam_retake_{measurement}.json'
        script('measure_retake.py', 'score', name, out, tracker)
        script('measure_classes.py', 'score', name, out)
        body = lib.raw('measure_' + name)
        if take.get('references') == 'performance':
            script('face_motion.py', 'targets', name)
            script('face_track.py', name, video_url, media.digest(movie), Path(ROOT, f'tmp/face_targets_{name}.npy'))
            say('   ', name, 'face:', script('face_motion.py', 'score', name).strip())
        audit = json.loads(script('camera_audit.py', name))
        if audit['warning']:
            say('   ', name, 'requires review:', audit['warning'])
        def show(key):
            return 'not measured' if body[key] is None else f'{body[key]:.2f}'
        say('   ', name, 'closer to:', body['person_is_closer_to'] or 'inconclusive',
            'previz:', show('found_person_against_previz_iou_median'), 'source:', show('found_person_against_original_iou_median'),
            'tracker:', body['tracker_status'])
    chosen = active_takes()
    together(one, chosen if selected is None else selected, workers=3)
    if compare:
        compare_takes(chosen)


def compare_takes(chosen):
    measured = [t['name'] for t in chosen if Path(ROOT, f'raw/measure_{t["name"]}.json').is_file()
                and not review_warning(Path(ROOT), t['name'])]
    if len(measured) >= 2:
        script('measure_consistency.py', *measured)


def step_gallery():
    say('   ', script('grid.py').strip())
    say('   ', script('gallery.py').strip())


def open_studio():
    """Export a camera-ready scene without submitting a single HappyWan request."""
    if not lib.load_project().get('takes'):
        lib.save_project(title=Path(PROJECT['source']).stem, takes=default_takes())
    chosen = active_takes()
    scene = media.shot_digest(PREVIZ)
    for take in chosen:
        name = take['name']
        path = Path(ROOT, f'takes/{name}.json')
        stamp = path.with_suffix('.done')
        if path.is_file() and stamp.is_file() and stamp.stat().st_size:
            saved = json.loads(stamp.read_text())
            if saved.get('key') == media.take_digest(scene,take) and saved.get('job') == media.digest(path):
                continue
        if any(Path(ROOT, f'raw/retake_{name}.json{ext}').exists() for ext in ('','.pending')):
            raise ValueError(f'{name}: the existing paid take belongs to another scene or camera. Choose a new name.')
        script('add_take.py', name, json.dumps(take['keys']), *(['paint'] if take.get('paint') else []))
    media.export_scene(chosen, scene, blender, PREVIZ)
    viewport = Path(PREVIZ).with_name('viewport.py')
    blend = media.SHOT / 'scene.blend'
    if viewport.is_file() and any(not path.exists() or path.stat().st_mtime_ns < max(blend.stat().st_mtime_ns, viewport.stat().st_mtime_ns)
                                  for path in (media.SHOT / 'viewport.bin', media.SHOT / 'viewport.json')):
        subprocess.run([BLENDER, '--factory-startup', '--disable-autoexec', '-b', str(blend), '--python-exit-code', '1',
                        '--python', str(viewport)], check=True)
    step_gallery()
    print('OUTPUT project.json', flush=True)


def run_steps(first, last, *, checkpoint=None):
    """Run an inclusive range. The caller holds raw/run.lock and verifies the cut."""
    if first not in STEPS or last not in STEPS or STEPS.index(last) < STEPS.index(first):
        raise ValueError('Expected stages in order: ' + ', '.join(STEPS))
    if PROJECT.get('registered_stage') and STEPS.index(first) < STEPS.index('survey'):
        raise ValueError('Start at survey for an imported stage. Use a new project to reconstruct geometry.')
    for name in STEPS[STEPS.index(first):STEPS.index(last)+1]:
        say('STEP', name)
        started = time.time()
        try:
            globals()[f'step_{name}']()
        except Exception as problem:
            say('STOPPED at', name, '-', str(problem)[-1200:])
            raise
        if checkpoint:
            checkpoint(name)
        say('STEP', name, 'done in %.0f s' % (time.time() - started))


def main():
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(__doc__)
    target = sys.argv[1]
    first = sys.argv[2] if len(sys.argv) > 2 else ('survey' if PROJECT.get('registered_stage') else STEPS[0])
    with open(f'{ROOT}/raw/run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        media.verify_source()
        run_steps(first, 'finish' if target == 'studio' else target)
        if target == 'studio':
            say('STEP', 'studio')
            open_studio()
        say('RUN finished')


if __name__ == '__main__':
    main()
