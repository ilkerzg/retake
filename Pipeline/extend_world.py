"""Adds to the scene what a later key frame shows and frame 0 did not.

usage: extend_world.py plan <frame>     decides which objects to build from this frame
       extend_world.py place <frame>    places them, and this frame's people, in the scene

plan  projects every object the scene already has through this frame's solved camera and compares
      it with the box Astra drew for the same thing in this frame. Requests missing stationary
      objects and better views when a previous fit covers too little or falls outside the box.
place uses this frame's own depth map, corrected against the people in the frame, and carries
      everything into the scene with this frame's camera. An improved view can replace a
      previous fit, but a smaller part inside a larger object's bounds is not a duplicate.
"""
import json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
from lib import W, H
from scene_detail import clipped_box, identity, sam_vertices, source_id, static_object

ROOT = os.environ['RETAKE_PROJECT']
mode, k = sys.argv[1], int(sys.argv[2])
world = json.load(open(f'{ROOT}/world.json'))
world['models'] = [m for m in world['models'] if m.get('frame', 0) != k]
world['meshes'] = [m for m in world['meshes'] if m.get('frame', 0) != k]
focal, metres = world['focalPixels'], world['metresPerMogeMetre']
path = json.load(open(f'{ROOT}/raw/camera_path.json'))
index = path['keys'].index(k)
camera = np.array(path['camera_to_scene'][index], dtype=float)
camera[:3, 3] *= metres
to_camera_k = np.linalg.inv(camera)
inventory = []
for item in json.load(open(f'{ROOT}/inventory_{k:03d}.json'))['objects']:
    box = clipped_box(item.get('box'), W, H)
    if box:
        inventory.append(dict(item, box=box))
things = {item['id']: item for item in inventory}
request_file = f'{ROOT}/objects_requested_{k:03d}.json'


def pixels(points):
    z = -points[:, 2]
    ok = z > 0.05
    return np.stack([focal * points[ok, 0] / z[ok] + W / 2, -focal * points[ok, 1] / z[ok] + H / 2], axis=1), z[ok]


def splat(points):
    uv, z = pixels(points)
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    image = np.full((H, W), np.inf)
    np.minimum.at(image, (v[inside], u[inside]), z[inside])
    image[~np.isfinite(image)] = np.nan
    return image


def box_of(points):
    """The box a set of camera-space points covers in the frame, or None when it is out of view."""
    uv, _ = pixels(points)
    if len(uv) == 0:
        return None
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if inside.sum() < 4:
        return None
    uv = uv[inside]
    return [float(np.percentile(uv[:, 0], 1)), float(np.percentile(uv[:, 1], 1)), float(np.percentile(uv[:, 0], 99)), float(np.percentile(uv[:, 1], 99))]


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = area(a) + area(b) - w * h
    return w * h / union if union > 0 else 0.0


def vertices(frame, index, glb):
    dump = f'{ROOT}/tmp/objects_{frame:03d}.npz'
    if os.path.exists(dump):
        with np.load(dump) as shapes:
            if f'v_{index}' in shapes.files:
                return shapes[f'v_{index}']
    return sam_vertices(glb)


def scene_points(model):
    """The GLB filename records the output slot, even for skipped SAM prompts."""
    glb = model['glb']
    i = int(os.path.splitext(glb)[0].rsplit('_', 1)[1])
    shape = vertices(model.get('frame', 0), i, glb)
    m = np.array(model['matrix'])
    return shape[::max(1, len(shape) // 5000)] @ m[:3, :3].T + m[:3, 3]


def projected_box(model):
    if not os.path.isfile(model['glb']):
        return None
    return box_of(scene_points(model) @ to_camera_k[:3, :3].T + to_camera_k[:3, 3])


# --- plan --------------------------------------------------------------------------------------
if mode == 'plan':
    # An interrupted run may already have paid for this exact ordered batch.
    if os.path.exists(request_file) and os.path.exists(f'{ROOT}/raw/objects_{k:03d}.json'):
        print('Resuming saved object requests for frame', k)
        sys.exit()
    by_name = {source_id(m): m for m in world['models'] if 'left_out' not in m}
    again, wanted, asked = [], [], set()
    for thing in inventory:
        name, box = identity(thing), thing['box']
        if not static_object(thing) or name in asked:
            continue
        # Small static details are not accessories. Reject slivers and boxes too small to fit.
        if min(box[2] - box[0], box[3] - box[1]) < 8 or area(box) < 800:
            continue
        reason = 'new'
        if name in by_name:
            seen = projected_box(by_name[name])
            again.append({'name': name, 'iou': box_iou(seen, box) if seen else 0.0, 'astra_box': box, 'scene_box': seen})
            if seen and area(box) <= 1.6 * area(seen) and box_iou(seen, box) >= 0.2:
                continue
            reason = f'more of {name}'
        asked.add(name)
        wanted.append({'object_id': len(wanted), 'id': thing['id'], 'inventory_id': name,
                       'label': thing['label'], 'box': box, 'reason': reason})
    values = [a['iou'] for a in again]
    median, mean = (float(np.median(values)), float(np.mean(values))) if values else (None, None)
    json.dump(wanted, open(request_file, 'w'), indent=1)
    json.dump({'frame': k, 'things': len(again), 'median': median, 'mean': mean, 'by_thing': again},
              open(f'{ROOT}/raw/seen_again_{k:03d}.json', 'w'), indent=1)
    print('seen again, scene against Astra:', len(again), 'things, box IoU median', median, 'mean', mean)
    for a in again:
        print('   %-32s %.2f' % (a['name'], a['iou']))
    for w in wanted:
        print('request', w['id'], w['box'], '-', w['reason'])
    sys.exit()

# --- place: this frame's depth, corrected against its people -----------------------------------
depth = np.load(f'{ROOT}/assets/moge_depth_{k:03d}.npy').astype(np.float64) * (focal / path['focal_by_frame'][index]) / path['depth_scale'][index] * metres
have = np.isfinite(depth) & (depth > 0)
# Inside the segment the dancer's own mask says which body is his. After it, Astra does: the body
# whose nose lies in the box Astra gave the dancer. Pixels of people are kept out of the depth an
# object is measured at.
dancer_path, people_path = f'{ROOT}/shot/masks/{k:03d}.png', f'{ROOT}/shot/people/{k:03d}.png'
dancer = cv2.imread(dancer_path, cv2.IMREAD_GRAYSCALE) > 0 if os.path.exists(dancer_path) else None
dancer_box = next((o['box'] for o in inventory if o['kind'] == 'person' and lib.SUBJECT in (o.get('already_listed'), o['id'])), None)
occupied = cv2.imread(people_path, cv2.IMREAD_GRAYSCALE) > 0 if os.path.exists(people_path) else np.zeros((H, W), bool)
if dancer is not None:
    occupied |= dancer
dancer_wide = cv2.dilate(occupied.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
metrics = {'frame': k}
record = lib.raw(f'body_{k:03d}')['result']['metadata']
names, people = record['keypoint_names'], record['people']
bodies = []
for i, person in enumerate(people):
    body_points = lib.read_ply(f'{ROOT}/assets/body_{k:03d}_{i}.ply')[0].astype(np.float64)
    shift = (focal / person['focal_length'] - 1) * float(np.median(body_points[:, 2]))
    body_points[:, 2] += shift
    drawn = splat(body_points)
    covered = np.isfinite(drawn)
    both = covered & have
    nose = np.array(person['keypoints_3d'][names.index('nose')]) + np.array(person['pred_cam_t'])
    nose_px = [float(person['focal_length'] * nose[0] / nose[2] + W / 2), float(person['focal_length'] * nose[1] / nose[2] + H / 2)]
    if dancer is not None:
        is_dancer = bool(covered.sum() and (covered & dancer).sum() / covered.sum() > 0.5)
    else:
        is_dancer = bool(dancer_box and dancer_box[0] <= nose_px[0] <= dancer_box[2] and dancer_box[1] <= nose_px[1] <= dancer_box[3])
    bodies.append({'vertices': body_points, 'shift': shift, 'covered': covered, 'is_dancer': is_dancer, 'nose_px': nose_px,
                   'anchor': (float(np.median(depth[both])), float(np.median(drawn[both] / depth[both]))) if both.sum() >= 150 else None})

if dancer is None:
    # Others can stand inside the dancer's box, behind him: he is the one who covers the most.
    inside = [b for b in bodies if b['is_dancer']]
    for b in inside:
        b['is_dancer'] = b is max(inside, key=lambda body: body['covered'].sum())

# The depth map was brought to the scene's scale step by step along the camera chain, which is
# dominated by nearby points and drifts. Two independent rulers correct it: near the camera, the
# people in the frame, whose distance the body model gives (the dancer's is confirmed by his feet
# staying on the ground); far away, the points matched directly with frame 0. In between, the
# factor follows depth; outside, it stays what it was at the end.
calibration = {}
direct = next((c for c in path['long_closure'] if c['from'] == 0 and c['to'] == k and c['agree'] >= 80), None)
far_depth, far_factor = None, 1.0
if direct:
    far_depth = direct['matched_depth_m'][1] * metres
    far_factor = direct['depth_scale_chain'] / direct['depth_scale_direct']
    calibration.update({'far_depth_m': far_depth, 'far_factor': far_factor, 'far_points': direct['agree']})
anchors = [b['anchor'] for b in bodies if b['anchor'] and b['anchor'][0] < 12]
if len(anchors) >= 3:
    near_depth = float(np.median([a[0] for a in anchors]))
    near_factor = float(np.median([a[1] for a in anchors]))
    calibration.update({'people_used': len(anchors), 'near_depth_m': near_depth, 'near_factor': near_factor,
                        'near_factor_by_person': [round(a[1], 3) for a in anchors]})
    if far_depth and far_depth > 1.5 * near_depth:
        factor = np.exp(np.interp(np.log(np.where(have, depth, near_depth)), [np.log(near_depth), np.log(far_depth)], [np.log(near_factor), np.log(far_factor)]))
    else:
        factor = near_factor
    depth = depth * factor
    for b in bodies:
        if b['anchor']:
            b['after'] = b['anchor'][1] / float(np.exp(np.interp(np.log(b['anchor'][0]), [np.log(near_depth), np.log(far_depth or near_depth * 2)], [np.log(near_factor), np.log(far_factor)])))
    calibration['people_body_over_depth_map_after'] = [round(b['after'], 3) for b in bodies if 'after' in b]
else:
    # Too few people here to measure the factor. The camera chain drifts slowly, so the key frames
    # on either side, where people did measure it, give it.
    measured = {}
    for other in path['keys']:
        other_path = f'{ROOT}/raw/world_metrics_{other:03d}.json'
        if other != k and os.path.exists(other_path):
            factor = json.load(open(other_path)).get('depth_correction', {}).get('near_factor')
            if factor and 'borrowed_from' not in json.load(open(other_path))['depth_correction']:
                measured[other] = factor
    sides = [max((o for o in measured if o < k), default=None), min((o for o in measured if o > k), default=None)]
    sides = [o for o in sides if o is not None and abs(o - k) <= 60]
    if sides:
        near_factor = float(np.mean([measured[o] for o in sides]))
        calibration.update({'near_factor': near_factor, 'borrowed_from': sides})
        depth = depth * near_factor
metrics['depth_correction'] = calibration

# --- New objects -------------------------------------------------------------------------------
axes = lib.AXES
requested = json.load(open(request_file))
meta = lib.raw(f'objects_{k:03d}')['result']['metadata'] if requested else []
by_id = {r['object_id']: r for r in requested}
matches = [by_id[m.get('object_index', i)] for i, m in enumerate(meta)]
layout, layout_how = lib.layout_focal([m['translation'][0] for m in meta], [r['box'] for r in matches],
                                      lib.LAYOUT_FOCAL_OVER_MOGE * path['focal_by_frame'][index])
metrics['object_layout_focal_px'] = {'value': layout, 'how': layout_how}
lateral = layout / focal                       # keeps every object where it is in the picture


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]).T


def align(points, target):
    """Correct modest image-plane SAM layout errors, not a wrong size or a different object."""
    uv, z = pixels(points)
    if len(uv) < 4:
        return None
    low, high = np.percentile(uv, [1, 99], axis=0)
    size = np.array(target[2:]) - target[:2]
    if np.any(high - low < 0.35 * size):
        return None
    # A cropped side is not a measured edge. Match only the opposite edge there.
    delta = (np.array(target[:2]) + target[2:] - low - high) * 0.5
    for axis, limit in enumerate((W, H)):
        if target[axis] <= 1:
            delta[axis] = target[axis + 2] - high[axis] if target[axis + 2] < limit - 1 else 0
        elif target[axis + 2] >= limit - 1:
            delta[axis] = target[axis] - low[axis]
    if np.any(np.abs(delta) > np.maximum(0.10 * np.array([W, H]), 0.25 * size)):
        return None
    return np.array([delta[0], -delta[1], 0]) * np.median(z) / focal


to_camera = np.diag([-lateral, lateral, -1.0])
report = []
for i, (m, request) in enumerate(zip(meta, matches)):
    item = things.get(request['id'])
    entry = {'name': request['id'], 'reason': request['reason'], 'output_slot': i}
    report.append(entry)
    if not item or not static_object(item):
        entry['left_out'] = 'no valid stationary inventory item'
        continue
    name, box = identity(item), item['box']
    glb = f'{ROOT}/assets/object_{k:03d}_{i:02d}.glb'
    shape = vertices(k, i, glb)
    linear = to_camera @ rotation(m['rotation'][0]) @ np.diag(m['scale'][0]) @ axes
    offset = to_camera @ np.array(m['translation'][0])
    points = shape[::max(1, len(shape) // 20000)] @ linear.T + offset
    landed = box_of(points)
    score = box_iou(landed, box) if landed else 0.0
    if score < 0.55:
        shift = align(points, box)
        if shift is not None:
            candidate = box_of(points + shift)
            if candidate and box_iou(candidate, box) > score + 0.1:
                entry['box_iou_before_alignment'] = score
                points += shift
                offset += shift
                score = box_iou(candidate, box)
    entry['box_iou_with_request'] = score
    if score < 0.25:
        entry['left_out'] = 'landed away from the box it was requested with'
        continue
    x0, y0, x1, y1 = box
    roi = np.s_[y0:y1, x0:x1]
    drawn = splat(points)[roi]
    seen = np.isfinite(drawn) & have[roi] & ~dancer_wide[roi]
    entry['pixels'] = int(seen.sum())
    if entry['pixels'] < min(200, max(40, area(box) * 0.04)):
        entry['left_out'] = 'too little of it has depth'
        continue
    ratio = depth[roi][seen] / drawn[seen]
    low, scale, high = np.percentile(ratio, [25, 50, 75])
    entry.update({'metres_per_unit': float(scale), 'depth_m': float(-scale * offset[2]),
                  'depth_disagreement_middle_half_percent': float(100 * (high - low) / scale)})
    if high - low > 0.5 * scale:
        entry['left_out'] = 'ambiguous depth across the visible object'
        continue
    in_camera = np.eye(4)
    in_camera[:3, :3], in_camera[:3, 3] = scale * linear, scale * offset
    placed = (points * scale) @ camera[:3, :3].T + camera[:3, 3]
    bounds = np.array([placed.min(axis=0), placed.max(axis=0)])
    # Identity comes from the inventory, not mere containment (a frame fits inside a window).
    # For unlinked repeats require agreement in category, screen position AND 3-D extent.
    replace = []
    for other in world['models']:
        if source_id(other) == name:
            old_box = projected_box(other) if 'left_out' not in other else None
            if old_box and score < box_iou(old_box, box) + 0.12:
                entry['left_out'] = f"no better fit than {other['name']}"
                break
            replace.append(other)
        elif other.get('label') == item['label'] and 'left_out' not in other:
            a, b = np.asarray(other['bounds'])
            overlap = np.maximum(0, np.minimum(bounds[1], b) - np.maximum(bounds[0], a))
            if np.all(overlap > 0.65 * np.maximum(bounds[1] - bounds[0], b - a)):
                old_box = projected_box(other)
                if old_box and box_iou(old_box, box) > 0.65:
                    entry['left_out'] = f"same object as {other['name']}"
                    break
    if 'left_out' in entry:
        continue
    for other in replace:
        world['models'].remove(other)
        entry.setdefault('replaces', []).append(other['name'])
    world['models'].append({'name': f'{name}_f{k}', 'inventory_id': name, 'label': item['label'], 'glb': glb,
                            'matrix': (camera @ in_camera).tolist(), 'frame': k, 'bounds': bounds.tolist()})
metrics['objects'] = report

# --- New people --------------------------------------------------------------------------------
listed_people = [o for o in inventory if o['kind'] == 'person']
people_report = []
for i, body in enumerate(bodies):
    entry = {'person': i, 'depth_m': float(np.median(-body['vertices'][:, 2])), 'pixels': int(body['covered'].sum())}
    people_report.append(entry)
    if body['covered'].sum() == 0:
        entry['left_out'] = 'out of view'
        continue
    if body['is_dancer']:
        entry['left_out'] = 'the dancer'
        continue
    # Which of Astra's people this is: the smallest of its boxes that holds the body's nose.
    x, y = body['nose_px']
    holding = [o for o in listed_people if o['box'][0] - 8 <= x <= o['box'][2] + 8 and o['box'][1] - 8 <= y <= o['box'][3] + 8]
    astra = min(holding, key=lambda o: area(o['box']), default=None)
    entry['astra'] = {'id': astra['id'], 'already_listed': astra.get('already_listed')} if astra else None
    centre = camera[:3, :3] @ np.median(body['vertices'], axis=0) + camera[:3, 3]
    gap, same = min(((float(np.linalg.norm(centre - np.array(other['centre']))), other['name']) for other in world['meshes']), default=(np.inf, None))
    entry['nearest_existing_m'] = {'distance': gap if same else None, 'name': same}
    seen_before = bool(astra and astra.get('already_listed'))
    if astra and (identity(astra) == lib.SUBJECT or any(identity(astra) == m.get('inventory_id') for m in world['meshes'])):
        entry['left_out'] = 'person already represented in the scene'
        continue
    # Distance is the weak number of a body fit, so the same person can land apart by a share of it.
    if gap < 0.5 or (seen_before and gap < max(1.2, 0.12 * entry['depth_m'])):
        entry['left_out'] = f'same place as {same}'
        continue
    in_camera = np.eye(4)
    in_camera[2, 3] = body['shift']
    world['meshes'].append({'name': f'person_f{k}_{i}', 'ply': f'{ROOT}/assets/body_{k:03d}_{i}.ply', 'matrix': (camera @ in_camera).tolist(),
                            'frame': k, 'centre': centre.tolist(), 'inventory_id': identity(astra) if astra else None})
metrics['people'] = people_report

json.dump(world, open(f'{ROOT}/world.json', 'w'), indent=1)
json.dump(metrics, open(f'{ROOT}/raw/world_metrics_{k:03d}.json', 'w'), indent=1)
print('depth correction', json.dumps(calibration))
for r in report:
    print('object', json.dumps(r))
for r in people_report:
    print('person', json.dumps(r))
print('scene now:', len(world['models']), 'objects,', len(world['meshes']), 'people who stay put')
