"""Turns the frame-0 scene into the whole 6 second shot and writes the previz job for it.

- the original camera's path (scripts/camera_path.py), brought to the scene's metres
- the dancer's body on every frame, from SAM 3D Body, carried into the scene by the camera that
  saw it
- one shared, stabilized performance and camera for all takes (add_take.py creates the new cameras)

Everything that can be checked against the footage is measured and written to raw/shot_metrics.json.
"""
import json, os, sys
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as sblib
from lib import W, H, N

ROOT = os.environ['RETAKE_PROJECT']
metrics = {}
world = json.load(open(f'{ROOT}/world.json'))
focal, metres = world['focalPixels'], world['metresPerMogeMetre']
normal, on_ground = np.array(world['ground']['normal']), np.array(world['ground']['point'])

# --- The original camera, every frame ----------------------------------------------------------
path = json.load(open(f'{ROOT}/raw/camera_path.json'))
keys = path['keys']
key_cameras = np.array(path['camera_to_scene'])
key_cameras[:, :3, 3] *= metres
frames = np.arange(N)
inside = np.clip(frames, keys[0], keys[-1])
camera_rotation = Slerp(keys, Rotation.from_matrix(key_cameras[:, :3, :3]))(inside).as_matrix()
camera_centre = np.stack([np.interp(inside, keys, key_cameras[:, k, 3]) for k in range(3)], axis=1)
summary = path['summary']
metrics['original_camera'] = {
    'turns_degrees': summary['turns_degrees'], 'ends_m_from_start': summary['ends_m_from_start'] * metres,
    'key_frames': len(keys), 'matches_agreeing_per_step': [summary['agree_min'], summary['agree_median']], 'miss_px_median': summary['miss_px_median'],
    'two_steps_against_one_rotation_gap_degrees': summary['closure_rotation_gap_degrees'],
    'two_steps_against_one_position_gap_m': [g * metres for g in summary['closure_position_gap_m']] if summary['closure_position_gap_m'] else None}

# --- The dancer, every frame -------------------------------------------------------------------
names = sblib.raw('body_shot_000')['result']['metadata']['keypoint_names']
meshes, joints, ious, covered, fitted, body_focals, joints_in_picture = [], [], [], [], [], [], []
faces = None
for j in range(N):
    record_path = f'{ROOT}/raw/body_shot_{j:03d}.json'
    mesh_path = f'{ROOT}/assets/shot_body_{j:03d}.ply'
    record = json.load(open(record_path)) if os.path.exists(record_path) else {}
    people = record.get('result', {}).get('metadata', {}).get('people', [])
    if not people or not os.path.exists(mesh_path):
        continue
    person = people[0]
    vertices, topology = sblib.read_ply(mesh_path)
    if faces is not None and (vertices.shape != meshes[0].shape or not np.array_equal(faces, topology)):
        sys.exit(f'frame {j}: body topology changed; cannot interpolate across different meshes')
    faces = topology
    mask = cv2.imread(f'{ROOT}/shot/masks/{j:03d}.png', cv2.IMREAD_GRAYSCALE) > 0
    drawn = sblib.silhouette(vertices, faces, person['focal_length'])
    ious.append(sblib.iou(drawn, mask))
    covered.append(float((drawn & mask).sum() / max(1, drawn.sum())))
    # Fitted with its own focal length: moved in depth so it covers the same pixels with the shot's.
    vertices = vertices.astype(np.float64)
    joint = (np.array(person['keypoints_3d']) + np.array(person['pred_cam_t'])) * np.array([1, -1, -1])
    shift = (focal / person['focal_length'] - 1) * np.median(vertices[:, 2])
    vertices[:, 2] += shift
    joint[:, 2] += shift
    meshes.append(vertices)
    joints.append(joint)
    fitted.append(j)
    body_focals.append(person['focal_length'])
    joints_in_picture.append(person['keypoints_2d'])
if len(fitted) < 2 or fitted[0] != 0:
    sys.exit('Motion requires a fitted subject at frame 0 and at least one later frame.')
meshes, joints, ious, covered, fitted = np.array(meshes), np.array(joints), np.array(ious), np.array(covered), np.array(fitted)
worst = np.argsort(ious)[:3]
metrics['dancer_against_mask'] = {
    'frames_fitted': len(fitted), 'frames_missing': sorted(set(range(N)) - set(fitted.tolist())),
    'iou_median': float(np.median(ious)), 'iou_p10': float(np.percentile(ious, 10)),
    'body_inside_mask_median': float(np.median(covered)), 'body_inside_mask_p10': float(np.percentile(covered, 10)),
    'worst_frames': [{'frame': int(fitted[k]), 'iou': float(ious[k]), 'inside': float(covered[k])} for k in worst],
    'body_model_focal_px': [float(min(body_focals)), float(max(body_focals))], 'shot_focal_px': focal}

# The dancer's distance, body model against MoGe, on the key frames. MoGe's depth is first brought
# to frame 0's scale with the factor the camera solve measured on the standing scene.
agreement = []
for k, scale, key_focal in zip(keys, path['depth_scale'], path['focal_by_frame']):
    if k not in fitted or not os.path.exists(f'{ROOT}/assets/moge_depth_{k:03d}.npy'):
        continue
    depth = np.load(f'{ROOT}/assets/moge_depth_{k:03d}.npy').astype(np.float64) * (focal / key_focal) / scale * metres
    mask = cv2.erode((cv2.imread(f'{ROOT}/shot/masks/{k:03d}.png', cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    vertices = meshes[list(fitted).index(k)]
    z = -vertices[:, 2]
    u = np.floor(focal * vertices[:, 0] / z + W / 2).astype(int)
    v = np.floor(-focal * vertices[:, 1] / z + H / 2).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ok[ok] &= mask[v[ok], u[ok]] & np.isfinite(depth[v[ok], u[ok]])
    # Only the half of the body that faces the camera is what the depth map saw.
    if not ok.any():
        continue
    facing = ok & (z <= np.median(z[ok]))
    agreement.append({'frame': k, 'body_over_moge': float(np.median(z[facing] / depth[v[facing], u[facing]]))})
if agreement:
    ratios = np.array([a['body_over_moge'] for a in agreement])
    metrics['dancer_distance_body_against_moge'] = {'median': float(np.median(ratios)), 'min': float(ratios.min()), 'max': float(ratios.max()), 'by_key_frame': agreement}

# Distance from the camera is the weakest number a single picture gives. It is smoothed over time
# by sliding each body along its line of sight, which leaves its place in the picture untouched.
distance = np.linalg.norm(np.median(meshes, axis=1), axis=1)
smooth = np.exp(gaussian_filter1d(np.log(distance), 3, mode='nearest'))
metrics['dancer_distance'] = {'first_m': float(distance[0]), 'last_m': float(distance[-1]),
                              'jitter_removed_percent_rms': float(100 * np.sqrt(np.mean((distance / smooth - 1) ** 2))),
                              'largest_correction_percent': float(100 * np.abs(distance / smooth - 1).max())}
meshes *= (smooth / distance)[:, None, None]
joints *= (smooth / distance)[:, None, None]

# Into the scene, with the camera each body was seen from.
scene_meshes = np.einsum('fvk,fjk->fvj', meshes, camera_rotation[fitted]) + camera_centre[fitted][:, None]
scene_joints = np.einsum('fvk,fjk->fvj', joints, camera_rotation[fitted]) + camera_centre[fitted][:, None]

# --- Steadying the body ------------------------------------------------------------------------
# Every body is fitted to its own frame alone, so it shakes from fit to fit: least where the
# picture pins it down, most in the parts outside the picture, which the model guesses anew each
# time. The original camera hides that shake; a camera elsewhere shows it.
#
# The body is taken apart into where its trunk is, which way the trunk is turned, and how every
# part stands relative to the trunk. Parts no frame shows keep only their slow change: they
# follow the trunk's place, turn slowly, and hold their pose. Parts in the picture are smoothed as
# far as the footage allows: the longest smoothing that neither lowers the overlap with the
# person's mask on frames no body was fitted to, nor moves the joints off where each fit saw them
# (judged by the worst tenth of joints and frames, so that one fast hand is not averaged away).
UNSEEN_SECONDS = 0.5          # an assumption: nothing in the footage says how unseen parts move
rate = world['framesPerSecond']
spacing = float(np.median(np.diff(fitted)))


def at(name):
    return names.index(name)


def to_segment(points, a, b):
    along = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(points - (a + along[:, None] * (b - a)), axis=1)


def carried(points, onto):
    """The turn that carries one set of points onto another as nearly as a rigid move can, both taken about their centres."""
    u, _, vt = np.linalg.svd((points - points.mean(axis=0)).T @ (onto - onto.mean(axis=0)))
    return vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T


def slowed(values, frames_wide):
    return values if frames_wide == 0 else gaussian_filter1d(values, frames_wide / spacing, axis=0, mode='nearest')


def slowed_turns(turns, frames_wide):
    if frames_wide == 0:
        return turns
    q = Rotation.from_matrix(turns).as_quat()
    for k in range(1, len(q)):
        if q[k] @ q[k - 1] < 0:
            q[k] = -q[k]
    q = slowed(q, frames_wide)
    return Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()


# The trunk: the vertices nearer to the line from hips to neck than to the head or any limb.
first = scene_joints[0]
bones = [((first[at('left-hip')] + first[at('right-hip')]) / 2, first[at('neck')])] + [(first[at(a)], first[at(b)]) for a, b in (
    ('neck', 'nose'), ('left-shoulder', 'left-elbow'), ('left-elbow', 'left-wrist'), ('right-shoulder', 'right-elbow'), ('right-elbow', 'right-wrist'),
    ('left-hip', 'left-knee'), ('left-knee', 'left-ankle'), ('right-hip', 'right-knee'), ('right-knee', 'right-ankle'))]
trunk = np.argmin([to_segment(scene_meshes[0], a, b) for a, b in bones], axis=0) == 0
trunk_turn = np.array([carried(scene_meshes[0][trunk], body[trunk]) for body in scene_meshes])
trunk_place = scene_meshes[:, trunk].mean(axis=1)
about_trunk = np.einsum('fvj,fjk->fvk', scene_meshes - trunk_place[:, None], trunk_turn)
joints_about_trunk = np.einsum('fvj,fjk->fvk', scene_joints - trunk_place[:, None], trunk_turn)

# How much of the time the picture shows each vertex, spread a little over the surface so that the
# seen and the unseen meet without a seam.
depth_of = -meshes[:, :, 2]
shown = ((np.abs(focal * meshes[:, :, 0] / depth_of) < W / 2) & (np.abs(focal * meshes[:, :, 1] / depth_of) < H / 2)).mean(axis=0)
ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
ends = np.concatenate([ends, ends[:, ::-1]])
neighbours = np.bincount(ends[:, 0], minlength=len(shown))
evidence = shown.copy()
for _ in range(30):
    evidence = 0.5 * evidence + 0.5 * np.bincount(ends[:, 0], weights=evidence[ends[:, 1]], minlength=len(shown)) / np.maximum(neighbours, 1)
seen_2d = np.array(joints_in_picture)
joint_shown = ((seen_2d[:, :, 0] >= 0) & (seen_2d[:, :, 0] < W) & (seen_2d[:, :, 1] >= 0) & (seen_2d[:, :, 1] < H)).mean(axis=0)


def steadied(frames_wide):
    """Bodies and joints with the seen parts smoothed over that many frames and the unseen ones over half a second."""
    place = slowed(trunk_place, frames_wide)
    quick_turn, slow_turn = slowed_turns(trunk_turn, frames_wide), slowed_turns(trunk_turn, UNSEEN_SECONDS * rate)
    out = []
    for local, weight in ((about_trunk, evidence), (joints_about_trunk, joint_shown)):
        quick = np.einsum('fvk,fjk->fvj', slowed(local, frames_wide), quick_turn)
        slow = np.einsum('fvk,fjk->fvj', slowed(local, UNSEEN_SECONDS * rate), slow_turn)
        out.append(weight[None, :, None] * quick + (1 - weight)[None, :, None] * slow + place[:, None])
    return out


fit_frames = set(fitted)
held = [f for f in range(fitted[0] + 1, fitted[-1]) if f not in fit_frames][::2]
validation_frames = held or fitted[::4].tolist()
held_masks = {f: cv2.imread(f'{ROOT}/shot/masks/{f:03d}.png', cv2.IMREAD_GRAYSCALE) > 0 for f in validation_frames}
checked_joints = [at(n) for n in ('nose', 'left-shoulder', 'right-shoulder', 'left-elbow', 'right-elbow', 'left-wrist', 'right-wrist')]


def judged(bodies, body_joints):
    """Overlap with the person's mask on frames between the fits, and how far the joints land from where each fit saw them."""
    overlaps = []
    for f in validation_frames:
        after = int(np.searchsorted(fitted, f))
        if fitted[after] == f:
            body = bodies[after]
        else:
            blend = (f - fitted[after - 1]) / (fitted[after] - fitted[after - 1])
            body = bodies[after - 1] * (1 - blend) + bodies[after] * blend
        overlaps.append(sblib.iou(sblib.silhouette(((body - camera_centre[f]) @ camera_rotation[f]).astype(np.float32), faces, focal), held_masks[f]))
    seen_from = np.einsum('fvj,fjk->fvk', body_joints - camera_centre[fitted][:, None], camera_rotation[fitted])[:, checked_joints]
    drawn = np.stack([focal * seen_from[:, :, 0] / -seen_from[:, :, 2] + W / 2, -focal * seen_from[:, :, 1] / -seen_from[:, :, 2] + H / 2], axis=2)
    there = seen_2d[:, checked_joints]
    inside_picture = (there[:, :, 0] >= 0) & (there[:, :, 0] < W) & (there[:, :, 1] >= 0) & (there[:, :, 1] < H)
    errors = np.linalg.norm(drawn - there, axis=2)[inside_picture]
    return float(np.median(overlaps)), float(np.percentile(errors, 90)) if errors.size else None


def shake(bodies):
    """How far vertices stray from their own path smoothed over a sixth of a second, in the picture and outside it (cm, rms)."""
    stray = np.linalg.norm(bodies - gaussian_filter1d(bodies, rate / 6 / spacing, axis=0, mode='nearest'), axis=2)
    return {'in_the_picture_cm': float(100 * np.sqrt((stray[:, shown > 0.95] ** 2).mean())) if (shown > 0.95).any() else None,
            'outside_the_picture_cm': float(100 * np.sqrt((stray[:, shown < 0.05] ** 2).mean())) if (shown < 0.05).any() else None}


as_fitted = judged(scene_meshes, scene_joints)
tried = []
for frames_wide in (0, 1, 2, 3, 4, 6, 8):
    overlap, joint_miss = judged(*steadied(frames_wide))
    tried.append({'frames': frames_wide, 'mask_overlap_between_fits': overlap, 'joints_miss_px_p90': joint_miss,
                  'allowed': bool(overlap >= as_fitted[0] - 0.002 and joint_miss is not None and joint_miss <= as_fitted[1] + 0.002 * H)})
chosen = max((t['frames'] for t in tried if t['allowed']), default=None)
shake_before = shake(scene_meshes)
if chosen is not None:
    scene_meshes, scene_joints = steadied(chosen)
metrics['steadying'] = {
    'share_of_body_never_in_the_picture': float((shown < 0.05).mean()), 'share_always_in_the_picture': float((shown > 0.95).mean()),
    'as_fitted': {'mask_overlap_between_fits': as_fitted[0], 'joints_miss_px_p90': as_fitted[1]}, 'tried': tried,
    'allowed_when': f'mask overlap within 0.002 of as fitted, and joints within {0.002 * H:.1f} px (0.2% of the picture height) of as fitted',
    'seen_parts_smoothed_over_frames': chosen or 0, 'unseen_parts_smoothed_over_frames': UNSEEN_SECONDS * rate if chosen is not None else 0,
    'frames_between_fits_checked': len(held), 'shake_before': shake_before, 'shake_after': shake(scene_meshes)}

# Left and right must stay left and right from one frame to the next.
swaps = []
for pair in (('left-ankle', 'right-ankle'), ('left-wrist', 'right-wrist'), ('left-knee', 'right-knee')):
    a, b = names.index(pair[0]), names.index(pair[1])
    kept = np.linalg.norm(scene_joints[1:, a] - scene_joints[:-1, a], axis=1) + np.linalg.norm(scene_joints[1:, b] - scene_joints[:-1, b], axis=1)
    crossed = np.linalg.norm(scene_joints[1:, a] - scene_joints[:-1, b], axis=1) + np.linalg.norm(scene_joints[1:, b] - scene_joints[:-1, a], axis=1)
    swaps.append({'pair': pair[0].split('-')[1], 'frames_where_a_swap_fits_better': [int(fitted[k + 1]) for k in np.flatnonzero(crossed < kept)]})
metrics['left_right_continuity'] = swaps

lowest = ((scene_meshes - on_ground) @ normal).min(axis=1)
metrics['dancer_lowest_point_above_ground_m'] = {'p10': float(np.percentile(lowest, 10)), 'median': float(np.median(lowest)), 'p90': float(np.percentile(lowest, 90)),
                                                 'min': float(lowest.min()), 'max': float(lowest.max())}
step = np.linalg.norm(np.diff(scene_joints[:, names.index('neck')], axis=0), axis=1) * rate / np.diff(fitted)
metrics['dancer_speed_m_per_s'] = {'median': float(np.median(step)), 'max': float(step.max())}

# Use the same sample times for the surface, face rig and any object attached to a joint.
def interpolate(samples):
    result = np.empty((N, *samples.shape[1:]), np.float32)
    for f, right in enumerate(np.searchsorted(fitted, frames)):
        a, b = max(right - 1, 0), min(right, len(fitted) - 1)
        if f == fitted[b] or a == b:
            result[f] = samples[b]
        else:
            t = (f - fitted[a]) / (fitted[b] - fitted[a])
            result[f] = (1 - t) * samples[a] + t * samples[b]
    return result


np.save(f'{ROOT}/assets/dancer_shot.npy', interpolate(scene_meshes))
np.save(f'{ROOT}/assets/joints_shot.npy', interpolate(scene_joints))
original = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
original[:, :3, :3] = camera_rotation
original[:, :3, 3] = camera_centre
job = {
    'size': [W, H], 'focalPixels': focal, 'framesPerSecond': world['framesPerSecond'],
    'meshes': world['meshes'],
    'animated': [{'name': 'dancer', 'ply': f'{ROOT}/assets/shot_body_000.ply', 'vertices': f'{ROOT}/assets/dancer_shot.npy'}],
    'models': world['models'], 'ground': world['ground'], 'decimate': 0.25, 'samples': 16,
    'takes': [{'name': 'original', 'path': original.tolist()}],
    'stills': [], 'video': True, 'output': f'{ROOT}/shot/previz',
}
json.dump(job, open(f'{ROOT}/shot.json', 'w'))
json.dump(metrics, open(f'{ROOT}/raw/shot_metrics.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in metrics.items() if k != 'dancer_distance_body_against_moge'}, indent=1))
print('dancer distance, body over MoGe:', ' '.join('%d:%.2f' % (a['frame'], a['body_over_moge']) for a in agreement))
