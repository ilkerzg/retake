"""Starts the scene of a project: its metres and its ground. Writes world.json with nothing standing in it yet.

The scene's frame is frame 0's camera: x right, y up, looking down -z.

metres  MoGe's depth of frame 0 against the body model of the person the shot follows.
ground  The largest plane in MoGe's points that could be the floor under that person: square to
        their spine within 20 degrees, level from side to side within 20 degrees, and passing
        within a step of their lowest point. A close shot may not show the floor at all; then the
        ground is put through the person's lowest point, square to the line from their hips to
        their neck, and the scene is marked as standing on a guessed floor.

usage: world_base.py            starts world.json
       world_base.py ground     only finds the ground again, for a scene that already has things in it
"""
import json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
from lib import ROOT, W, H

path = json.load(open(f'{ROOT}/raw/camera_path.json'))
focal = path['summary']['focal_px']
depth = np.load(f'{ROOT}/assets/moge_depth_000.npy').astype(np.float64) * (focal / path['focal_by_frame'][0])
have = np.isfinite(depth)
metrics = {'focal_px': focal, 'focal_px_by_frame': path['summary']['focal_px_by_frame']}

person = lib.raw('body_shot_000')['result']['metadata']
names, person = person['keypoint_names'], person['people'][0]
body = lib.read_ply(f'{ROOT}/assets/shot_body_000.ply')[0].astype(np.float64)
shift = (focal / person['focal_length'] - 1) * float(np.median(body[:, 2]))
body[:, 2] += shift            # fitted with its own focal length: moved so it covers the same pixels with the shot's
subject = cv2.imread(f'{ROOT}/shot/masks/000.png', cv2.IMREAD_GRAYSCALE) > 0

z = -body[:, 2]
u = np.floor(focal * body[:, 0] / z + W / 2).astype(int)
v = np.floor(-focal * body[:, 1] / z + H / 2).astype(int)
inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
drawn = np.full((H, W), np.inf)
np.minimum.at(drawn, (v[inside], u[inside]), z[inside])
both = np.isfinite(drawn) & have & subject
if both.sum() < 100:
    sys.exit('the body of frame 0 and MoGe share too few pixels to set the scale')
metres = float(np.median(drawn[both] / depth[both]))
metrics['body_metres_per_moge_metre'] = metres
depth *= metres

people_path = f'{ROOT}/shot/people/000.png'
occupied = cv2.imread(people_path, cv2.IMREAD_GRAYSCALE) > 0 if os.path.exists(people_path) else subject
occupied = cv2.dilate(occupied.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
v_grid, u_grid = np.mgrid[0:H, 0:W]
keep = have & ~occupied
cloud = np.stack([(u_grid[keep] + 0.5 - W / 2) * depth[keep] / focal, -(v_grid[keep] + 0.5 - H / 2) * depth[keep] / focal, -depth[keep]], axis=1)
if not len(cloud):
    sys.exit('No measured background outside the people; cannot infer the floor.')
rng = np.random.default_rng(7)
sample = cloud[rng.choice(len(cloud), min(60000, len(cloud)), replace=False)]
tolerance = 0.02 + 0.006 * -sample[:, 2]
joints = (np.array(person['keypoints_3d']) + np.array(person['pred_cam_t'])) * np.array([1, -1, -1])
joints[:, 2] += shift
spine = joints[names.index('neck')] - joints[[names.index('left-hip'), names.index('right-hip')]].mean(axis=0)
spine /= np.linalg.norm(spine)
lowest = body[np.argmin(body @ spine)]
best = (0, None, None)
for _ in range(4000):
    a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n)
    if length < 1e-9:
        continue
    n /= length
    if n[1] < 0:
        n = -n
    if n @ spine < np.cos(np.radians(20)) or abs(n[0]) > np.sin(np.radians(20)):
        continue                                   # a wall, a seat back, a tilted table: not a floor this person stands on
    if not -0.25 <= float((lowest - a) @ n) <= 0.35:
        continue                                   # a table top or a ledge: not what this person stands on
    count = int((np.abs((sample - a) @ n) < tolerance).sum())
    if count > best[0]:
        best = (count, n, a)
share = best[0] / len(sample)
if share >= 0.03:
    _, normal, point = best
    inliers = sample[np.abs((sample - point) @ normal) < tolerance]
    centre = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - centre, full_matrices=False)[2][-1]
    normal = normal if normal[1] > 0 else -normal
    method = 'the largest floor-like plane in the depth map'
else:
    normal = spine
    centre = lowest
    method = 'guessed: no floor in view, put under the person and square to their spine'
height = float(-centre @ normal)


def hidden_support_scale():
    """Compare the two independent rulers only for a standing subject with unseen ankles.

    Keep the person's dimensions and the floor's orientation. A single scale on the
    whole static scene and the camera translations preserves their original projections.
    Never snap feet to the floor per frame, or constrain visible steps, jumps or seated poses.
    """
    if height <= 0 or (body @ normal).min() + height >= -0.03:
        return 1.
    ankles = [names.index(n) for n in ('left-ankle', 'right-ankle')]
    knees = [names.index(n) for n in ('left-knee', 'right-knee')]
    hips = [names.index(n) for n in ('left-hip', 'right-hip')]
    ratios = []
    for k, matrix in zip(path['keys'], path['camera_to_scene']):
        ply = f'{ROOT}/assets/shot_body_{k:03d}.ply'
        if not os.path.exists(ply):
            continue
        fit = lib.raw(f'body_shot_{k:03d}')['result']['metadata']['people'][0]
        if (np.asarray(fit['keypoints_2d'])[ankles, 1] < H).any():
            return 1.
        q = np.asarray(fit['keypoints_3d'])
        thigh, shin = q[hips] - q[knees], q[ankles] - q[knees]
        cosine = (thigh * shin).sum(axis=1) / (np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1))
        if (cosine > np.cos(np.deg2rad(150))).any():
            return 1.
        pose = np.asarray(matrix)
        v = lib.read_ply(ply)[0]
        v[:, 2] += (focal / fit['focal_length'] - 1) * np.median(v[:, 2])
        camera_height = height + (pose[:3, 3] @ normal) * metres
        if camera_height <= 0:
            return 1.
        ratios.append(float(-(v @ (pose[:3, :3].T @ normal)).min() / camera_height))
    if len(ratios) < 3:
        return 1.
    lo, hi = np.percentile(ratios, [5, 95])
    if lo <= 1 or hi > 1.35 or (hi - lo) * height > 0.10:
        return 1.
    metrics['hidden_support'] = {'assumption': 'standing, both ankles below the image; no measured foot contact',
                                 'frames': len(ratios), 'uncorrected_height_m': height,
                                 'scale_p05_p95': [float(lo), float(hi)]}
    return float(hi)


metres *= (calibration := hidden_support_scale())
height *= calibration
foot_point = -normal * height
metrics['metres_per_moge_metre'] = metres
metrics['ground'] = {'method': method, 'share_of_scene_points_on_it': share, 'camera_height_m': height,
                     'camera_pitch_down_degrees': float(np.degrees(np.arcsin(normal[2]))), 'camera_roll_degrees': float(np.degrees(np.arcsin(-normal[0]))),
                     'person_lowest_point_above_it_m': float((body @ normal).min() + height)}

world = {'size': [W, H], 'focalPixels': focal, 'framesPerSecond': lib.PROJECT.get('framesPerSecond', 24), 'metresPerMogeMetre': metres, 'meshes': [], 'models': []}
if sys.argv[1:] == ['ground']:
    world = json.load(open(f'{ROOT}/world.json'))
    ratio = metres / world['metresPerMogeMetre']
    if ratio != 1.:
        for item in world['models'] + world['meshes']:
            matrix = np.asarray(item['matrix'], dtype=float)
            matrix[:3] *= ratio
            item['matrix'] = matrix.tolist()
            for key in ('bounds', 'centre'):
                if key in item:
                    item[key] = (np.asarray(item[key]) * ratio).tolist()
        world['metresPerMogeMetre'] = metres
world['ground'] = dict(world.get('ground', {}), point=foot_point.tolist(), normal=normal.tolist(), size=120, guessed=bool(share < 0.03))
json.dump(world, open(f'{ROOT}/world.json', 'w'), indent=1)
json.dump(metrics, open(f'{ROOT}/raw/world_metrics.json', 'w'), indent=1)
print(json.dumps(metrics, indent=1))
