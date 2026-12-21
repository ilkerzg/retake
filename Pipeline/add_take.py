"""Writes the previz job for one new retake camera of the shot that is already built.

usage: add_take.py <name> '<keys>' [stills] [paint]

<keys> is JSON: [[frame, around, over, distance], ...]. `around` and `over` are degrees about the
dancer, measured from the original camera of the same frame; positive carries the camera to its
right and up. `distance` is metres from the dancer, or null to keep the original camera's. With a distance the
camera also aims at the dancer, level with the ground; without one it keeps the original framing.
Between key frames the camera eases from one to the next.

With "stills" the job renders frames 1, 72 and 144 as pictures instead of the video.
With "paint" the scene wears the colours of the footage instead of white clay.
Writes takes/<name>.json and prints where the camera ends up.
"""
import json, os, re, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = os.environ['RETAKE_PROJECT']
name, keys = sys.argv[1], json.loads(sys.argv[2])
stills = 'stills' in sys.argv[3:]
paint = 'paint' in sys.argv[3:]
source_job = 'raw/dressed_shot.json' if '--staged' in sys.argv[3:] else 'shot.json'
job = json.load(open(f'{ROOT}/{source_job}'))
original = np.array(next(t for t in job['takes'] if t['name'] == 'original')['path'])
normal, on_ground = np.array(job['ground']['normal']), np.array(job['ground']['point'])
vertices = np.load(job['animated'][0]['vertices'], mmap_mode='r')
N = len(original)
if not re.fullmatch('[a-zA-Z0-9_-]+', name) or name == 'original':
    sys.exit('Provide a safe, distinct camera name.')
if (not keys or any(len(k) != 4 or not isinstance(k[0], int) or not 0 <= k[0] < N for k in keys)
        or any(a[0] >= b[0] for a, b in zip(keys, keys[1:]))):
    sys.exit('Camera frames must be unique, in increasing order, and inside the shot.')
if any(not np.isfinite(k[1:3]).all() or (k[3] is not None and (not np.isfinite(k[3]) or k[3] <= 0)) for k in keys):
    sys.exit('Use finite angles and positive distances.')
if len({k[3] is None for k in keys}) > 1:
    sys.exit('Specify distance for all keys or none; mixing framing modes would jump between cameras.')
# What the camera turns about: the middle of the dancer's body, without his bounce.
centre = np.array([np.asarray(vertices[f], np.float64).mean(axis=0) for f in range(N)])
pivot = np.stack([gaussian_filter1d(centre[:, k], 6, mode='nearest') for k in range(3)], axis=1)


def eased(f):
    for a, b in zip(keys[:-1], keys[1:]):
        if a[0] <= f <= b[0]:
            travel = (f - a[0]) / max(b[0] - a[0], 1)
            travel = travel * travel * (3 - 2 * travel)
            return [None if x is None or y is None else x + (y - x) * travel for x, y in zip(a[1:], b[1:])]
    return keys[-1][1:] if f > keys[-1][0] else keys[0][1:]


path, heights, distances, looks_down = [], [], [], []
for f in range(N):
    around, over, distance = eased(f)
    rotation, position = original[f][:3, :3], original[f][:3, 3]
    right = rotation[:, 0] - normal * (rotation[:, 0] @ normal)
    right /= np.linalg.norm(right)
    turn = Rotation.from_rotvec(normal * np.radians(around)).as_matrix() @ Rotation.from_rotvec(right * -np.radians(over)).as_matrix()
    arm = turn @ (position - pivot[f])
    aimed = turn @ rotation
    if distance is not None:
        arm *= distance / np.linalg.norm(arm)
        back = arm / np.linalg.norm(arm)
        side = np.cross(normal, back)
        if np.linalg.norm(side) < 1e-6:
            side = turn @ right
        side /= np.linalg.norm(side)
        if side @ (turn @ right) < 0:
            side *= -1
        aimed = np.stack([side, np.cross(back, side), back], axis=1)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = aimed, pivot[f] + arm
    path.append(m.tolist())
    heights.append(float((m[:3, 3] - on_ground) @ normal))
    distances.append(float(np.linalg.norm(arm)))
    looks_down.append(float(np.degrees(np.arcsin(np.clip(aimed[:, 2] @ normal, -1, 1)))))

job['takes'] = [{'name': name, 'path': path}]
job['paint'] = paint
job['output'] = f'{ROOT}/shot/previz'
job.update(video=not stills, stills=[1, 1+N//2, N] if stills else [], classes=[] if stills else list(range(2, N, 12)),
           save=False, samples=job['samples'] if job.get('set_detail') else 8,
           decimate=job['decimate'] if job.get('set_detail') else .15)
os.makedirs(f'{ROOT}/takes', exist_ok=True)
json.dump(job, open(f'{ROOT}/takes/{name}.json', 'w'))
json.dump({'keys': keys, 'height_above_ground_m': [min(heights), max(heights)], 'distance_to_dancer_m': [min(distances), max(distances)],
           'looks_down_degrees': [min(looks_down), max(looks_down)]}, open(f'{ROOT}/raw/take_{name}.json', 'w'), indent=1)
print('camera height %.1f to %.1f m, %.1f to %.1f m from the dancer, looking down %.0f to %.0f degrees' % (
    min(heights), max(heights), min(distances), max(distances), min(looks_down), max(looks_down)))
