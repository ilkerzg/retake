"""Gives every object, every person and the dancer the colours the footage shows on them.

Each vertex is projected into the frame its object was built from, through that frame's solved
camera, and takes the colour of the pixel it lands on. A vertex on the far side lands on the near
side of the same object and takes that colour: a guess, but one that is made once and then the
same from every camera. Pixels that show a person in front of an object are not used.

The dancer is seen in all 144 frames of the segment: each of his vertices takes the median of the
colours it showed in the frames where it faced the camera, so his back comes from the moments he
turned it to the camera.

Writes assets/colours/*.npy (linear RGB per vertex) and raw/colours.json.
"""
import json, os, sys
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scene_detail import sam_vertices

ROOT = os.environ['RETAKE_PROJECT']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as sblib
from lib import W, H, N

world = json.load(open(f'{ROOT}/world.json'))
shot = json.load(open(f'{ROOT}/shot.json'))
path = json.load(open(f'{ROOT}/raw/camera_path.json'))
focal, metres = world['focalPixels'], world['metresPerMogeMetre']
os.makedirs(f'{ROOT}/assets/colours', exist_ok=True)
report = {}


def linear(srgb):
    srgb = np.asarray(srgb, np.float64)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def camera_of(frame):
    m = np.array(path['camera_to_scene'][path['keys'].index(frame)])
    m[:3, 3] *= metres
    return m


def sample(points, picture, camera, blocked=None):
    """Colour under each scene point in a picture (sRGB 0..1), NaN where it lands outside or on a blocked pixel."""
    to_camera = np.linalg.inv(camera)
    p = points @ to_camera[:3, :3].T + to_camera[:3, 3]
    z = -p[:, 2]
    u = np.floor(focal * p[:, 0] / np.maximum(z, 1e-6) + W / 2).astype(int)
    v = np.floor(-focal * p[:, 1] / np.maximum(z, 1e-6) + H / 2).astype(int)
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if blocked is not None:
        ok[ok] &= ~blocked[v[ok], u[ok]]
    out = np.full((len(points), 3), np.nan)
    out[ok] = picture[v[ok], u[ok], ::-1] / 255.0
    return out


def fill(colours, points):
    """Vertices without a colour take the nearest coloured vertex's; an object with none stays clay."""
    known = np.isfinite(colours[:, 0])
    if not known.any():
        return np.full_like(colours, 0.8), 0.0
    if not known.all():
        _, nearest = cKDTree(points[known]).query(points[~known])
        colours[~known] = colours[known][nearest]
    return colours, float(known.mean())


def people_in(frame):
    for name in (f'shot/people/{frame:03d}.png', f'shot/masks/{frame:03d}.png'):
        if os.path.exists(f'{ROOT}/{name}'):
            mask = cv2.imread(f'{ROOT}/{name}', cv2.IMREAD_GRAYSCALE) > 0
            return cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return None


# --- Objects -----------------------------------------------------------------------------------
seen_shares = []
for n, model in enumerate(world['models']):
    if 'left_out' in model:
        continue
    frame = model.get('frame', 0)
    m = np.array(model['matrix'])
    points = sam_vertices(model['glb']) @ m[:3, :3].T + m[:3, 3]
    picture = cv2.imread(f'{ROOT}/shot/frames/{frame:03d}.jpg')
    colours, share = fill(sample(points, picture, camera_of(frame), people_in(frame)), points)
    np.save(f'{ROOT}/assets/colours/model_{n:02d}.npy', linear(colours).astype(np.float32))
    model['colours'] = f'{ROOT}/assets/colours/model_{n:02d}.npy'
    seen_shares.append(share)
report['objects'] = {'count': len(seen_shares), 'vertices_coloured_directly_median': float(np.median(seen_shares)) if seen_shares else None, 'min': min(seen_shares, default=None)}

# --- People who stay put -----------------------------------------------------------------------
shares = []
for n, mesh in enumerate(world['meshes']):
    frame = mesh.get('frame', 0)
    m = np.array(mesh['matrix'])
    points = sblib.read_ply(mesh['ply'])[0].astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    picture = cv2.imread(f'{ROOT}/shot/frames/{frame:03d}.jpg')
    colours, share = fill(sample(points, picture, camera_of(frame)), points)
    np.save(f'{ROOT}/assets/colours/person_{n:02d}.npy', linear(colours).astype(np.float32))
    mesh['colours'] = f'{ROOT}/assets/colours/person_{n:02d}.npy'
    shares.append(share)
report['people'] = {'count': len(world['meshes']), 'vertices_coloured_directly_median': float(np.median(shares)) if shares else None}

# --- The dancer --------------------------------------------------------------------------------
vertices = np.load(shot['animated'][0]['vertices'], mmap_mode='r')
faces = sblib.read_ply(shot['animated'][0]['ply'])[1]
original = np.array(next(t for t in shot['takes'] if t['name'] == 'original')['path'])
capture = cv2.VideoCapture(f'{ROOT}/segment.mp4')
samples = np.full((len(vertices), vertices.shape[1], 3), np.nan, np.float32)
for f in range(len(vertices)):
    ok, picture = capture.read()
    if not ok:
        break
    points = np.asarray(vertices[f], np.float64)
    corners = points[faces]
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.zeros_like(points)
    for c in range(3):
        np.add.at(normals, faces[:, c], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    towards = original[f][:3, 3] - points
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    facing = np.einsum('ij,ij->i', normals, towards) > 0.25
    mask = cv2.imread(f'{ROOT}/shot/masks/{f:03d}.png', cv2.IMREAD_GRAYSCALE) > 0
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    colours = sample(points, picture, original[f], ~mask)
    colours[~facing] = np.nan
    samples[f] = colours
with np.errstate(all='ignore'):
    dancer = np.nanmedian(samples, axis=0).astype(np.float64)
times_seen = np.isfinite(samples[:, :, 0]).sum(axis=0)
dancer, share = fill(dancer, np.asarray(vertices[0], np.float64))
np.save(f'{ROOT}/assets/colours/dancer.npy', linear(dancer).astype(np.float32))
report['dancer'] = {'vertices_seen_facing_the_camera': share, 'frames_a_vertex_was_seen_median': float(np.median(times_seen))}

# --- The floor ---------------------------------------------------------------------------------
depth = np.load(f'{ROOT}/assets/moge_depth_000.npy').astype(np.float64) * (focal / path['focal_by_frame'][0]) * metres
picture = cv2.imread(f'{ROOT}/shot/frames/000.jpg')
v_grid, u_grid = np.mgrid[0:H, 0:W]
normal, on_ground = np.array(world['ground']['normal']), np.array(world['ground']['point'])
cloud = np.stack([(u_grid + 0.5 - W / 2) * depth / focal, -(v_grid + 0.5 - H / 2) * depth / focal, -depth], axis=2)
level = np.abs((cloud - on_ground) @ normal) < 0.03
level &= np.isfinite(depth) & ~people_in(0)
report['floor'] = {'pixels': int(level.sum()), 'srgb': None}
if level.any():
    floor = np.median(picture[level][:, ::-1] / 255.0, axis=0)
    world['ground']['colour'] = linear(floor).tolist()
    report['floor']['srgb'] = [round(float(c), 3) for c in floor]
else:
    world['ground'].pop('colour', None)

json.dump(world, open(f'{ROOT}/world.json', 'w'), indent=1)
json.dump(report, open(f'{ROOT}/raw/colours.json', 'w'), indent=1)
print(json.dumps(report, indent=1))
