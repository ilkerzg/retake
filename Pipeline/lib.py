"""Shared helpers of the Retake pipeline (python3.11 with numpy and OpenCV).

A project is a directory, named by the environment variable RETAKE_PROJECT. Its project.json says
what is being rebuilt: the picture size, how many frames the segment has, and who the shot follows.
"""
import json, os
import numpy as np

ROOT = os.environ['RETAKE_PROJECT']
_project_path = os.path.join(ROOT, 'project.json')
PROJECT = json.load(open(_project_path)) if os.path.exists(_project_path) else {}
W, H = PROJECT.get('size', [802, 1148])
N = PROJECT.get('frames', 144)
SUBJECT = PROJECT.get('subject_id', 'running_man')      # the id the inventory gives the person the shot follows

# How SAM 3D Objects places its meshes, found by measurement on the first clip (see the report of
# the wedding shot): the quaternion is real-first, the rotation matrix transposed, and these axes
# carry a mesh's own coordinates into the object camera (x left, y up, z forward).
AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# The focal length its layout implies, over the one MoGe-3 reads from the same frame, there.
LAYOUT_FOCAL_OVER_MOGE = 1552.879 / 1458.776


def load_project():
    """The project as it is on disk now: other steps, run as their own processes, write to it too."""
    PROJECT.clear()
    PROJECT.update(json.load(open(_project_path)))
    return PROJECT


def save_project(**changes):
    load_project().update(changes)
    json.dump(PROJECT, open(_project_path, 'w'), indent=1)


def layout_focal(translations, boxes, fallback):
    """The focal length (pixels) at which SAM 3D Objects' positions land on the boxes they were asked for.

    With few objects, or objects all near the middle of the frame, the fit has nothing to hold on
    to; then `fallback` is returned.
    """
    t = np.asarray(translations, float)
    boxes = np.asarray(boxes, float)
    if len(t) < 4:
        return float(fallback), 'too few objects: the ratio measured on the first clip'
    ax, ay = t[:, 0] / t[:, 2], t[:, 1] / t[:, 2]
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    if (ax * ax).sum() < 0.02 or (ay * ay).sum() < 0.02:
        return float(fallback), 'objects too near the middle: the ratio measured on the first clip'
    fx = float(((W / 2 - cx) * ax).sum() / (ax * ax).sum())
    fy = float(((H / 2 - cy) * ay).sum() / (ay * ay).sum())
    if not (0.6 * fallback < fx < 1.6 * fallback and 0.6 * fallback < fy < 1.6 * fallback):
        return float(fallback), f'fit out of range ({fx:.0f}, {fy:.0f}): the ratio measured on the first clip'
    return (fx + fy) / 2, f'fitted ({fx:.0f} from x, {fy:.0f} from y)'


def read_ply(path):
    """Vertices [N,3] float32 and triangles [M,3] int32 of a binary little-endian PLY written by trimesh."""
    data = open(path, 'rb').read()
    end = data.index(b'end_header\n') + len(b'end_header\n')
    header = data[:end].decode('ascii').split('\n')
    n_vertices = next(int(l.split()[2]) for l in header if l.startswith('element vertex'))
    n_faces = next(int(l.split()[2]) for l in header if l.startswith('element face'))
    properties, in_vertex = [], False
    for line in header:
        if line.startswith('element'):
            in_vertex = line.startswith('element vertex')
        elif line.startswith('property') and in_vertex:
            properties.append(line.split()[1:])
    kinds = {'float': 'f4', 'double': 'f8', 'uchar': 'u1', 'int': 'i4', 'uint': 'u4'}
    dtype = np.dtype([(name, '<' + kinds[kind]) for kind, name in properties])
    vertices = np.frombuffer(data, dtype, n_vertices, end)
    xyz = np.stack([vertices['x'], vertices['y'], vertices['z']], axis=1).astype(np.float32)
    face = np.dtype([('n', 'u1'), ('v', '<i4', 3)])
    faces = np.frombuffer(data, face, n_faces, end + n_vertices * dtype.itemsize)['v']
    return xyz, faces.astype(np.int32)


def raw(name):
    return json.load(open(os.path.join(ROOT, 'raw', name + '.json')))


def project(points, focal):
    """Pixel positions of camera-space points (x right, y up, camera looks down -z)."""
    depth = -points[:, 2]
    return np.stack([focal * points[:, 0] / depth + W / 2, -focal * points[:, 1] / depth + H / 2], axis=1), depth


def silhouette(vertices, faces, focal):
    """The mask a mesh covers in the frame."""
    import cv2
    pixels, depth = project(vertices, focal)
    mask = np.zeros((H, W), np.uint8)
    front = (depth[faces] > 0.05).all(axis=1)
    # One triangle at a time: filled together, OpenCV treats them as one outline and leaves a
    # hole wherever an even number of them overlap.
    for triangle in np.round(pixels[faces[front]] * 16).astype(np.int32):
        cv2.fillConvexPoly(mask, triangle, 1, shift=4)
    return mask.astype(bool)


def rle_decode(s, w=None, h=None):
    w, h = w or W, h or H
    m = np.zeros(w * h, dtype=bool)
    if s:
        # Both SAM 3.1 RLE endpoints number the first pixel 1. A run through
        # the bottom-right corner ends at W*H + 1 before this conversion.
        runs = np.array(s.split(), dtype=np.int64).reshape(-1, 2)
        runs[:, 0] -= 1
        if np.any(runs < 0) or np.any(runs[:, 0] > m.size - runs[:, 1]):
            raise ValueError(f'RLE outside {w}x{h} frame')
        for st, ln in runs:
            m[st:st + ln] = True
    return m.reshape(h, w)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float('nan')
