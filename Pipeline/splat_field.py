"""Build a fixed, untrained set of Gaussian surfels from the calibrated survey."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class InvalidSurvey(ValueError):
    """The optional guide cannot be built from this project's local evidence."""


def survey(root):
    data = json.loads((root / 'raw/scene_survey.json').read_text())
    views = data['views']
    frames = [v['frame'] for v in views]
    if not frames or any(type(f) is not int or not 0 <= f < 144 for f in frames) or frames != sorted(set(frames)):
        raise InvalidSurvey('Expected ordered, distinct source observations.')
    for view in views:
        scale = view['metres_per_depth_unit']
        if not isinstance(scale, (float, int)) or not np.isfinite(scale) or scale <= 0:
            raise InvalidSurvey('Uncalibrated survey depth.')
    for item in data['objects']:
        if item.get('mask') and Path(item['mask']).parent != Path('assets/survey'):
            raise InvalidSurvey('Survey masks must belong to the project.')
    return data


def files(root, data):
    for view in data['views']:
        tag = f"{view['frame']:03d}"
        yield root / f'shot/frames/{tag}.jpg'
        yield root / f'assets/moge_depth_{tag}.npy'
        yield root / f'shot/masks/{tag}.png'
        yield root / f'shot/people/{tag}.png'
    for item in data['objects']:
        if item.get('mask'):
            yield root / item['mask']


def image(path, shape, mode=cv2.IMREAD_GRAYSCALE):
    pixels = cv2.imread(str(path), mode)
    if pixels is None or pixels.shape[:2] != shape:
        raise InvalidSurvey(f'Incorrect image dimensions: {path.name}')
    return pixels


def observe(root, view, objects, scene, pose):
    """Keep one world position per sample. Never put a tracked person into the field."""
    w, h = scene['size']
    lens = scene['focalPixels']
    tag = f"{view['frame']:03d}"
    rgb = image(root / f'shot/frames/{tag}.jpg', (h, w), cv2.IMREAD_COLOR)[:, :, ::-1]
    try:
        z = np.load(root / f'assets/moge_depth_{tag}.npy', allow_pickle=False)
    except (EOFError, ValueError) as exc:
        raise InvalidSurvey(f'Unreadable depth map at frame {tag}.') from exc
    if z.shape != (h, w) or z.dtype.kind != 'f':
        raise InvalidSurvey(f'Incorrect depth map at frame {tag}.')
    z = z.astype(np.float32, copy=False)
    z *= view['metres_per_depth_unit']
    subject = image(root / f'shot/masks/{tag}.png', (h, w))
    crowd = image(root / f'shot/people/{tag}.png', (h, w))
    radius = max(2, round(min(w, h) / 80))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    actor_margin = cv2.dilate(subject, kernel) > 0
    clear = ~actor_margin & (cv2.dilate(crowd, kernel) == 0)
    valid = np.isfinite(z) & (z > .1) & (z < 100)
    actor = z[valid & (subject > 0)]
    if not actor.size or not clear.any():
        return None
    # A surface in front of the actor needs explicit static evidence. This also
    # keeps nearby unlabelled props from turning into a second performance.
    static = np.zeros((h, w), np.uint8)
    flowers = np.zeros_like(static)
    for item in objects:
        if item['frame'] != view['frame'] or not item.get('mask'):
            continue
        x, y, r, b = item['box']
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise InvalidSurvey('Invalid survey crop.')
        mask = image(root / item['mask'], (b - y, r - x))
        dest = flowers if 'flower' in item['label'] or 'floral' in item['label'] else static
        dest[y:b, x:r] |= mask
    up = np.asarray(scene['ground']['normal'], np.float32)
    origin = np.asarray(scene['ground']['point'], np.float32)
    altitude = (pose[:3, 3] - origin) @ up
    u, v, back = pose[:3, :3].T @ up
    incidence = ((np.arange(w, dtype='f') + .5 - w/2) * (u/lens) +
                 (h/2 - .5 - np.arange(h, dtype='f'))[:, None] * (v/lens) - back)
    height = np.where(valid, z, 0) * incidence + altitude
    petals = valid & (flowers > 0)
    floor = valid & ~petals & (np.abs(height) < .14) & (incidence < -.065) & (altitude > .05)
    # Reject depth discontinuities, but preserve thin segmented objects. Blue
    # sky with no finite depth is a distant directional backdrop, not geometry.
    surface = np.where(valid, z, 0)
    continuous = cv2.dilate(surface, None) - cv2.erode(surface, None) < .18 * surface
    background = valid & (height > -.2) & ((static > 0) | (continuous & (z > np.median(actor) * 1.15)))
    # A segmentation mask can stop mid-row in a crowd. A missed guest can
    # even be labelled as the foliage behind them. Keep only the far layer
    # across those sight lines; fitted ground and flowers have separate tests.
    guests = (crowd > 0) & ~actor_margin & valid
    if np.count_nonzero(guests) >= max(16, .002 * w * h):
        rows = guests.any(axis=1).astype('uint8')[:, None]
        occupied = cv2.dilate(rows, np.ones((4 * radius + 1, 1), np.uint8)) > 0
        background &= ~occupied | (z > 1.5 * np.median(z[guests]))
    sky = np.isnan(z) & (incidence > -.07) & (cv2.subtract(rgb[:, :, 2], rgb[:, :, 0]) > 17) & (rgb[:, :, 2] > 100)
    labels = np.select([petals, floor, background | sky], [3, 2, 1], 0).astype('uint8')
    labels[~clear] = 0
    z[floor] = -altitude / incidence[floor]
    z[sky] = 105.
    return rgb, z, labels


def novel(points, previous, lens, size, label):
    """Later views fill disocclusions instead of competing for the same surface."""
    w, h = size
    keep = np.ones(len(points), bool)
    for pose, labels, depth in previous:
        indices = np.flatnonzero(keep)
        camera = (points[indices] - pose[:3, 3]) @ pose[:3, :3]
        z = -camera[:, 2]
        xy = camera[:, :2] * np.array([lens, -lens], 'f') / np.maximum(.05, z[:, None])
        x, y = np.floor(xy + np.array([w/2, h/2], 'f')).astype(int).T
        seen = (z > .05) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        u, v = x[seen], y[seen]
        same = (labels[v, u] == label) & (abs(depth[v, u] - z[seen]) < .25 * z[seen])
        keep[indices[seen][same]] = False
    return keep


def shape(rays, up, radius, layer):
    if layer != 'ground':
        scales = np.repeat((radius * (1.08 if layer == 'flowers' else .86))[:, None], 3, axis=1)
        rotations = np.zeros((len(radius), 4), 'f')
        rotations[:, 3] = 1
    else:
        # A pixel projects to a long footprint along a grazing ground ray.
        cosine = rays @ up
        tangent = rays - cosine[:, None] * up
        lengths = np.linalg.norm(tangent, axis=1)
        vertical = lengths < 1e-5
        tangent[vertical] = np.cross(up, np.eye(3)[np.argmin(abs(up))])
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        axes = np.stack([np.cross(tangent, up), tangent, np.broadcast_to(up, tangent.shape)], axis=2)
        rotations = Rotation.from_matrix(axes).as_quat().astype('f')
        scales = np.stack([radius * .87, radius * .84 / np.maximum(.065, -cosine), radius * .1], axis=1)
    return scales, rotations


def build(root, scene, data, folder):
    """Write only nonempty layers, in the channel order used by ProceduralSplats."""
    poses = np.asarray(next(c['path'] for c in scene['takes'] if c['name'] == 'original'), 'f')
    up = np.asarray(scene['ground']['normal'], 'f')
    w, h = scene['size']
    lens = scene['focalPixels']
    parts = {'background': [], 'ground': [], 'flowers': []}
    previous = []
    views = data['views']
    # Anchor the appearance in the first view, then fill large gaps before small ones.
    order = dict.fromkeys([0, len(views)//2, len(views)-1, *range(len(views))])
    for i in order:
        view = views[i]
        pose = poses[view['frame']]
        observation = observe(root, view, data['objects'], scene, pose)
        if observation is None:
            continue
        rgb, depth, labels = observation
        for label, layer in enumerate(parts, 1):
            step = max(1, int(np.ceil(max(w, h) / (450 if layer == 'ground' else 640))))
            y, x = np.nonzero(labels[::step, ::step] == label)
            if not len(x):
                continue
            y *= step
            x *= step
            rays = np.column_stack(((x + .5 - w/2) / lens, (h/2 - y - .5) / lens, -np.ones(len(x)))).astype('f')
            rays = rays @ pose[:3, :3].T
            z = depth[y, x]
            points = pose[:3, 3] + rays * z[:, None]
            keep = novel(points, previous, lens, (w, h), label)
            if not keep.any():
                continue
            scales, rotations = shape(rays[keep], up, z[keep] * (step/lens), layer)
            colors = rgb[y[keep], x[keep]].astype('f') / 255
            parts[layer].append((points[keep], scales, colors, rotations))
        previous.append((pose, labels, depth))
    counts = {}
    for layer, groups in parts.items():
        if not groups:
            continue
        counts[layer] = sum(len(g[0]) for g in groups)
        with (folder / f'{layer}.bin').open('wb') as stream:
            for buffers in zip(*groups):
                for values in buffers:
                    if not np.isfinite(values).all():
                        raise InvalidSurvey('Nonfinite Gaussian parameters.')
                    values.astype('<f4', copy=False).tofile(stream)
    return counts
