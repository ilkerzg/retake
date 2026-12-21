"""Fit solid scene components to masked keyframe observations. No network or Blender.

With RETAKE_PROJECT set, writes assets/scene_detail/* and raw/scene_detail.json.
The imported helpers are also used by the SAM placement and cleanup stages.
"""
import json
import os
from pathlib import Path
import re
import struct

import cv2
import numpy as np


def clipped_box(box, width, height):
    """Sanitise Astra's visible pixel bounds; keep far limits exclusive, as in NumPy."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        b = np.array(box, dtype=float)
    except (ValueError, TypeError):
        return None
    if b.shape != (4,) or not np.isfinite(b).all():
        return None
    (x0, y0), (x1, y1) = np.sort(b.reshape(2, 2), axis=0).clip(0, [width, height])
    if x1 <= x0 or y1 <= y0:
        return None
    return [int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))]


def static_object(item):
    words = f"{item['id']} {item.get('label', '')}".replace('_', ' ').lower()
    return not (item.get('moves') or item.get('main_subject') or item['kind'] == 'person' or
                re.search(r'\b(phone|smartphone|eyeglasses|wristwatch|handheld|handbag|worn|held)\b', words))


def identity(item):
    return item.get('already_listed') or item['id']


def source_id(model):
    return model.get('inventory_id') or model['name'].removesuffix(f"_f{model.get('frame', 0)}")


def sam_vertices(glb):
    """Read SAM's single, untransformed mesh in file axes when the Blender dump was pruned.

    Never ignore a node transform or treat an entire scene as one primitive. More complex
    imports must go through dump_glbs.py, which handles the general glTF case.
    """
    with open(glb, 'rb') as stream:
        magic, version, _, length, kind = struct.unpack('<4sIII4s', stream.read(20))
        if (magic, version, kind) != (b'glTF', 2, b'JSON'):
            raise ValueError(f'Not a GLB 2 file: {glb}')
        doc = json.loads(stream.read(length))
        _, binary = struct.unpack('<I4s', stream.read(8))
        offset = stream.tell()
    nodes = doc['nodes']
    if (binary != b'BIN\0' or len(nodes) != 1 or nodes[0].get('mesh') != 0 or
            {'translation', 'rotation', 'scale', 'matrix'} & nodes[0].keys() or
            len(doc['meshes'][0]['primitives']) != 1):
        raise ValueError(f'Run dump_glbs.py for multi-part or transformed mesh: {glb}')
    position = doc['meshes'][0]['primitives'][0]['attributes']['POSITION']
    acc = doc['accessors'][position]
    if acc['type'] != 'VEC3' or acc['componentType'] != 5126 or 'sparse' in acc or 'bufferView' not in acc:
        raise ValueError(f'Run dump_glbs.py for encoded positions: {glb}')
    view = doc['bufferViews'][acc['bufferView']]
    stride = view.get('byteStride', 12)
    offset += view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    return np.ndarray((acc['count'], 3), '<f4', np.memmap(glb, mode='r'), offset, (stride, 4))


def read_json(path):
    return json.loads(path.read_text())


def unit(v):
    return v / np.linalg.norm(v)


UP = np.array([0., 1., 0.])


def basis(front):
    """Local right, up, front, expressed as columns in the ground frame."""
    right = unit(np.cross(UP, front))
    return np.column_stack((right, UP, np.cross(right, UP)))


class Observation:
    def __init__(self, item):
        self.key = identity(item)
        self.words = set(re.findall(r'[a-z]+', (self.key + ' ' + item.get('label', '')).lower()))
        self.views = []
        self.rgb = []

    def finish(self):
        # Prefer the well-scaled first frame. Later views contribute hidden surfaces;
        # don't merge a wholly different depth layer into a good observation.
        seed = self.views[0][2]
        centre = np.median(seed, axis=0)
        radius = np.linalg.norm(np.ptp(np.percentile(seed, [5, 95], axis=0), axis=0))
        self.used = [v for v in self.views if np.linalg.norm(np.median(v[2], axis=0) - centre)
                     < max(0.12, radius, 0.2 * np.linalg.norm(centre))]
        self.points = np.concatenate([v[2] for v in self.used])
        self.centre = np.median(self.points, axis=0)
        self.low, self.high = np.percentile(self.points, [5, 95], axis=0)
        self.colour = None
        if self.rgb:
            srgb = np.median(self.rgb, axis=0) / 255.
            self.colour = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)

    def report(self):
        return {'views': [{'frame': k, 'box': b, 'samples': len(p)} for k, b, p in self.used],
                'centre_ground_m': self.centre.round(4).tolist(),
                'extent_5_95_m': (self.high - self.low).round(4).tolist()}


def observe(scene, world, shot, path):
    observations = {}
    w, h = world['size']
    f = world['focalPixels']
    original = next((t['path'] for t in shot['takes'] if t['name'] == 'original'), [])
    for i, k in enumerate(path.get('keys', [])):
        inventory = scene.root / f'inventory_{k:03d}.json'
        if not inventory.exists():
            continue
        depth_file = scene.root / f'assets/moge_depth_{k:03d}.npy'
        if not depth_file.exists() or k >= len(original):
            scene.skipped.append(f'Frame {k}: missing original camera or depth')
            continue
        mask = np.zeros((h, w), np.uint8)
        have_mask = False
        for folder in ('people', 'masks'):
            file = scene.root / f'shot/{folder}/{k:03d}.png'
            if file.exists():
                mask |= cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
                have_mask = True
        entries = read_json(inventory)['objects']
        if not have_mask and any(o['kind'] == 'person' for o in entries):
            scene.skipped.append(f'Frame {k}: no body exclusion mask')
            continue
        z = np.load(depth_file, mmap_mode='r')
        if z.shape != mask.shape:
            scene.skipped.append(f'Frame {k}: depth and image sizes differ')
            continue
        valid = (cv2.dilate(mask, np.ones((13, 13), np.uint8)) == 0) & np.isfinite(z) & (z > 0)
        scale = world['metresPerMogeMetre'] * f / path['focal_by_frame'][i] / path['depth_scale'][i]
        cam = np.array(original[k])
        rotation = cam[:3, :3].T @ scene.axes
        origin = (cam[:3, 3] - scene.origin) @ scene.axes
        jpg = scene.root / f'shot/frames/{k:03d}.jpg'
        image = cv2.imread(str(jpg)) if jpg.exists() else None
        for item in entries:
            b = clipped_box(item.get('box'), w, h)
            if not b or not static_object(item):
                continue
            x0, y0, x1, y1 = b
            step = max(1, int(np.sqrt((x1 - x0) * (y1 - y0) / 8000)))
            y, x = np.nonzero(valid[y0:y1:step, x0:x1:step])
            if len(x) < 35:
                continue
            x = x0 + x * step
            y = y0 + y * step
            d = z[y, x] * scale
            points = np.column_stack(((x + .5 - w / 2) * d / f, (h / 2 - y - .5) * d / f, -d)) @ rotation + origin
            key = identity(item)
            if key not in observations:
                observations[key] = Observation(item)
            obs = observations[key]
            obs.views.append((k, b, points))
            if image is not None:
                obs.rgb.append(np.median(image[y, x, ::-1], axis=0))
        if k == 0 and image is not None:
            scene.paving = pavement_joints(image, valid, origin, rotation, f)
    for obs in observations.values():
        obs.finish()
    return observations


def pavement_joints(image, valid, origin, rotation, f):
    """Ground-plane endpoints of uninterrupted, measured lines in the lower frame."""
    h, w = valid.shape
    edges = cv2.Canny(image, 22, 55)
    edges[:h // 2] = 0
    edges[~valid] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 30, minLineLength=w / 10, maxLineGap=6)
    if lines is None:
        return []
    x, y = lines.reshape(-1, 2).T
    rays = np.column_stack(((x - w / 2) / f, (h / 2 - y) / f, -np.ones(len(x)))) @ rotation
    down = (rays[:, 1].reshape(-1, 2) < -.05).all(axis=1)
    rays = rays.reshape(-1, 2, 3)[down]
    return origin - rays * (origin[1] / rays[:, :, 1:2])


# Split vertices at each hard edge: the worker smooth-shades every PLY it imports.
CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
QUADS = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 4, 7, 3],
                  [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2]])
TRIS = np.array([[0, 1, 2], [0, 2, 3]])


class Solid:
    def __init__(self):
        self.quads = []

    def box(self, x0, x1, y0, y1, z0, z1):
        if min(x1 - x0, y1 - y0, z1 - z0) > 1e-5:
            self.quads.append((CORNERS * [x1 - x0, y1 - y0, z1 - z0] + [x0, y0, z0])[QUADS])

    def ring(self, x, z, profile, sides=32):
        """Turn a closed radial section around the vertical through (x, z)."""
        angle = np.arange(sides) * (-2 * np.pi / sides)
        rings = [np.column_stack((x + r * np.cos(angle), np.full(sides, y), z + r * np.sin(angle)))
                 for r, y in profile]
        for lower, upper in zip(rings, rings[1:] + rings[:1]):
            self.quads.append(np.stack((lower, np.roll(lower, -1, axis=0),
                                        np.roll(upper, -1, axis=0), upper), axis=1))

    def frame(self, left, right, bottom, top, front, width, depth, sill=True):
        self.box(left, left + width, bottom, top, front, front + depth)
        self.box(right - width, right, bottom, top, front, front + depth)
        self.box(left + width, right - width, top - width, top, front, front + depth)
        if sill:
            self.box(left + width, right - width, bottom, bottom + width, front, front + depth)


class Scene:
    def __init__(self, root, world, shot):
        self.root = root
        self.folder = root / 'assets/scene_detail'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.width = world['size'][0]
        self.origin = np.array(world['ground']['point'])
        normal = unit(np.array(world['ground']['normal']))
        right = unit(np.cross(normal, [0, 0, 1]))
        self.axes = np.column_stack((right, normal, np.cross(right, normal)))
        self.models = shot.get('models', [])
        self.meshes, self.details, self.skipped, self.paving = [], [], [], []
        self.replace = set()

    def model_points(self, model):
        m = np.asarray(model['matrix'])
        v = sam_vertices(model['glb'])
        return v @ (m[:3, :3].T @ self.axes) + (m[:3, 3] - self.origin) @ self.axes

    def indexed(self, key, vertices, faces, assumption, kind='built'):
        """Write a smooth indexed solid in ground coordinates, preserving shared vertices."""
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError(f'{key}: invalid indexed mesh')
        name = 'detail_' + re.sub('[^a-zA-Z0-9_-]', '_', key)
        bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        path = self.folder / f'{name}.ply'
        records = np.empty(len(faces), dtype=[('count', 'u1'), ('corners', '<i4', 3)])
        records['count'] = 3
        records['corners'] = faces
        with path.open('wb') as stream:
            stream.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n'
                          'property float x\nproperty float y\nproperty float z\n'
                          f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n').encode('ascii'))
            (vertices @ self.axes.T + self.origin).astype('<f4').tofile(stream)
            records.tofile(stream)
        self.meshes.append({'name': name, 'ply': str(path), 'class': kind})
        self.details.append({'name': name, 'source': key, 'assumption': assumption,
                             'triangles': len(faces), 'bounds_ground_m': bounds.round(4).tolist()})

    def emit(self, obs, part, solid, assumption, axes=None, kind='built', replaces=True):
        if not solid.quads:
            return
        name = 'detail_' + re.sub('[^a-zA-Z0-9_-]', '_', obs.key) + '_' + part
        quads = np.concatenate(solid.quads)
        if axes is not None and np.linalg.det(axes) < 0:
            quads = quads[:, ::-1]
        vertices = quads.reshape(-1, 3)
        if axes is not None:
            vertices = vertices @ axes.T
        bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        vertices = (vertices @ self.axes.T + self.origin).astype('<f4')
        faces = np.empty(len(quads) * 2, dtype=[('size', 'u1'), ('indices', '<i4', 3)])
        faces['size'] = 3
        faces['indices'] = (TRIS + 4 * np.arange(len(quads))[:, None, None]).reshape(-1, 3)
        file = self.folder / f'{name}.ply'
        with file.open('wb') as stream:
            stream.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n'
                          'property float x\nproperty float y\nproperty float z\n'
                          f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n').encode('ascii'))
            vertices.tofile(stream)
            faces.tofile(stream)
        mesh = {'name': name, 'ply': str(file), 'class': kind}
        if obs.colour is not None:
            paint = file.with_suffix('.npy')
            np.save(paint, np.broadcast_to(obs.colour.astype(np.float32), vertices.shape))
            mesh['colours'] = str(paint)
        self.meshes.append(mesh)
        self.details.append({'name': name, 'source': obs.key, 'assumption': assumption,
                             'triangles': len(faces), 'bounds_ground_m': bounds.round(4).tolist()})
        if replaces:
            self.replace.update(m['name'] for m in self.models if source_id(m) == obs.key)


def masonry(solid, left, right, low, high, front, side=False):
    """Staggered brick headers backed by the continuous mortar core of the wall."""
    width, course, gap = .205, .069, .006
    for row, y in enumerate(np.arange(low, high, course)):
        for x in np.arange(left - (row % 2) * width / 2, right, width):
            a, b = max(left, x) + gap / 2, min(right, x + width) - gap / 2
            c, d = y + gap / 2, min(high, y + course) - gap / 2
            if side:
                solid.box(front - gap, front, c, d, a, b)
            else:
                solid.box(a, b, c, d, front, front + gap)


def street(scene, items):
    """Fit a shared street axis from independent observations of successive glazing bays."""
    panes = [o for o in items if 'window' in o.words and o.words & {'glass', 'glazing', 'storefront'}
             and not o.words & {'frame', 'surround', 'mullion'}]
    uprights = [o for o in items if 'mullion' in o.words or {'window', 'frame'} <= o.words]
    if not panes:
        return set()
    centres = np.array([o.centre for o in panes + uprights])
    centres[:, 1] = 0
    if len(centres) < 2 or np.ptp(centres[:, 2]) < .6:
        return set()
    along = np.linalg.svd(centres - centres.mean(0), full_matrices=False)[2][0]
    if abs(along[2]) < .65:
        return set()  # a front-facing window is not a row receding along a street
    axes = basis(along * np.sign(along[2]))
    x, _, z = axes.T
    plane = float(np.median(centres @ x))
    # The camera sees the outside of the facade. Mirror the local lateral coordinate if needed.
    if abs(plane) < .035:
        return set()
    if plane < 0:
        axes[:, 0] *= -1
        plane = -plane
    select = lambda words: next((o for o in items if o.words & words), None)
    base = next((o for o in items if o.words & {'plinth', 'base', 'sill'}
                 and not o.words & {'projection', 'inset'}), None)
    jamb = select({'surround', 'jamb'})
    wall = next((o for o in items if 'wall' in o.words and not o.words & {'vent', 'picture', 'light'}), None)
    pier = select({'pier', 'column'})
    facade = select({'facade'})
    awning = select({'awning', 'canopy'})
    curb = select({'curb', 'kerb'})
    if not base or not jamb or not wall:
        return set()
    # Use the near physical corner, not the centre of the long, foreshortened wall box.
    front = np.median(wall.points @ z)
    near = max(o.centre @ z for o in uprights or panes)
    far = min(np.percentile(o.points @ z, 8) for o in panes)
    if near >= front - .12 or far >= near - .4:
        return set()
    bottom = np.median([np.percentile(o.points[:, 1], 6) for o in panes + uprights])
    height = max(o.high[1] for o in panes)
    if bottom < .1 or height - bottom < .45:
        return set()
    pitch = (near - far) / len(panes)
    thickness = .16
    masonry_note = 'Closed masonry core to ground; nominal 205 × 69 mm running bond, 6 mm recessed joints.'
    # The jamb, plinth and returns are adjacent solids, not full walls behind other full walls.
    plinth = Solid()
    plinth.box(plane, plane + thickness, 0, bottom - .04, far, front)
    plinth.box(plane - .035, plane + thickness, bottom - .04, bottom, far, near)
    masonry(plinth, far, front, 0, bottom - .04, plane, side=True)
    scene.emit(base, 'plinth_and_sill', plinth, masonry_note, axes)
    surround = Solid()
    surround.box(plane, plane + thickness, bottom, height, near, front)
    masonry(surround, near, front, bottom, height, plane, side=True)
    scene.emit(jamb, 'jamb', surround, masonry_note, axes)

    # Snap each divider once. A clipped observation of a divider near a known one is not a new bay.
    boundaries = [near]
    dividers = [max(uprights, key=lambda o: o.centre @ z)] if uprights else [jamb]
    for divider in sorted(uprights, key=lambda o: ('segment' in o.words, -o.centre @ z)):
        at = divider.centre @ z
        if boundaries[-1] - at > .42 * pitch and at > far + .25 * pitch:
            boundaries.append(at)
            dividers.append(divider)
        elif divider not in dividers:
            scene.replace.update(m['name'] for m in scene.models if source_id(m) == divider.key)
    boundaries.append(far)
    for i, (back, end) in enumerate(zip(boundaries[1:], boundaries)):
        pane = min(panes, key=lambda o: abs(o.centre @ z - (end + back) / 2))
        glazing = Solid()
        glazing.box(plane + .045, plane + .065, bottom + .05, height - .05, back + .035, end - .035)
        glazing.box(plane, plane + .095, bottom, bottom + .05, back + .035, end - .035)
        glazing.box(plane, plane + .095, height - .05, height, back + .035, end - .035)
        scene.emit(pane, f'bay_{i}', glazing, 'Solid inset glazing and rails between measured divisions; shared sill height.', axes)
    for i, (at, divider) in enumerate(zip(boundaries, dividers + [panes[-1]])):
        upright = Solid()
        a = at - .035 if i < len(boundaries) - 1 else at
        b = at + .035 if i else at
        upright.box(plane - .025, plane + .095, bottom, height, a, b)
        upright.box(plane - .04, plane - .025, bottom, height, a + .008, b - .008)
        scene.emit(divider, f'mullion_{i}', upright, 'Extruded metal stile with raised central cap at bay edge.', axes)
    end_wall = np.percentile(wall.points @ x, 97)
    if pier:
        end_wall = max(end_wall, np.percentile(pier.points @ x, 5))
    end_wall = max(end_wall, plane + thickness)
    reveal = Solid()
    reveal.box(plane + thickness, end_wall, 0, height, front - thickness, front)
    masonry(reveal, plane, end_wall, 0, height, front)
    scene.emit(wall, 'return', reveal, masonry_note, axes)
    if pier:
        outside = np.percentile(pier.points @ x, 97)
        edge = np.median(pier.points @ z)
        if outside > end_wall + .05 and edge > front + .05:
            column = Solid()
            # A cropped pier continues past its measured edge; do not stop at the crop.
            if any(b[2] == scene.width if axes[0, 0] > 0 else b[0] == 0 for _, b, _ in pier.used):
                outside += max(outside - end_wall, pitch * 1.5)
            column.box(end_wall, outside, 0, height, front - thickness, edge)
            masonry(column, end_wall, outside, 0, height, edge)
            masonry(column, front + .006, edge, 0, height, end_wall, side=True)
            scene.emit(pier, 'pier', column, masonry_note + ' Cropped side continued using the measured glazing module.', axes)
    if facade:
        last = min(facade.centre @ z, far - .1)
        if awning:
            last = min(last, awning.centre @ z - pitch / 2)
        continuation = Solid()
        continuation.box(plane, plane + thickness, 0, height, last, far)
        scene.emit(facade, 'continuation', continuation, 'Receding facade follows the measured glazing axis.', axes)
        if awning and last < awning.centre @ z < far:
            at = awning.centre @ z
            outer = np.percentile(awning.points @ x, 35)
            low = np.percentile(awning.points[:, 1], 15)
            high = min(height, np.median(awning.points[:, 1]) + .25)
            if outer < plane - .08 and high > low + .12:
                canopy = Solid()
                canopy.box(outer, plane, high - .05, high, at - pitch * .4, at + pitch * .4)
                # Shear the closed roof down to the observed leading edge.
                roof = canopy.quads[0]
                roof[:, :, 1] -= (plane - roof[:, :, 0]) * (high - low - .1) / (plane - outer)
                canopy.box(outer, outer + .035, low, low + .05, at - pitch * .4, at + pitch * .4)
                scene.emit(awning, 'canopy', canopy, 'Sloped canopy and hanging valance anchored to the far facade.', axes)
    for o in items:
        if not o.words & {'inset', 'projection', 'vent', 'fitting'}:
            continue
        at = o.centre @ z
        if far < at < front and .02 < o.centre[1] < bottom - .04 and abs(o.centre @ x - plane) < .2:
            fitting = Solid()
            r = min((o.high[1] - o.low[1]) / 2, .07)
            fitting.box(plane - .045, plane - .006, o.centre[1] - r, o.centre[1] + r, at - r, at + r)
            scene.emit(o, 'fitting', fitting, 'Mounted on the plinth; square footprint inferred from its visible height.', axes)
    if curb:
        side = np.median(curb.points @ x)
        stop = curb.centre @ z
        if side < plane - .5 and stop < front:
            joints = []
            for line in scene.paving:
                a, b = line @ axes
                at = (a[2] + b[2]) / 2
                if (abs(a[2] - b[2]) < .06 and side < (a[0] + b[0]) / 2 < plane
                        and stop < at < front and all(abs(old - at) > .15 for old in joints)):
                    joints.append(at)
            end = front
            divisions = sorted(joints)
            if len(joints) >= 2:
                # The near pavement runs out of the source frame, not into a cliff.
                # Continue its observed module through the camera's ground footprint.
                spacing = float(np.median(np.diff(divisions)))
                if .4 <= spacing <= 3:
                    end = max(front, spacing)
                    divisions.extend(np.arange(divisions[-1] + spacing, end, spacing))
            boundary = Solid()
            boundary.box(side - .1, side, 0, .05, stop, end)
            scene.emit(curb, 'edge', boundary, 'Curb continued parallel to the measured storefront and paving.', axes)
            if divisions:
                paving = Solid()
                cuts = [stop, *divisions, end]
                for a, b in zip(cuts, cuts[1:]):
                    paving.box(side, plane - .006, 0, .004, a + .004, b - .004)
                    if b > front:
                        paving.box(plane - .006, end_wall, 0, .004, max(a + .004, front + .006), b - .004)
                scene.emit(curb, 'pavement', paving,
                           f'{len(joints)} measured joints; near spacing extrapolated where consistent, 4 mm above ground.', axes)
    return {wall, jamb, base, pier, facade}


def wall_fit(obs):
    """RANSAC a vertical plane in the ground footprint, rejecting foreground furniture."""
    points = obs.used[0][2]
    sample = points[:, [0, 2]]
    tolerance = .025 + .012 * np.linalg.norm(obs.centre[[0, 2]])
    best = np.empty((0, 2))
    for a, b in np.random.default_rng(7).choice(sample, (120, 2)):
        d = b - a
        if np.linalg.norm(d) < .15:
            continue
        n = unit(np.array([-d[1], d[0]]))
        if abs(a @ n) < .35 * np.linalg.norm(a):
            continue
        inside = sample[np.abs((sample - a) @ n) < tolerance]
        if len(inside) > len(best):
            best = inside
    if len(best) < .4 * len(sample):
        return None
    n = np.linalg.svd(best - best.mean(0), full_matrices=False)[2][-1]
    n *= np.sign(-best.mean(0) @ n)
    if not n.any():
        return None
    axes = basis([n[0], 0, n[1]])
    plane = np.median(best @ n)
    aligned = obs.points @ axes
    band = aligned[np.abs(aligned[:, 2] - plane) < tolerance * 1.5]
    if len(band) < 30:
        return None
    low, high = np.percentile(band, [2, 98], axis=0)
    if high[0] - low[0] < .2 or high[1] - low[1] < .25:
        return None
    return {'obs': obs, 'axes': axes, 'front': plane, 'left': low[0], 'right': high[0],
            'top': high[1], 'fittings': [], 'support': round(len(best) / len(sample), 3)}


def fixtures(scene, wall, door, opening):
    """Use the fitted structural plane as backing for each measured fitting."""
    axes = wall['axes']
    for o, low, high in wall['fittings']:
        front = wall['front']
        if o == door:
            continue
        a, y0 = low[:2]
        b, y1 = high[:2]
        if door and y0 < opening[2] and b > opening[0] and a < opening[1]:
            if a < opening[0]:
                b = opening[0]
            elif b > opening[1]:
                a = opening[1]
            else:
                continue
        span = min(b - a, y1 - y0)
        if span <= .025:
            continue
        x = (a + b) / 2
        y = (y0 + y1) / 2
        fitting = Solid()
        if o.words & {'picture', 'painting', 'portrait'}:
            width = min(.024, span * .12)
            fitting.frame(a, b, y0, y1, front, width, .03)
            fitting.box(a + width, b - width, y0 + width, y1 - width, front, front + .012)
            reason = 'Four raised frame rails with a recessed solid panel on the measured wall.'
        elif 'shelf' in o.words:
            y = y0 + .021
            fitting.box(a, b, y - .021, y + .021, front, front + min(.2, (b - a) / 4))
            reason = 'Thin ledge extruded from wall at lower edge of measured shelf band.'
        elif o.words & {'lamp', 'light'}:
            r = span * .36
            fitting.box(x - .025, x + .025, y - .025, y + .025, front, front + .07)
            fitting.ring(x, front + r + .07,
                         [(r, y0), (.85*r, y1), (.85*r - .005, y1), (r - .005, y0)])
            # A tapered shade has a smaller radius at its centre than at the bottom.
            fitting.box(x - .015, x + .015, y - .012, y + .012, front + .07, front + .07 + .1*r)
            reason = 'Measured fixture bounds; inferred wall bracket and hollow tapered shade.'
        elif 'lights' in o.words and o.views[0][0] == 0:
            # Only draw bulbs for actual isolated highlights in the listed strand.
            jpg = scene.root / 'shot/frames/000.jpg'
            if not jpg.exists():
                continue
            x0, top, x1, bottom = o.views[0][1]
            frame = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)[top:bottom, x0:x1]
            mask = scene.root / 'shot/people/000.png'
            if mask.exists():
                frame[cv2.imread(str(mask), 0)[top:bottom, x0:x1] > 0] = 0
            threshold = max(145, np.percentile(frame, 97))
            _, _, stats, centres = cv2.connectedComponentsWithStats((frame > threshold).astype(np.uint8))
            bulbs = [(u, v) for (_, _, w, h, area), (u, v) in zip(stats[1:], centres[1:])
                     if 6 <= area <= frame.size * .025 and max(w, h) < min(frame.shape) * .35]
            if len(bulbs) < 2:
                continue
            # Mount the cord outboard of picture frames, supported at its ends.
            fitting.box(a, a + .01, y - .01, y + .01, front, front + .04)
            fitting.box(b - .01, b, y - .01, y + .01, front, front + .04)
            front += .04
            fitting.box(a, b, y - .005, y + .005, front, front + .012)
            for u, v in bulbs:
                pos = a + (b - a) * u / (x1 - x0)
                level = y1 - (y1 - y0) * v / (bottom - top)
                fitting.box(pos - .004, pos + .004, min(level, y) - .002, max(level, y) + .002,
                            front + .012, front + .02)
                fitting.box(pos - .014, pos + .014, level - .014, level + .014, front + .02, front + .046)
            reason = f'{len(bulbs)} visible light peaks mapped to the wall band; straight supporting wire.'
        else:
            continue
        scene.emit(o, 'wall_mount', fitting, reason, axes)


def ceiling(scene, fitted, vent, height):
    """A solid overhead span supported by the measured walls, with a recessed grille."""
    a, _, c = vent.low
    b, _, d = vent.high
    if min(b - a, d - c) < .06:
        return
    corners = [w['axes'] @ [x, 0, w['front'] - t] for w in fitted
               for x in w['span'] for t in (0, .15)]
    corners.extend([x, 0, z] for x in (a, b) for z in (c, d))
    plan = cv2.convexHull(np.array(corners, np.float32)[:, [0, 2]], clockwise=True).reshape(-1, 2)
    ring = np.column_stack((plan[:, 0], np.full(len(plan), height), plan[:, 1]))
    centre = ring.mean(axis=0)
    slab = Solid()
    for i, vertex in enumerate(ring):
        following = ring[(i + 1) % len(ring)]
        patch = np.array([vertex, (vertex + following) / 2, centre, (vertex + ring[i - 1]) / 2])
        slab.quads.append(np.array([patch[::-1], patch + .1 * UP,
                                    [vertex, following, following + .1 * UP, vertex + .1 * UP]]))
    scene.emit(fitted[0]['obs'], 'ceiling', slab, 'Overhead span bounded by wall ends and measured ceiling fixture.')
    grille = Solid()
    lip = min(height - .035, vent.centre[1])
    rim = min(.03, (b - a) * .1, (d - c) * .1)
    grille.box(a, b, lip + rim, height, c, d)
    grille.box(a, a + rim, lip, lip + rim, c, d)
    grille.box(b - rim, b, lip, lip + rim, c, d)
    grille.box(a + rim, b - rim, lip, lip + rim, c, c + rim)
    grille.box(a + rim, b - rim, lip, lip + rim, d - rim, d)
    for z in np.arange(c + rim * 1.5, d - rim * 1.5, rim):
        grille.box(a + rim, b - rim, lip + .005, lip + rim, z, z + .25 * rim)
    scene.emit(vent, 'grille', grille, 'Vent rim and slats fitted to observed footprint; duct joins ceiling.')


def walls(scene, items):
    mounting = {'lamp', 'picture', 'painting', 'portrait', 'door', 'doorway', 'shelf', 'light', 'lights'}
    fitted = []
    for o in items:
        if 'wall' in o.words and not o.words & (mounting | {'vent', 'clock', 'sign'}):
            wall = wall_fit(o)
            if wall is None:
                scene.skipped.append(f'{o.key}: insufficient planar support')
            else:
                fitted.append(wall)
    if not fitted:
        return
    for o in items:
        if not o.words & mounting:
            continue
        # Use physical proximity to the finite wall, not a substring such as 'left'.
        candidates = []
        for wall in fitted:
            points = o.used[0][2] @ wall['axes']
            delta = np.abs(points[:, 2] - wall['front'])
            band = points[delta < .32]
            if len(band) < .4 * len(points):
                continue
            low, high = np.percentile(band, [5, 95], axis=0)
            distance = max(0, wall['left'] - high[0], low[0] - wall['right'])
            if distance < .3:
                candidates.append((np.median(delta) + distance, wall, low, high))
        if candidates:
            _, wall, low, high = min(candidates, key=lambda c: c[0])
            wall['fittings'].append((o, low, high))
            wall['left'] = min(wall['left'], low[0] - .035)
            wall['right'] = max(wall['right'], high[0] + .035)
            wall['top'] = max(wall['top'], high[1])
    height = max(wall['top'] for wall in fitted) + .08
    for wall in fitted:
        obs, axes, front = wall['obs'], wall['axes'], wall['front']
        left, right = wall['left'], wall['right']
        width = right - left
        if any(b[0] == 0 for _, b, _ in obs.used):
            left -= width
        if any(b[2] == scene.width for _, b, _ in obs.used):
            right += width
        wall['span'] = (left, right)
        solid = Solid()
        door, opening = None, None
        for o, low, high in wall['fittings']:
            if not o.words & {'door', 'doorway'}:
                continue
            a, b, h = low[0], high[0], high[1]
            if any(box[2] == scene.width for _, box, _ in o.used):
                b = min(right - .04, b + (b - a))
            if b - a < .16 or h < .5:
                continue
            door, opening = o, (a, b, h)
            solid.box(left, a, 0, height, front - .15, front)
            solid.box(b, right, 0, height, front - .15, front)
            solid.box(a, b, h, height, front - .15, front)
            frame = Solid()
            frame.frame(a, b, 0, h, front - .15, .04, .185, sill=False)
            scene.emit(o, 'jambs', frame, 'Open passage; full-depth jambs and lintel, hidden base down to floor.', axes)
            break
        if not door:
            solid.box(left, right, 0, height, front - .15, front)
        scene.emit(obs, 'wall', solid,
                   f"Vertical plane ({wall['support']:.0%} inliers); 150 mm thick, cropped sides continued one observed span.", axes)
        fixtures(scene, wall, door, opening)
    vent = next((o for o in items if {'ceiling', 'vent'} <= o.words), None)
    if vent and len(fitted) >= 2 and height * .75 < vent.centre[1] < height * 1.1:
        ceiling(scene, fitted, vent, height)
    if len(fitted) == 2:
        # Join the closest unobserved ends only when two adjacent faces bound a short gap.
        ends = [[w['axes'] @ [w[key], 0, w['front']] for key in ('left', 'right')] for w in fitted]
        distance, a, b = min(((np.linalg.norm(b - a), a, b) for a in ends[0] for b in ends[1]), key=lambda t: t[0])
        if .05 < distance < 1.5 * sum(w['right'] - w['left'] for w in fitted):
            axes = basis(np.cross(b - a, UP))
            if a @ axes[:, 2] > 0:
                axes = basis(-axes[:, 2])
            back = Solid()
            left, right = sorted([a @ axes[:, 0], b @ axes[:, 0]])
            front = a @ axes[:, 2]
            back.box(left, right, 0, height, front - .15, front)
            scene.emit(fitted[0]['obs'], 'connecting_return', back,
                       'Hidden return inferred between the closest ends of two measured walls.', axes)
    if vent and len(fitted) >= 2 and height * .75 < vent.centre[1] < height * 1.1:
        # Coverage extends at least as far as the calibrated camera. Terminating
        # an interior at the image crop turns every lateral shot into open sky.
        endpoints = np.array([w['axes'] @ [s, 0, w['front']] for w in fitted for s in w['span']])
        lo, hi = endpoints.min(axis=0), endpoints.max(axis=0)
        left, right = min(lo[0], -1.5) - .08, max(hi[0], 1.5) + .08
        back, front = min(lo[2], -1.) - .18, max(hi[2], 1.5)
        room = Solid()
        room.box(left - .12, left, 0, height, back, front)
        room.box(right, right + .12, 0, height, back, front)
        room.box(left, right, 0, height, back - .12, back)
        room.box(left, right, 0, height, front, front + .12)
        room.box(left - .12, right + .12, height + .005, height + .12, back - .12, front + .12)
        for side in (left, right - .035):
            room.box(side, side + .035, 0, .115, back, front)
            room.box(side, side + .035, height - .14, height, back, front)
        scene.emit(fitted[0]['obs'], 'room_envelope', room,
                   'Unobserved outer returns and ceiling inferred from the wall extents and camera footprint.', replaces=False)
        scene.meshes[-1]['enclosure'] = True


def settings(scene, pieces, top, left, right, back, front):
    """Keep shallow items on the measured top; a crop is not a floating tabletop."""
    napkins = []
    for o in sorted(pieces, key=lambda p: 'napkin' not in p.words):
        x, _, z = np.median(o.used[0][2], axis=0)
        item = Solid()
        r = min(.05, max(.018, (o.high[0] - o.low[0]) / 2))
        x, z = np.clip(x, left + r, right - r), np.clip(z, back + r, front - r)
        if 'napkin' in o.words:
            a, b = max(back, z - .075), min(front, z + .045)
            napkins.append((x - r, x + r, a, b))
            item.box(x - r, x + r, top, top + .003, a, b)
            item.box(x - r, x - r * .7, top + .003, top + .005, a, b)
            reason = 'Folded napkin placed flat on the table; hidden end continued to the crop.'
        elif 'glass' in o.words or 'tumbler' in o.words:
            y = top + (.003 if any(a <= x <= b and c <= z <= d for a, b, c, d in napkins) else 0)
            lip = max(y + r, o.high[1])
            item.ring(x, z, [(.86*r, y), (r, lip), (r - .003, lip), (.86*r - .003, y + .006),
                             (.001, y + .006), (.001, y)])
            reason = 'Hollow tumbler on measured table, visible rim height and estimated wall thickness.'
        elif 'plate' in o.words:
            item.ring(x, z, [(.6*r, top), (r, top + .011), (r, top + .015),
                             (.6*r, top + .004), (.001, top + .004), (.001, top)])
            reason = 'Shallow raised ceramic rim; cropped diameter inferred from the visible arc.'
        elif o.words & {'cutlery', 'utensil', 'knife', 'fork'}:
            y = top + (.003 if any(a <= x <= b and c <= z <= d for a, b, c, d in napkins) else 0)
            item.box(x - .005, x + .005, y, y + .004, z - .035, min(front, z + .05))
            reason = 'Only the observed metal handle; utensil head is out of frame.'
        else:
            continue
        scene.emit(o, 'setting', item, reason)


def tables(scene, items):
    contents = {'glass', 'tumbler', 'napkin', 'plate', 'cutlery', 'fork', 'knife', 'utensil'}
    candidates = [o for o in items if 'table' in o.words and not o.words & contents]
    mounted = set()
    for o in candidates:
        points = o.used[0][2]
        # Prefer the first calibrated frame to the noisier scale of tiny later crops.
        top = np.median(points[:, 1])
        patch = points[np.abs(points[:, 1] - top) < .045]
        if len(patch) < len(points) * .25 or not .28 <= top <= 1.3:
            scene.skipped.append(f'{o.key}: no reliable horizontal support')
            continue
        low, high = np.percentile(patch, [3, 97], axis=0)
        if high[0] - low[0] < .08:
            continue
        pieces = [p for p in items if p not in mounted and p.words & contents and not p.words & {'window', 'door'}
                  and abs(p.centre[1] - top) < .18 and low[0] - .12 < p.centre[0] < high[0] + .12
                  and low[2] - .12 < p.centre[2] < high[2] + .12]
        left, right = low[0], high[0]
        back, front = low[2], high[2]
        for p in pieces:
            # Never extend the top to a seat visible through a partially cropped place setting.
            patch = p.used[0][2]
            layer = patch[np.abs(patch[:, 1] - top) < .1]
            if len(layer):
                lo, hi = np.percentile(layer, [5, 95], axis=0)
                left, right = min(left, lo[0]), max(right, hi[0])
                back, front = min(back, lo[2]), max(front, hi[2])
        left, right = left - .035, right + .035
        back -= .015
        front = max(front + .035, back + .65 * (right - left))
        for model in scene.models:
            seat = next((s for s in items if s.key == source_id(model) and s.words & {'seating', 'booth', 'chair'}), None)
            if not seat or not os.path.isfile(model['glb']):
                continue
            low_bound, high_bound = np.asarray(model['bounds'])
            corners = (low_bound + CORNERS * (high_bound - low_bound) - scene.origin) @ scene.axes
            a, b = corners.min(0), corners.max(0)
            if b[0] < left or a[0] > right or b[2] < back or a[2] > front:
                continue
            if (a[2] + b[2]) / 2 < (front + back) / 2:
                depth = front - back
                back = b[2] + .015
                front = back + depth
        solid = Solid()
        solid.box(left, right, top - .03, top, back, front)
        solid.box(left + .015, right - .015, top - .065, top - .03, back + .015, front - .015)
        leg = min(.04, (front - back) * .16)
        for a in (left + .018, right - .018 - leg):
            for b in (back + .018, front - .018 - leg):
                solid.box(a, a + leg, 0, top - .065, b, b + leg)
        scene.emit(o, 'table', solid, 'Level top fitted to visible patch, apron and four inferred supports down to floor.')
        settings(scene, pieces, top, left, right, back, front)
        mounted.update(pieces)


def supports(scene, observations):
    """Preserve detailed plant crowns and upholstery, joining incomplete bases to ground."""
    trunks = []
    for model in scene.models:
        obs = observations.get(source_id(model))
        if not obs or not obs.words & {'tree', 'trees', 'booth', 'seating', 'chair'}:
            continue
        if not os.path.isfile(model['glb']):
            scene.skipped.append(f"{model['name']}: missing source mesh")
            continue
        points = scene.model_points(model)
        foot = points[points[:, 1].argmin()]
        if foot[1] <= .025:
            continue
        part = Solid()
        if obs.words & {'tree', 'trees'}:
            r = np.clip(np.ptp(points[:, 0]) * .025, .03, .13)
            trunks.append((foot[[0, 2]], r))
            part.ring(foot[0], foot[2], [(r, 0), (.75*r, foot[1] + .01), (.001, foot[1] + .01), (.001, 0)], 16)
            scene.emit(obs, 'trunk', part, 'Trunk continued from the lowest vertex of the original crown to ground.',
                       kind='plant', replaces=False)
        else:
            low, high = np.percentile(points, [5, 95], axis=0)
            part.box(min(foot[0], low[0]), max(foot[0], high[0]), 0, foot[1] + .004,
                     min(foot[2], low[2]), max(foot[2], high[2]))
            scene.emit(obs, 'pedestal', part, 'Ground plinth under the retained seating mesh.', replaces=False)
    for obs in observations.values():
        if not obs.words & {'post', 'bollard'} or any(source_id(m) == obs.key for m in scene.models):
            continue
        x, _, z = obs.centre
        top = obs.high[1]
        if any(np.linalg.norm(centre - [x, z]) < radius + .06 for centre, radius in trunks):
            scene.skipped.append(f'{obs.key}: not separable from a measured trunk')
            continue
        if .3 < top < 2.5:
            post = Solid()
            post.ring(x, z, [(.045, 0), (.045, top * .8), (.06, top * .8), (.06, top), (.001, top), (.001, 0)], 16)
            scene.emit(obs, 'post', post, 'Grounded post with widened head; diameter estimated from fixture type.')


def main():
    root = Path(os.environ['RETAKE_PROJECT']).resolve()
    world = read_json(root / 'world.json')
    shot = read_json(root / 'shot.json')
    scene = Scene(root, world, shot)
    camera = root / 'raw/camera_path.json'
    if not camera.exists():
        scene.skipped.append('No solved camera path')
    observations = observe(scene, world, shot, read_json(camera) if camera.exists() else {})
    items = list(observations.values())
    if not items:
        scene.skipped.append('No usable masked depth measurements; retaining existing models.')
    occupied = street(scene, items)
    walls(scene, [o for o in items if o not in occupied])
    tables(scene, items)
    supports(scene, observations)
    retained = [m for m in scene.models if m['name'] not in scene.replace]
    covered = {source_id(m) for m in retained} | {d['source'] for d in scene.details}
    unresolved = sorted(set(observations) - covered)
    counts = {'observations': len(items), 'meshes': len(scene.meshes), 'replaced_models': len(scene.replace),
              'retained_models': len(retained), 'unresolved': len(unresolved),
              'triangles': sum(d['triangles'] for d in scene.details)}
    report = {'meshes': scene.meshes, 'replace_models': sorted(scene.replace), 'counts': counts,
              'retained_models': [m['name'] for m in retained], 'unresolved_observations': unresolved,
              'ground_frame': {'origin': scene.origin.tolist(), 'axes': scene.axes.tolist()},
              'evidence': {o.key: o.report() for o in items}, 'report': scene.details, 'skipped': scene.skipped}
    manifest = root / 'raw/scene_detail.json'
    manifest.parent.mkdir(exist_ok=True)
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=1, allow_nan=False))
    temp.replace(manifest)
    print('Scene detail:', json.dumps(counts))


if __name__ == '__main__':
    main()
