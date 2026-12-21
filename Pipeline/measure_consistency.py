"""measure_consistency.py <take> [<take> ...]

Compare Lab colours on *shared visible surfaces* at the same scene times.
Take jobs, not today's world.json or an unkeyed vertex cache, determine which
objects actually participated. Rasterise their triangles on a reduced grid,
including animated occluders. Project samples both ways and compare only
mutually visible, corresponding pixels of the same static mesh.
"""
from functools import lru_cache
import itertools
import json
from pathlib import Path
import struct
import sys

import cv2
import numpy as np

import lib
from take_media import measurement_id
from measure_classes import ROOT, RATE, decode, detections, group_mask, load_take, median, person_checks, pictures, report, video_info

# Only sample the interiors of objects. Each sample averages roughly 4x4 input pixels.
W, H = max(1, lib.W // 4), max(1, lib.H // 4)
MIN_SAMPLES = 8
NEAR = 0.05


@lru_cache(maxsize=None)
def geometry(path):
    if path.suffix.lower() == '.ply':
        return lib.read_ply(str(path))
    # SAM 3D exports a single indexed mesh in file coordinates. Read exactly
    # those buffers; arbitrary glTF hierarchies require Blender's importer.
    with path.open('rb') as stream:
        magic, version, _, length, chunk = struct.unpack('<4sIII4s', stream.read(20))
        if (magic, version, chunk) != (b'glTF', 2, b'JSON'):
            raise ValueError(f'Invalid GLB: {path}')
        model = json.loads(stream.read(length))
        _, chunk = struct.unpack('<I4s', stream.read(8))
        offset = stream.tell()
    node, = model['nodes']
    primitive, = model['meshes'][node['mesh']]['primitives']
    if chunk != b'BIN\0' or primitive.get('mode', 4) != 4 or any(k in node for k in ('matrix', 'rotation', 'translation', 'scale')):
        raise ValueError(f'Expected a SAM triangle mesh in file coordinates: {path}')

    def accessor(index, channels):
        spec = model['accessors'][index]
        view = model['bufferViews'][spec['bufferView']]
        dtype = np.dtype({5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[spec['componentType']])
        if view.get('buffer', 0) or 'sparse' in spec or view.get('byteStride', channels * dtype.itemsize) != channels * dtype.itemsize:
            raise ValueError(f'Expected a packed SAM mesh: {path}')
        start = offset + view.get('byteOffset', 0) + spec.get('byteOffset', 0)
        return np.memmap(path, dtype=dtype, mode='r', offset=start, shape=(spec['count'], channels))

    return accessor(primitive['attributes']['POSITION'], 3), accessor(primitive['indices'], 1).reshape(-1, 3)


def scene(job, ids):
    objects = []
    for group, default_kind in [('models', 'built'), ('meshes', 'person'), ('animated', 'dancer')]:
        for obj in job.get(group, []):
            if 'left_out' in obj:
                continue
            path = Path(obj.get('glb') or obj['ply']).resolve()
            matrix = np.asarray(obj.get('matrix', np.eye(4)), dtype=np.float32)
            vertices, faces = geometry(path)
            if group == 'animated':
                vertices = np.load(obj['vertices'], mmap_mode='r')
                identity = -1  # occludes the scenery but isn't a static comparison target
            else:
                key = (obj['name'], obj.get('class', default_kind), path, matrix.tobytes())
                identity = ids.setdefault(key, len(ids))
            objects.append((identity, matrix, vertices, faces))
    return objects


def clipped(triangles):
    """Clip the small set of triangles crossing the near plane before division."""
    for tri in triangles:
        result = []
        for i, b in enumerate(tri):
            a = tri[i - 1]
            if (a[2] >= NEAR) != (b[2] >= NEAR):
                result.append(a + (b - a) * ((NEAR - a[2]) / (b[2] - a[2])))
            if b[2] >= NEAR:
                result.append(b)
        for j in range(2, len(result)):
            yield result[0], result[j - 1], result[j]


def rasterize(vertices, faces, depth, owner, identity):
    """Depth is reciprocal forward distance; nearest wins even for repeated pixel indices."""
    front = vertices[:, 2] >= NEAR
    if not front.any():
        return
    if not front.all():
        visible = front[faces]
        crossing = visible.any(axis=1) & ~visible.all(axis=1)
        if crossing.any():
            extra = np.asarray(list(clipped(vertices[faces[crossing]])), dtype=np.float32).reshape(-1, 3)
            extra[:, 2] = np.maximum(extra[:, 2], NEAR)
            rasterize(extra, np.arange(len(extra)).reshape(-1, 3), depth, owner, identity)
        faces = faces[visible.all(axis=1)]
    np.divide(1, vertices[:, 2], out=vertices[:, 2], where=front)
    vertices[:, :2] *= vertices[:, 2:3]
    for start in range(0, len(faces), 100000):
        a, b, c = (vertices[i].T for i in faces[start:start + 100000].T)
        left, top = np.maximum(0, np.ceil(np.minimum(np.minimum(a[:2], b[:2]), c[:2])))
        right, bottom = np.floor(np.maximum(np.maximum(a[:2], b[:2]), c[:2]))
        right = np.minimum(W - 1, right)
        bottom = np.minimum(H - 1, bottom)
        keep = (right >= left) & (bottom >= top)
        if not keep.any():
            continue
        left, top, right, bottom = (x[keep].astype(np.int32) for x in (left, top, right, bottom))
        width = right - left + 1
        counts = width * (bottom - top + 1)
        # Broad walls and close-ups can cover most of the screen per triangle.
        # Bound temporary allocations by candidate pixels, not just face count.
        ends = counts.cumsum()
        starts = ends - counts
        first = a[:, keep]
        ax, ay, aq = first
        bx, by, bq = b[:, keep] - first
        cx, cy, cq = c[:, keep] - first
        det = bx * cy - by * cx
        inv = np.divide(1, det, out=np.zeros_like(det), where=det != 0)
        lo = 0
        while lo < len(counts):
            hi = max(lo + 1, ends.searchsorted(starts[lo] + 250000, side='right'))
            which = np.repeat(np.arange(lo, hi), counts[lo:hi])
            offset = np.arange(starts[lo], ends[hi - 1]) - starts[which]
            lo = hi
            x = left[which] + offset % width[which]
            y = top[which] + offset // width[which]
            # Barycentric interpolation is linear in 1/z, not z.
            dx, dy = x - ax[which], y - ay[which]
            u = (dx * cy[which] - dy * cx[which]) * inv[which]
            v = (dy * bx[which] - dx * by[which]) * inv[which]
            hit = (inv[which] != 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
            pixel = y[hit] * W + x[hit]
            tri = which[hit]
            q = (aq[tri] + u[hit] * bq[tri] + v[hit] * cq[tri]).astype(np.float32)
            wins = q > depth[pixel]
            np.maximum.at(depth, pixel[wins], q[wins])
            owner[pixel[wins]] = identity


def render(job, camera, objects, frame, picture, excluded):
    width, height = job['size']
    focal = job['focalPixels']
    # Pixel centres at integer coordinates; the Blender camera looks down -Z.
    projection = np.array([[focal * W / width, 0, (1 - W) / 2, 0], [0, -focal * H / height, (1 - H) / 2, 0],
                           [0, 0, -1, 0], [0, 0, 0, 1]]) @ np.linalg.inv(camera[frame])
    depth = np.zeros(H * W, np.float32)
    owner = np.full(H * W, -1, np.int16)
    if 'ground' in job:
        ground = job['ground']
        normal = np.asarray(ground['normal'])
        plane = np.r_[normal, -normal @ ground['point']] @ np.linalg.inv(projection)
        if abs(plane[3]) > 1e-8:
            y, x = np.ogrid[:H, :W]
            depth[:] = np.maximum(0, -(plane[0] * x + plane[1] * y + plane[2]) / plane[3]).ravel()
    for identity, matrix, vertices, faces in objects:
        if identity < 0:
            vertices = vertices[frame]
        transform = (projection @ matrix).astype(np.float32)
        projected = vertices @ transform[:3, :3].T
        projected += transform[:3, 3]
        rasterize(projected, faces, depth, owner, identity)
    # Do not sample mixed edge pixels or actual people occluding the predicted background.
    labels = owner.reshape(H, W)
    kernel = np.ones((3, 3), np.uint8)
    labels[cv2.erode(labels, kernel) != cv2.dilate(labels, kernel)] = -1
    if excluded is not None:
        labels[cv2.resize(excluded, (W, H), interpolation=cv2.INTER_NEAREST) > 0] = -1
    small = cv2.resize(picture, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    return projection, depth, owner, lab


def correspondence(a, b):
    """Return each source pixel's visible counterpart, or -1 for no correspondence."""
    transform = b[0] @ np.linalg.inv(a[0])
    index = np.flatnonzero(a[2] >= 0)
    rays = np.stack((index % W, index // W, np.ones(len(index)), a[1][index]))
    x, y, z, q = transform @ rays
    good = (z > 0) & (x >= 0) & (x < z * (W - 1)) & (y >= 0) & (y < z * (H - 1))
    dest = np.rint(y[good] / z[good]).astype(int) * W + np.rint(x[good] / z[good]).astype(int)
    src = index[good]
    same = (a[2][src] == b[2][dest]) & np.isclose(q[good] / z[good], b[1][dest], rtol=0.02)
    result = np.full(H * W, -1, dtype=np.int32)
    result[src[same]] = dest[same]
    return result


def delta(a, b):
    return float(np.linalg.norm(a - b))


def shared(a, b):
    forward, backward = correspondence(a, b), correspondence(b, a)
    index = np.flatnonzero(forward >= 0)
    index = index[backward[forward[index]] == index]
    ids = a[2][index]
    for identity in np.unique(ids):
        group = index[ids == identity]
        if len(group) >= MIN_SAMPLES:
            yield identity, delta(np.median(a[3][group], axis=0), np.median(b[3][forward[group]], axis=0))


def sample_times(metrics):
    # Prefer a simultaneous image check, particularly for a rejected tracker:
    # it lets us exclude the people actually visible as well as projected ones.
    evidence = np.zeros(lib.N, dtype=int)
    for name, data in metrics.items():
        fps = data.get('video_fps', RATE)
        shift = (data.get('time_shift_frames') or 0) / data.get('scene_fps', RATE)
        for f in person_checks(name):
            g = round((f / fps + shift) * RATE)
            if 0 <= g < lib.N:
                evidence[g] += 1 if data.get('tracker_status') == 'matched' else len(metrics) + 1
    step = max(1, round(RATE))
    return [max(range(start, min(start + step, lib.N)), key=lambda g: (evidence[g], -abs(g - start - step / 2)))
            for start in range(0, lib.N, step)]


def views(name, moments, ids, metrics):
    job, camera = load_take(name)
    objects = scene(job, ids)
    original = name == 'original'
    video = ROOT / ('segment.mp4' if original else f'shot/retake_{name}.mp4')
    size, count, fps = video_info(video)
    rate = job.get('framesPerSecond', RATE)
    shift = metrics.get('time_shift_frames') or 0
    track = ROOT / 'raw' / f'sam_retake_{measurement_id(name)}.json'
    tracked = []
    if metrics.get('tracker_status') == 'matched' and track.exists():
        tracked = json.loads(track.read_text())['result']['objects']
    indices = {}
    for moment in moments:
        g = round(moment * rate / RATE)
        f = round((g - shift) * fps / rate)
        if 0 <= f < count and 0 <= g < len(camera):
            indices[f] = (moment, g)
    out = {}
    for f, picture in pictures(video, indices):
        moment, g = indices[f]
        excluded = None
        if original:
            mask = ROOT / 'shot' / 'masks' / f'{f:03d}.png'
            if mask.exists():
                excluded = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
                if excluded is None:
                    raise ValueError(f'Cannot read {mask}')
        else:
            masks = detections(name, f, size) or []
            if f < len(tracked):
                masks.extend(decode(item['rle'], size) for item in tracked[f]
                             if item.get('object_id', 0) == metrics['tracker_object_id'])
            if masks:
                excluded = group_mask(masks, size)
        out[moment] = render(job, camera, objects, g, picture, excluded)
    return out


def spread(values):
    return {'count': len(values), 'median': median(values), 'p90': float(np.percentile(values, 90)) if values else None}


def main(names):
    if not names or len(set(names)) != len(names) or 'original' in names:
        sys.exit('Provide distinct retake names, excluding original')
    metrics = {}
    for name in names:
        path = ROOT / 'raw' / f'measure_{name}.json'
        metrics[name] = json.loads(path.read_text()) if path.exists() else {}
    moments = sample_times(metrics)
    ids = {}
    seen = {name: views(name, moments, ids, metrics.get(name, {})) for name in ['original'] + names}
    entries = list(ids)
    between, to_original, different, same_in_original = [], [], [], []
    by_entity = {}
    for f in moments:
        for a, b in itertools.combinations(seen, 2):
            if f not in seen[a] or f not in seen[b]:
                continue
            for identity, distance in shared(seen[a][f], seen[b][f]):
                if a == 'original':
                    to_original.append(distance)
                else:
                    between.append(distance)
                    by_entity.setdefault(identity, []).append(distance)
        for name in names:
            if f not in seen[name]:
                continue
            _, _, owner, lab = seen[name][f]
            colours = {i: np.median(lab[owner == i], axis=0) for i, n in zip(*np.unique(owner, return_counts=True))
                       if i >= 0 and n >= MIN_SAMPLES}
            for x, y in itertools.combinations(colours, 2):
                if entries[x][1] == entries[y][1]:
                    different.append(delta(colours[x], colours[y]))
    for a, b in itertools.combinations(seen['original'].values(), 2):
        same_in_original.extend(d for _, d in shared(a, b))
    worst = sorted(((median(v), k) for k, v in by_entity.items() if len(v) >= 3), reverse=True)[:8]
    report('consistency.json', {'takes': names, 'frames': moments, 'things_followed': len(ids),
                                'frames_by_take': {name: sorted(data) for name, data in seen.items()},
                                'things_shared_between_takes': len(by_entity),
                                'between_takes_delta_e': spread(between), 'to_original_delta_e': spread(to_original),
                                'for_scale': {'two_different_things_of_one_kind_same_take': spread(different),
                                              'one_thing_in_the_original_at_two_moments': spread(same_in_original)},
                                'least_consistent_things': [{'name': entries[i][0], 'kind': entries[i][1], 'delta_e_median': d}
                                                            for d, i in worst]})


if __name__ == '__main__':
    main(sys.argv[1:])
