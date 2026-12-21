"""Recover small freestanding solids not already covered by the set assemblies.

Fit a bounded volume in ground coordinates. Carve with *visible* silhouettes
and depth, never with the foreground actor. Require measured parallax, support
from multiple views and a floor contact. This is not a sheet of RGB-D pixels.
"""
import re

import cv2
import numpy as np
from scipy.ndimage import binary_closing, label, gaussian_filter
from scipy.spatial import cKDTree

import lib
from scene_detail import source_id


def _volume(points, pitch, origin):
    """Indexed, outward-facing skin of a connected solid with a rounded voxel boundary."""
    corners = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    sides = [[0,4,7,3],[1,2,6,5],[0,1,5,4],[3,7,6,2],[0,3,2,1],[4,5,6,7]]
    quads = []
    padded = np.pad(points, 1)
    for side, order in enumerate(sides):
        other = np.roll(padded, 1 - 2*(side%2), axis=side//2)
        centres = np.argwhere(padded & ~other) - 1
        quads.append(centres[:, None] + corners[order])
    vertices, indices = np.unique(np.concatenate(quads).reshape(-1, 3), axis=0, return_inverse=True)
    quads = indices.reshape(-1, 4)
    a, b = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
    counts = np.bincount(a)
    v = vertices.astype(float)
    # Symmetric two-pass relaxation removes staircase corners without a large loss of volume.
    for strength in (.47, -.48, .47):
        average = np.column_stack([np.bincount(a, weights=axis[b]) / counts for axis in v.T])
        v += strength * (average - v)
    faces = quads[:, [[0,1,2],[0,2,3]]].reshape(-1, 3)
    return v * pitch + origin, faces


def _fit(scene, job, items, depths, cameras):
    extents = np.max([o['extent_ground_m'] for o in items], axis=0)
    centre = np.median([o['centre_ground_m'] for o in items], axis=0)
    radius = max(extents)
    if not .12 < radius < 2.2 or abs(centre[1] - extents[1]/2) > radius*.22:
        return
    origins = np.array([cameras[o['frame'], :3, 3] for o in items])
    rays = (centre @ scene.axes.T + scene.origin) - origins
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    if np.min(rays @ rays.T) > np.cos(np.radians(5)):
        return
    length = np.maximum(extents * 1.44, radius * .55)
    start = centre - length/2
    start[1] = 0
    pitch = radius / 42
    shape = np.ceil(length / pitch).astype(int)
    grid = (np.indices(shape, dtype=np.float32).reshape(3, -1).T + .5) * pitch + start
    world = grid @ scene.axes.T + scene.origin
    coverage = np.zeros(len(grid), int)
    outside = np.zeros(len(grid), bool)
    for item in items:
        frame = item['frame']
        pose = cameras[frame]
        uv, z = lib.project((world - pose[:3, 3]) @ pose[:3, :3], job['focalPixels'])
        x, y = np.floor(uv).astype(int).T
        x0, y0, x1, y1 = item['box']
        visible = (x >= 0) & (y >= 0) & (x < lib.W) & (y < lib.H) & (z > .05)
        s = np.flatnonzero(visible)
        mask = np.zeros((lib.H, lib.W), np.uint8)
        mask[y0:y1, x0:x1] = cv2.imread(str(scene.root / item['mask']), 0)
        hit = cv2.dilate(mask, np.ones((5,5), np.uint8))[y[s], x[s]] != 0
        occluded = cv2.imread(str(scene.root / f'shot/people/{frame:03d}.png'), 0)
        occluded |= cv2.imread(str(scene.root / f'shot/masks/{frame:03d}.png'), 0)
        clear = cv2.dilate(occluded, np.ones((11,11), np.uint8))[y[s], x[s]] == 0
        depth = np.load(scene.root / f'assets/moge_depth_{frame:03d}.npy', mmap_mode='r')[y[s], x[s]] * depths[frame]
        valid = clear & (depth > .01) & np.isfinite(depth)
        outside[s] |= valid & ((~hit & (depth > z[s] - pitch)) | (hit & (z[s] < depth-pitch*3)))
        coverage[s] += hit & valid
    filled = binary_closing(((coverage >= 2) & ~outside).reshape(shape), iterations=1)
    connected, count = label(gaussian_filter(filled.astype('f'), .85) >= .46)
    if not count:
        return
    main = connected == 1 + np.argmax(np.bincount(connected.ravel())[1:])
    if main.sum() < 150 or not main[:, :4].any() or np.ptp(np.nonzero(main)[1]) < extents[1]*.6/pitch:
        return
    vertices, faces = _volume(main, pitch, start)
    vertices[:, 1] -= vertices[:, 1].min()
    return vertices, faces


def enrich(scene, job, survey):
    # Architectural modules, attached items, plants, and dining settings have
    # dedicated solids and contacts. Never stack a second fit on a known prop.
    # Associate by label AND location. Fitting one bollard must not remove
    # every other bollard farther down the same street.
    known = []
    for item in job['models'] + job['meshes']:
        if 'bounds' in item:
            box = (np.asarray(item['bounds'])-scene.origin)@scene.axes
            known.append((set(re.findall('[a-z]+',source_id(item).lower())),box.mean(0),np.ptp(box,axis=0)))
    for item in scene.details:
        box = np.asarray(item['bounds_ground_m'])
        known.append((set(re.findall('[a-z]+',item['name'].lower())),box.mean(0),np.ptp(box,axis=0)))
    cameras = np.array(next(t['path'] for t in job['takes'] if t['name'] == 'original'))
    depths = {v['frame']: v['metres_per_depth_unit'] for v in survey['views']}
    observations = survey['objects']
    envelope = None
    for index, track in enumerate(survey['tracks']):
        items = [observations[i] for i in track['members'] if observations[i].get('mask')
                 and observations[i]['mask_iou'] >= .42 and observations[i]['pixels'] >= 1200]
        if len(items) < 2:
            continue
        words = set(re.findall('[a-z]+', track['label'].lower()))
        if words & {'plant', 'building', 'ground', 'person', 'paving', 'floor', 'wall', 'window',
                    'door', 'tree', 'palm', 'steps', 'flower', 'seat', 'chair', 'table', 'booth'}:
            continue
        centre = np.asarray(track['centre_ground_m'])
        size = np.asarray(track['extent_ground_m'])
        if any(words & labels and np.all(abs(centre-position) < .5*extent+.3*size+.04)
               for labels,position,extent in known):
            continue
        result = _fit(scene, job, items, depths, cameras)
        if result is None:
            continue
        vertices, triangles = result
        if envelope is None:
            actor = np.load(job['animated'][0]['vertices'], mmap_mode='r')
            envelope = cKDTree((actor[::4, ::12].reshape(-1, 3) - scene.origin) @ scene.axes)
        if (envelope.query(vertices, distance_upper_bound=.05)[0] < .05).any():
            continue
        scene.indexed(f'observed_{index}_' + track['label'], vertices, triangles,
                      f'Solid carved from {len(items)} registered silhouettes and depth. Back thickness inferred.')
        known.append((words, centre, size))
