"""Fit clothing and hair once to the source and skin the closed layers to the moving actor.

The observed panels are voted on in body-vertex space. A garment's hidden side and
its thickness are inferred, not measured. No images or camera-facing planes are used
in the 3D scene. Worn accessories are separate rigid or articulated meshes.
"""
from pathlib import Path
import json
import re

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components

import lib
from _prop_mesh import Mesh
from _prop_views import Views, STEP
from face_motion import head_axes, connected_head, unit


def layers(description):
    words = set(re.findall('[a-z]+', description.lower()))
    parts = []
    for name, synonyms in [('hair', {'hair', 'haired'}), ('shirt', {'shirt', 'blouse'}),
                           ('blazer', {'blazer'}), ('jacket', {'jacket'}), ('vest', {'vest', 'waistcoat'})]:
        if words & synonyms:
            parts.append(name)
    return parts


def vertex_graph(count, tris):
    row = tris.ravel()
    graph = coo_matrix((np.ones(len(row)), (row, np.roll(tris, 1, axis=1).ravel())), shape=(count, count)).tocsr()
    graph = graph.maximum(graph.T)
    return diags(1 / np.maximum(1, graph.sum(axis=1).A1)) @ graph


def sample(views, f, name):
    result = lib.raw(f'wardrobe_{name}_{f:03d}')['result']
    masks = result['rle'] or []
    subject = cv2.imread(str(views.root / f'shot/masks/{f:03d}.png'), cv2.IMREAD_GRAYSCALE) > 0
    area, best = 0, None
    for runs in masks if isinstance(masks, list) else [masks]:
        mask = lib.rle_decode(runs)
        shared = np.count_nonzero(mask & subject)
        if shared > max(area, .5 * np.count_nonzero(mask), 50):
            area, best = shared, mask & subject
    if best is None:
        return None
    points, z = views.project(f, views.body[f])
    grid = views.body_depth(f)
    x, y = np.rint(points / STEP).astype(int).T
    ix, iy = np.rint(points).astype(int).T
    inside = (x >= 0) & (x < grid.shape[1]) & (y >= 0) & (y < grid.shape[0]) & (z > .05)
    inside &= (ix >= 0) & (ix < lib.W) & (iy >= 0) & (iy < lib.H)
    inside[inside] &= abs(grid[y[inside], x[inside]] - z[inside]) < .012
    hit = inside.copy()
    hit[inside] = best[iy[inside], ix[inside]]
    rgb = cv2.imread(str(views.root / f'shot/frames/{f:03d}.jpg'))[best][:, ::-1]
    return inside, hit, np.median(rgb, axis=0) / 255


def shell(directory, part, body, faces, region, depth, colour):
    """Extrude a patch along its frame-local normals, closing seams back to the body."""
    keep = region[faces].all(axis=1)
    tris = faces[keep]
    if not len(tris):
        return None
    count = body.shape[1]
    graph = vertex_graph(count, tris)
    _, ids = connected_components(graph, directed=False)
    components = np.bincount(ids)
    tris = tris[(components[ids[tris[:, 0]]] >= 28)]
    if not len(tris):
        return None
    indices, local = np.unique(tris, return_inverse=True)
    local = local.reshape(-1, 3)
    n = len(indices)
    edges = np.column_stack((local.ravel(), np.roll(local, -1, axis=1).ravel()))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    a, b = edges[first[counts == 1]].T
    mesh = Mesh()
    mesh.count = 2 * n
    mesh.faces.extend([local, local[:, ::-1] + n, np.column_stack((b, a, a+n)), np.column_stack((b, a+n, b+n))])
    mesh.shades.append(np.ones(2*n))
    vertices = np.empty((len(body), 2*n, 3), dtype=np.float32)
    outer, inner = depth[indices, None], -.0025
    # Rounding only the boundary loop removes the sawtooth edge left by cutting
    # an irregular triangle grid. Do not blur hand contact or the whole garment.
    seam = np.unique(a)
    boundary = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    boundary = boundary + boundary.T
    average = (diags(1 / np.maximum(1, boundary.sum(axis=1).A1)) @ boundary)[seam]
    for f, points in enumerate(body):
        p = points[indices]
        corners = points[faces]
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal = np.zeros_like(points)
        for i in range(3):
            np.add.at(normal, faces[:, i], area)
        normal = unit(normal[indices])
        vertices[f, :n] = p + normal * outer
        vertices[f, n:] = p + normal * inner
        for side in (vertices[f, :n], vertices[f, n:]):
            for _ in range(5):
                side[seam] = .45 * side[seam] + .55 * (average @ side)
    mesh.vertices.append(vertices)
    linear = np.where(colour < .04045, colour / 12.92, ((colour+.055)/1.055)**2.4)
    entry = mesh.save(directory, f'wardrobe_{part}', linear)
    entry['class'] = 'dancer'
    return entry


def build():
    root = Path(lib.ROOT)
    shot = json.loads((root / 'shot.json').read_text())
    views = Views(root, shot)
    if lib.raw('face_performance')['active']:
        views.body = np.load(root / 'assets/performance.npy', mmap_mode='r')
    body = views.body
    joints = np.load(root / 'assets/joints_shot.npy')
    names = lib.raw('body_shot_000')['result']['metadata']['keypoint_names']
    def at(name):
        return joints[::8, names.index(name)]
    tip, axes, _ = head_axes(joints[::8])
    local = np.median((body[::8] - tip[:, None]) @ axes, axis=0)
    head = np.zeros(body.shape[1], bool)
    head[connected_head(local, views.triangles)] = True
    neck = at('neck')
    bottom = (at('left-hip') + at('right-hip')) / 2
    up = unit(neck - bottom)
    forward = unit(np.cross(at('left-shoulder') - at('right-shoulder'), up))
    torso = np.stack((np.cross(up, forward), up, forward), axis=2)
    lateral, height, front = np.median((body[::8] - neck[:, None]) @ torso, axis=0).T
    length = np.median(np.linalg.norm(neck - bottom, axis=1))
    # Exclude hands even when they move in front of the chest for a sustained gesture.
    hand = np.zeros_like(head)
    arm = np.zeros_like(head)
    forearm = np.zeros_like(head)
    for side in ('left', 'right'):
        wrist = at(f'{side}-wrist')
        elbow = at(f'{side}-elbow')
        for start, end in ((at(f'{side}-shoulder'), elbow), (elbow, wrist)):
            offset, bone = body[::8] - start[:, None], end - start
            along = np.einsum('fvi,fi->fv', offset, bone) / np.sum(bone**2, axis=1)[:, None]
            distance = np.linalg.norm(offset - np.clip(along, 0., 1.)[:, :, None] * bone[:, None], axis=2)
            hit = np.median(distance, axis=0) < (.091 if end is elbow else .065)
            arm |= hit
            if end is wrist:
                forearm |= hit & (np.median(along, axis=0) > .32)
        hand_dir = unit(at(f'{side}-middle-third-joint') - wrist)
        relative = body[::8] - wrist[:, None]
        hand |= (np.median(np.linalg.norm(relative, axis=2), axis=0) < .235) & (np.median(np.einsum('fvi,fi->fv', relative, hand_dir), axis=0) > -.012)
    graph = vertex_graph(len(head), views.triangles)
    directory = root / 'assets/wardrobe'
    directory.mkdir(exist_ok=True)
    report = {'animated': [], 'layers': [], 'skipped': [], 'method': 'SAM source masks on visible vertices; inferred hidden panels and offsets.'}
    description = lib.PROJECT.get('look', '')
    garments = layers(description)
    for part in garments:
        samples = [s for f in [0, lib.N // 2, lib.N - 2] if (s := sample(views, f, part)) is not None]
        if not samples:
            report['skipped'].append(part)
            continue
        seen = np.sum([s[0] for s in samples], axis=0)
        hits = np.sum([s[1] for s in samples], axis=0)
        support = (hits > 0) & (2*hits >= seen)
        if part == 'hair':
            x, y, z = local.T
            possible = head & ((z < -.084) | (y > .055)) & (y > -.044)
            prior = (y > .088 + .55 * (z + .035)) & (y > -.017)
            depth = .009 + .010 * np.clip((y - .03) / .085, 0, 1)
        else:
            in_body = (abs(lateral) < .215) & (height > -1.16 * length)
            sleeved = part != 'vest'
            sleeve = arm & ~hand
            rolled = part == 'shirt' and re.search(r'\b(rolled|short) sleeves', description.lower())
            if rolled:
                sleeve &= ~forearm
            possible = ~head & ~hand & (in_body | (sleeved & sleeve))
            if rolled:
                possible &= ~forearm
            # Stop a tucked shirt above the waistband. The old shell used
            # the entire pelvis and broke through the trousers mid-gesture.
            if part == 'shirt' and 'vest' in garments:
                possible &= (height > -.85*length) | sleeve
            if not sleeved:
                possible &= ~arm & (height > -.96 * length)
            prior = (height < .025) & (height > -length * 1.09) & in_body
            if part != 'shirt':
                prior &= (front < .025) | (abs(lateral) > np.maximum(.012, .092 + .25 * height))
            if sleeved:
                prior |= sleeve
            depth = np.full(len(head), {'shirt':.005, 'vest':.012, 'jacket':.017, 'blazer':.017}[part])
            if part in ('blazer', 'jacket'):
                # Slightly raised lapel along the opening, tapering toward the waist.
                depth += .009 * np.exp(-((abs(lateral) - .097 - .17*height) / .031)**2) * (front > .025) * (height > -.32)
        if np.count_nonzero(support & possible) < 20:
            report['skipped'].append(part)
            continue
        observed = np.where(seen, hits / np.maximum(seen, 1), prior)
        # A hand, lapel or tote can hide another garment without cutting a hole in it.
        confidence = .67 if part == 'hair' else .36
        votes = (confidence * observed + (1 - confidence) * prior) * possible
        for _ in range(8):
            votes = (.4 * votes + .6 * (graph @ votes)) * possible
        selected = (votes > .43) & possible
        entry = shell(directory, part, body, views.triangles, selected, depth, np.median([s[2] for s in samples], axis=0))
        if entry:
            report['animated'].append(entry)
            report['layers'].append({'name': part, 'observed_views': len(samples), 'supported_vertices': int((selected & support).sum()),
                                     'selected_vertices': int(selected.sum())})
        else:
            report['skipped'].append(part)
    (root / 'raw/wardrobe.json').write_text(json.dumps(report, indent=1, allow_nan=False))
    print('Clothing and hair:', report['layers'])


if __name__ == '__main__':
    build()
