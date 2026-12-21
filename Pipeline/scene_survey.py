"""Recover a persistent, metric set from observations in multiple source views.

Astra identifies objects and construction details. SAM separates foreground,
instances and occluders. MoGe samples are carried into the *same* metric world
as the actor; boxes alone are not treated as depth masks. No generated view is
ever a source observation. Run before scene_finish.py.
"""
import json
from pathlib import Path

import cv2
import numpy as np

import lib
import run
import take_media as media
from scene_detail import Scene, clipped_box

ROOT = Path(lib.ROOT)
W, H = lib.W, lib.H


def anchors(count):
    return sorted({0, *(round(count * f / 4) for f in (1, 2, 3)), count - 2})


def read_view(frame):
    spec = f'''Inspect this actual source image, {W} by {H} pixels. Survey the physical set for a 3D artist.
Return only JSON in this form:
{{"setting":"specific location and layout", "objects":[{{"id":"specific_english_name", "label":"short mask noun", "material":"physical material and colour", "description":"visible form, count, hardware and contact", "box":[x_min,y_min,x_max,y_max]}}],"notes":["alignment, repetition or occlusion constraint"]}}
Use integer source pixels, upper left origin. Tight boxes around visible pixels only. The main actor and their belongings are already tracked: do not list those. Ignore people and reflections, but include chairs, guest seating, rails and ornaments. Go edge to edge and from near to far. Include partial objects, background structures, surface joins, mounted hardware, light fixtures, foliage, paving, and small props if visible. Separate different objects, up to 28. Keep repeated features as a group only if they form one physical assembly. For label use a short singular segmentation noun like "flower arrangement", not location or colour. Record real details only. Never describe something solely because it might be present in such a location. Use English.'''
    images = [run.url(run.frame(frame))]
    key = media.fingerprint([run.ASTRA, spec, images])[:12]
    value = run.astra_json(f'survey_{frame:03d}_{key}', spec, images, tokens=5500)
    items = []
    for item in value['objects']:
        box = clipped_box(item.get('box'), W, H)
        label = ' '.join(str(item.get('label', '')).lower().split())
        if box and label and 'id' in item:
            items.append(dict(item, label=label, box=box, frame=frame))
    return {'setting': value['setting'], 'objects': items, 'notes': value.get('notes', [])}


def masks(frame, label):
    args = {'image_url': run.url(run.frame(frame)), 'prompt': label, 'apply_mask': False,
            'return_multiple_masks': True, 'max_masks': 24, 'include_scores': True}
    result = run.result(f'parts_{frame:03d}_' + media.fingerprint(args)[:12], 'fal-ai/sam-3-1/image-rle', args)
    rle = result['rle'] or []
    rle = [rle] if isinstance(rle, str) else rle
    scores = result.get('scores') or []
    return [region(m) for i, m in enumerate(rle) if m and
            (i >= len(scores) or scores[i] is None or float(scores[i]) >= .4)]


def refine(frame, items, candidates, visible):
    """Revisit missed small objects with spatial prompts in the original pixels.

    SAM's text mask may describe the whole shop or a different chair. Keep
    the proposed region only if its measured bounds match the observation.
    """
    missing = []
    for item in items:
        x, y, r, b = item['box']
        if item['label'] in {'floor','wall','ground','ceiling','pavement','road','sky','sidewalk'}:
            continue
        if min(r-x,b-y) < 8 or np.count_nonzero(visible[y:b,x:r]) < 80:
            continue
        _, overlap = best_mask(candidates.get(item['label'], ()), item['box'], visible)
        if overlap is None or overlap < .36:
            missing.append(item)
    for start in range(0, len(missing), 12):
        group = missing[start:start+12]
        prompts = [dict(zip(('x_min','y_min','x_max','y_max'), item['box']), object_id=i)
                   for i,item in enumerate(group)]
        args = {'image_url':run.url(run.frame(frame)), 'prompt':'', 'box_prompts':prompts,
                'apply_mask':False, 'return_multiple_masks':True, 'max_masks':len(group), 'include_scores':True}
        # SAM 3.1's text path works well for the inventory. Its independent
        # box path returned near-uniform full-frame masks even for a 46 px
        # sconce. Use the box predictor verified against the source fixtures.
        model = 'fal-ai/sam-3/image-rle'
        receipt = 'refine_' + media.fingerprint([model,args])[:16]
        result = run.result(receipt, model, args)
        runs = result['rle'] or []
        runs = [runs] if isinstance(runs, str) else runs
        scores = result.get('scores') or []
        for i,code in enumerate(runs):
            if not code or i<len(scores) and scores[i] is not None and scores[i]<.42:
                continue
            # Do not trust output ordering or force a full box into a contour.
            mask = region(code)
            if mask[0] == (0,0,W,H):
                continue
            overlap, hit = max(((best_mask([mask],item['box'],visible)[1] or 0, item) for item in group),
                               key=lambda pair:pair[0])
            if overlap >= .36:
                candidates.setdefault(hit['label'], []).append(mask)


def priorities(items):
    # Spend segmentation calls on physical boundaries, not on an entire wall or floor.
    by_label = {}
    for item in items:
        label = item['label']
        if label in {'sky', 'ceiling', 'floor', 'ground', 'road', 'building', 'wall', 'sidewalk', 'person'}:
            continue
        x, y, r, b = item['box']
        if min(r - x, b - y) < 7:
            continue
        area = (r - x) * (b - y) / (W * H)
        score = min(.13, area) / max(.13, area)
        by_label[label] = max(by_label.get(label, 0), score)
    return sorted(by_label, key=by_label.get, reverse=True)[:7]


def region(code):
    # Repeated objects share a label query. Decode each RLE once, not once
    # for every palm, window or frame on the wall.
    mask = lib.rle_decode(code)
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    return (x, y, x+w, y+h), mask[y:y+h,x:x+w].copy()


def best_mask(regions, box, visible):
    x, y, r, b = box
    best, score = None, .12
    for (x0,y0,x1,y1), mask in regions:
        left, top, right, bottom = max(x0,x), max(y0,y), min(x1,r), min(y1,b)
        if left >= right or top >= bottom:
            continue
        inter = (right-left)*(bottom-top)
        overlap = inter / ((r-x)*(b-y) + (x1-x0)*(y1-y0) - inter)
        if overlap <= score:
            continue
        crop = mask[top-y0:bottom-y0,left-x0:right-x0]
        if np.count_nonzero(crop & visible[top:bottom,left:right]) >= 25:
            best = (np.s_[top-y:bottom-y,left-x:right-x], crop)
            score = float(overlap)
    return best, score if best is not None else None


def metres(scene, job, camera, frame, depth):
    # Register new depth maps directly against the moving body in this very
    # frame. This also handles a transferred stage with no original MoGe solve.
    pose = np.array(camera[frame])
    actor = next(m for m in job['animated'] if m['name'] == 'dancer')
    points = np.load(actor['vertices'], mmap_mode='r')[frame]
    xy, z = lib.project((points - pose[:3, 3]) @ pose[:3, :3], job['focalPixels'])
    x, y = np.floor(xy).astype(int).T
    inside = (z > .05) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    surface = np.full((H, W), np.inf, dtype='float32')
    np.minimum.at(surface, (y[inside], x[inside]), z[inside])
    person = cv2.imread(str(ROOT / f'shot/masks/{frame:03d}.png'), 0)
    valid = np.isfinite(surface) & np.isfinite(depth) & (depth > .01) & (person > 0)
    scale = np.median(surface[valid] / depth[valid]) if valid.sum() >= 100 else None
    path = ROOT / 'raw/camera_path.json'
    if path.is_file() and not job.get('registered_stage'):
        calibration = lib.raw('camera_path')
        if frame in calibration['keys']:
            i = calibration['keys'].index(frame)
            world = json.loads((ROOT / 'world.json').read_text())
            scale = world['metresPerMogeMetre'] * job['focalPixels'] / calibration['focal_by_frame'][i] / calibration['depth_scale'][i]
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'No reliable depth registration at source frame {frame}')
    return float(scale), valid.sum().item()


def fit(scene, job, camera, frame, view, masks_for_frame):
    path = ROOT / f'shot/people/{frame:03d}.png'
    if not path.exists():
        run.result(f'sam_people_{frame:03d}', 'fal-ai/sam-3-1/image-rle', {
            'image_url': run.url(run.frame(frame)), 'prompt': 'person', 'apply_mask': False,
            'return_multiple_masks': True, 'max_masks': 32})
        run.script('people_mask.py', frame)
    occupied = cv2.imread(str(path), 0) | cv2.imread(str(ROOT / f'shot/masks/{frame:03d}.png'), 0)
    clear = cv2.dilate(occupied, np.ones((7, 7), np.uint8)) == 0
    depth = np.load(ROOT / f'assets/moge_depth_{frame:03d}.npy', mmap_mode='r')
    scale, support = metres(scene, job, camera, frame, depth)
    pose = np.asarray(camera[frame])
    rotation = pose[:3, :3].T @ scene.axes
    location = (pose[:3, 3] - scene.origin) @ scene.axes
    f = job['focalPixels']
    rgb = cv2.imread(str(ROOT / run.frame(frame)))[:, :, ::-1]
    have = clear & np.isfinite(depth) & (depth > .01)
    refine(frame, view['objects'], masks_for_frame, have)
    for item in view['objects']:
        x0, y0, x1, y1 = item['box']
        mask, agreement = best_mask(masks_for_frame.get(item['label'], []), item['box'], have)
        valid = have[y0:y1, x0:x1].copy()
        if mask is not None:
            area, contour = mask
            valid.fill(False)
            valid[area] = have[y0:y1,x0:x1][area] & contour
        else:
            # A locator without a reliable contour may ground a structural
            # inference, but it must never be extruded as an object mask.
            margin = min(8, min(valid.shape) // 5)
            if margin:
                valid[:margin] = valid[-margin:] = False
                valid[:, :margin] = valid[:, -margin:] = False
        yy, xx = np.nonzero(valid)
        item.update(centre_ground_m=None, extent_ground_m=None, mask_iou=agreement, pixels=len(xx))
        if len(xx) < 25:
            continue
        stride = max(1, len(xx) // 3000)
        x, y = x0 + xx[::stride], y0 + yy[::stride]
        z = depth[y, x] * scale
        mid = np.median(z)
        ok = np.abs(z - mid) <= max(.04, min(mid * .35, np.median(np.abs(z - mid)) * 3.5))
        if np.count_nonzero(ok) < 12:
            continue
        x, y, z = x[ok], y[ok], z[ok]
        points = np.column_stack(((x + .5 - W/2) * z / f, (H/2 - y - .5) * z / f, -z)) @ rotation + location
        item.update(centre_ground_m=np.median(points, axis=0).round(4).tolist(),
                    extent_ground_m=np.ptp(np.percentile(points, [3, 97], axis=0), axis=0).round(4).tolist(),
                    rgb=np.median(rgb[y, x], axis=0).astype(int).tolist())
        if mask is not None:
            item['mask'] = f'assets/survey/{frame:03d}_{media.fingerprint([item["id"],item["box"]])[:12]}.png'
            if not cv2.imwrite(str(ROOT / item['mask']), valid.astype('uint8') * 255):
                raise OSError('Cannot save survey mask')
    return {'frame': frame, 'metres_per_depth_unit': scale, 'body_samples': support,
            'setting': view['setting'], 'unobscured_share': round(float(clear.mean()), 4)}


def tracks(objects):
    """Conservative 3D instance association. Never fuse two in the same photograph."""
    groups = []
    for index, item in enumerate(objects):
        if item['centre_ground_m'] is None:
            continue
        centre, size = (np.array(item[k]) for k in ('centre_ground_m', 'extent_ground_m'))
        candidates = []
        for i, track in enumerate(groups):
            if item['frame'] in track['frames'] or item['label'] != track['label']:
                continue
            tolerance = max(.06, min(.65, .36 * np.linalg.norm(size + np.asarray(track['extent_ground_m']))))
            d = np.linalg.norm(centre - np.asarray(track['centre_ground_m']))
            if d < tolerance:
                candidates.append((d, i))
        if candidates:
            group = groups[min(candidates)[1]]
        else:
            group = {'label': item['label'], 'frames': [], 'members': [], 'centre_ground_m': centre.tolist(),
                     'extent_ground_m': size.tolist()}
            groups.append(group)
        group['members'].append(index)
        group['frames'].append(item['frame'])
        for prop in ['centre_ground_m', 'extent_ground_m']:
            group[prop] = np.median([objects[n][prop] for n in group['members']], axis=0).round(4).tolist()
    return groups


def main():
    media.verify_source()
    frames = anchors(lib.N)
    job = json.loads((ROOT / 'shot.json').read_text())
    scene = Scene(ROOT, json.loads((ROOT / 'world.json').read_text()), job)
    camera = next(t['path'] for t in job['takes'] if t['name'] == 'original')
    (ROOT / 'assets/survey').mkdir(exist_ok=True)
    run.upload([str(ROOT / run.frame(k)) for k in frames])
    views = run.together(read_view, frames, workers=3)
    result = {'setting': views[0]['setting'], 'objects': [], 'notes': [], 'views': [], 'layout': {},
              'source': media.digest(ROOT / 'segment.mp4'), 'camera': media.fingerprint(camera)}
    # One uncompressed depth cloud at a time, including on constrained machines.
    for k, view in zip(frames, views):
        run.depth_map(k)
        labels = priorities(view['objects'])
        parts = dict(zip(labels, run.together(lambda label: masks(k, label), labels, workers=4)))
        result['views'].append(fit(scene, job, camera, k, view, parts))
        result['objects'].extend(view['objects'])
        result['notes'].extend(view['notes'])
        print('SURVEY', k, len(view['objects']), 'observations,', sum(bool(o.get('mask')) for o in view['objects']), 'masks', flush=True)
    result['tracks'] = tracks(result['objects'])
    media.store(ROOT / 'raw/scene_survey.json', result)
    print(len(result['tracks']), 'registered object groups;', sum(len(t['frames']) > 1 for t in result['tracks']), 'seen in multiple views')


if __name__ == '__main__':
    main()
