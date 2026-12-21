"""Measure the same detected subject against the requested and original cameras.

measure_retake.py prompts <take> <video>              SAM points inside the detected person
measure_retake.py score <take> <video> <sam result>   '-' when no subject could be prompted

A signed shift maps video frame f to round(f * scene_fps / video_fps) + shift.
Sparse image detections check the tracker independently; a tracker on a prop
or a different person cannot supply a body score or a time shift. For fast
changes in scale a take may specify tracking_frames (sampled frame indices).
These anchor the same person across the move and are held out of track validation.
"""
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

import lib
from take_media import measured_video
from measure_classes import ROOT, RATE, decode, detections, load_take, median, person_checks, report, video_info

SHIFTS = range(-4, 5)


def overlap(a, b):
    if a is None or b is None:
        return None
    intersection = cv2.countNonZero(a & b)
    return intersection / (cv2.countNonZero(a) + cv2.countNonZero(b) - intersection)


def subject(people, projected, original):
    """Do not score two different people as evidence for the two cameras."""
    ranked = sorted(((max(overlap(m, projected) or 0, overlap(m, original) or 0), i)
                     for i, m in enumerate(people)), reverse=True)
    if not ranked or not ranked[0][0]:
        return None
    score, index = ranked[0]
    for other_score, other in ranked[1:]:
        if other_score < 0.9 * score:
            break
        if overlap(people[index], people[other]) < 0.5:
            return None   # competing people; identity cannot be inferred from position alone
    return people[index]


def prompts(mask, frame):
    rows = np.flatnonzero(mask.any(axis=1))
    height = rows[-1] - rows[0] + 1
    points = []
    # Measure distance to the actual silhouette, including the image edges.
    # Cutting the mask into bands first creates flat maxima on the left arm.
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    for top, bottom in ((0.05, 0.2), (0.25, 0.48), (0.58, 0.82)):
        start = rows[0] + int(top * height)
        part = distance[start:rows[0] + int(bottom * height)]
        if not part.any():
            continue
        x, y = cv2.minMaxLoc(part)[3]
        points.append({'x': x, 'y': int(start + y), 'label': 1, 'object_id': 1, 'frame_index': frame})
    return points


def track_mask(items, identity, size):
    for item in items:
        if item.get('object_id', 0) == identity:
            mask = decode(item['rle'], size)
            if mask.any():
                return mask
    return None


def choose_track(tracked, people, size, checked):
    # SAM can renumber the single requested id 1 as 0. Select one stable id
    # over the whole clip, not a union or a different best id per frame.
    ids = {item.get('object_id', 0) for items in tracked for item in items}
    if not ids:
        return None, 'empty', None
    if not people:
        if checked or len(ids) != 1:
            return None, 'unconfirmed', None
        return ids.pop(), 'unverified', None
    candidates = []
    for identity in ids:
        agreement = [overlap(track_mask(tracked[f], identity, size), person) or 0
                     for f, person in people.items() if f < len(tracked)]
        if agreement:
            candidates.append((median(agreement), identity))
    if not candidates:
        return None, 'unconfirmed', None
    score, identity = max(candidates, key=lambda c: c[0])
    if score < 0.5:
        return None, 'mismatch', score
    return identity, 'matched', score


def best_alignment(scores):
    medians = {shift: median([pair[1] for pair in entries]) for shift, entries in scores.items()}
    # A one-frame match at the very edge must not beat a supported alignment.
    support = max(map(len, scores.values()))
    valid = [s for s in scores if medians[s] and len(scores[s]) >= max(1, support - min(4, support // 4))]
    return medians, max(valid, key=lambda s: (medians[s], -abs(s)), default=None)


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def centre(mask):
    m = cv2.moments(mask, binaryImage=True)
    return np.array([m['m10'], m['m01']]) / m['m00']


def short_motion(centres, fps):
    """Compare the projected body and the detected subject on identical, continuous runs."""
    valid = np.flatnonzero(np.isfinite(centres).all(axis=(1, 2)))
    sigma = 4 * fps / 24
    edge = max(1, round(sigma))
    residuals = []
    for part in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
        if len(part) < 4 * edge:
            continue
        track = centres[part]
        residuals.append((track - gaussian_filter1d(track, sigma, axis=0, mode='nearest'))[edge:-edge])
    if not residuals:
        return None
    motion = np.concatenate(residuals)
    guide, final = np.sqrt((motion ** 2).mean(axis=0))
    return {'frames': len(motion), 'horizontal_rms_px': float(final[0]), 'vertical_rms_px': float(final[1]),
            'combined_rms_px': float(np.hypot(*final)), 'guide_combined_rms_px': float(np.hypot(*guide))}


def main():
    mode, name, video = sys.argv[1:4]
    size, count, fps = video_info(video)
    job, camera = load_take(name)
    rate = job.get('framesPerSecond', RATE)
    animated = job['animated']
    body = next((a for a in animated if a.get('class') == 'dancer' or a['name'] == 'dancer'), None)
    if body is None:
        if len(animated) != 1:
            raise ValueError('Cannot identify the animated subject')
        body = animated[0]
    vertices = np.load(body['vertices'], mmap_mode='r')
    faces = lib.read_ply(body['ply'])[1]
    if len(vertices) < len(camera) or tuple(job['size']) != (lib.W, lib.H):
        raise ValueError('Subject frames or projection dimensions do not match the take')

    def scene_frame(f):
        return round(f * rate / fps)

    @lru_cache(maxsize=12)
    def outline(g):
        if not 0 <= g < len(camera):
            return None
        inverse = np.linalg.inv(camera[g])
        points = vertices[g] @ inverse[:3, :3].T + inverse[:3, 3]
        mask = lib.silhouette(points.astype(np.float32), faces, job['focalPixels']).view(np.uint8)
        if size != (lib.W, lib.H):
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        return mask if mask.any() else None

    @lru_cache(maxsize=12)
    def projected_stats(g):
        mask = outline(g)
        return cv2.countNonZero(mask), centre(mask)

    @lru_cache(maxsize=12)
    def original(g):
        path = ROOT / 'shot' / 'masks' / f'{g:03d}.png'
        if not 0 <= g < lib.N or not path.exists():
            return None
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f'Cannot read {path}')
        if mask.shape != size[::-1]:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        return (mask > 0).view(np.uint8) if mask.any() else None

    checks = [f for f in person_checks(name) if f < count]
    anchors = []
    if mode == 'prompts':
        anchors = next((t.get('tracking_frames', []) for t in lib.PROJECT.get('takes', [])
                        if t['name'] == name), [])
        if anchors and (anchors != sorted(set(anchors)) or not set(anchors) < set(checks)):
            raise ValueError('Tracking anchors must be ordered, distinct sampled frames with checks left for validation')
    people, points = {}, []
    for f in anchors or checks:
        g = scene_frame(f)
        person = subject(detections(name, f, size), outline(g), original(g))
        if anchors:
            seeds = prompts(person, f) if person is not None else []
            if not seeds:
                raise ValueError(f'{name}: no unambiguous tracking subject at frame {f}')
            points.extend(seeds)
        elif person is not None:
            people[f] = person
            if mode == 'prompts':
                points = prompts(person, f)
                if points:
                    break
    if mode == 'prompts':
        if not checks:
            for f in range(count):
                mask = outline(scene_frame(f))
                if mask is not None:
                    points = prompts(mask, f)
                    if points:
                        break
        print(json.dumps({'width': size[0], 'height': size[1], 'frames': count, 'point_prompts': points}))
        return
    if mode != 'score':
        sys.exit('Expected prompts or score')

    tracked = []
    if sys.argv[4] != '-':
        record = json.loads(Path(sys.argv[4]).read_text())
        tracked = (record.get('result') or {}).get('objects')
        if record.get('error') or not isinstance(tracked, list):
            raise ValueError('No SAM video object result')
        source = ROOT / 'raw' / f'retake_{name}.json'
        url = record.get('params', {}).get('video_url')
        if url and source.exists() and url != measured_video(name)[1]:
            raise ValueError(f'SAM video does not match retake {name}')
        anchors = sorted({point.get('frame_index', 0) for point in record.get('params', {}).get('point_prompts', [])})
    validation = {f: person for f, person in people.items() if f not in anchors}
    identity, status, agreement = choose_track(tracked, validation, size, checks)
    against = {s: [] for s in SHIFTS}
    baseline = {s: [] for s in SHIFTS}
    original_overlap = []
    centres = np.full((count, 2, 2), np.nan)
    measured = 0
    for f in range(count):
        g = scene_frame(f)
        iou = overlap(outline(g), original(g))
        if iou is not None:
            original_overlap.append(iou)
        if identity is None or f >= len(tracked):
            continue
        mask = track_mask(tracked[f], identity, size)
        if mask is None:
            continue
        measured += 1
        location = centre(mask)
        mask_area = cv2.countNonZero(mask)
        for shift in SHIFTS:
            target, source = outline(g + shift), original(g + shift)
            if target is not None:
                area, target_centre = projected_stats(g + shift)
                if shift == 0:
                    centres[f] = target_centre, location
                intersection = cv2.countNonZero(mask & target)
                iou = intersection / (area + mask_area - intersection)
                offset = float(np.linalg.norm(location - target_centre) / size[1])
                against[shift].append((f, iou, intersection / area, offset))
            if source is not None:
                baseline[shift].append((f, overlap(source, mask)))
    if identity is not None and not measured:
        status = 'empty'
    by_shift, best = best_alignment(against)
    original_by_shift, original_best = best_alignment(baseline)
    # Disjoint, nonempty masks are a real zero even though no lag can be inferred.
    pairs = against[best or 0]
    ious = [p[1] for p in pairs]
    inside = [p[2] for p in pairs]
    found_previz, found_original, paired = [], [], []
    for f, mask in people.items():
        g = scene_frame(f)
        target = overlap(outline(g + (best or 0)), mask)
        source = overlap(original(g + (original_best or 0)), mask)
        if target is not None:
            found_previz.append(target)
        if source is not None:
            found_original.append(source)
        if target is not None and source is not None:
            paired.append((target, source))
    closer = None
    if paired:
        # The verdict and both displayed scores must describe the same observations.
        found_previz, found_original = zip(*paired)
    requested, reference = median(found_previz), median(found_original)
    if paired and requested != reference:
        closer = 'the original footage' if reference > requested else 'the previz'
    result = {'take': name, 'video': video, 'size': size, 'frames_returned': count, 'frames_expected': len(camera),
              'video_fps': fps, 'scene_fps': rate, 'tracker_status': status, 'tracker_object_id': identity,
              'tracker_person_iou_median': agreement, 'tracker_frames_returned': len(tracked),
              'tracker_prompt_frames': anchors, 'tracker_validation_frames': sorted(validation),
              'person_frames_checked': len(checks), 'person_frames_identified': len(people), 'frames_scored': len(pairs),
              'time_shift_frames': best, 'iou_median_by_shift': by_shift,
              'iou_median': median(ious), 'iou_p10': percentile(ious, 10),
              'iou_against_original_person_median': original_by_shift[original_best or 0], 'original_time_shift_frames': original_best,
              'previz_against_original_person_iou_median': median(original_overlap),
              'found_person_against_previz_iou_median': requested, 'found_person_against_original_iou_median': reference,
              'person_is_closer_to': closer,
              'previz_body_inside_video_person_median': median(inside), 'previz_body_inside_video_person_p10': percentile(inside, 10),
              'centre_offset_share_of_height_median': median([p[3] for p in pairs]),
              'centre_residual': short_motion(centres, fps),
              'frames_without_person': count - measured if identity is not None or status == 'empty' else None,
              'worst_frames': [{'frame': p[0], 'iou': p[1]} for p in sorted(pairs, key=lambda p: p[1])[:3]]}
    report(f'measure_{name}.json', result)


if __name__ == '__main__':
    main()
