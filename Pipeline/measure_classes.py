"""Compare SAM image detections with the simultaneous, visible Blender classes.

measure_classes.py frames <take> <video>           write tmp/check_<take>_<video frame>.jpg
measure_classes.py score <take> <video> [flowers]  write raw/classes_<take>.json

Video/check indices start at zero. PNG numbers start at one. Borrowed takes
use the source's class pass, never its SAM detections or its score. Class
compliance is measured at the requested time, not at an optimised body lag.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import lib
from take_media import measurement_id

ROOT = Path(lib.ROOT)
RATE = lib.PROJECT.get('framesPerSecond', 24)


def source_of(name):
    sources = {t['name']: t['previz_of'] for t in lib.PROJECT.get('takes', []) if t.get('previz_of')}
    visited = set()
    while name in sources:
        if name in visited:
            raise ValueError(f'Cyclic previz_of at {name}')
        visited.add(name)
        name = sources[name]
    return name


def load_take(name):
    source = source_of(name)
    path = ROOT / 'takes' / f'{source}.json'
    job = json.loads((path if source != 'original' and path.exists() else ROOT / 'shot.json').read_text())
    camera = next((t['path'] for t in job['takes'] if t['name'] == source), None)
    if not camera:
        raise ValueError(f'No camera path for {source}')
    return job, camera


def video_info(path):
    capture = cv2.VideoCapture(str(path))
    try:
        width, height, frames = (int(capture.get(prop)) for prop in
                                 (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or min(width, height, frames) <= 0 or not 0 < fps < float('inf'):
            raise ValueError(f'Cannot read video metadata: {path}')
        return (width, height), frames, fps
    finally:
        capture.release()


def pictures(path, indices):
    if not indices:
        return
    capture = cv2.VideoCapture(str(path))
    try:
        for f in range(max(indices) + 1):
            if not capture.grab():
                raise ValueError(f'Cannot decode frame {f} of {path}')
            if f in indices:
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f'Cannot retrieve frame {f} of {path}')
                yield f, image
    finally:
        capture.release()


def decode(rle, size):
    return lib.rle_decode(rle, *size).view(np.uint8)


def person_checks(take):
    return sorted(int(p.stem.split('_')[-1]) for p in (ROOT / 'raw').glob(f'check_{measurement_id(take)}_person_[0-9]*.json')
                  if p.stem.split('_')[-1].isdigit())


def detections(take, frame, size, prompt='person'):
    """None means not checked; an empty list is a successful, negative check."""
    path = ROOT / 'raw' / f'check_{measurement_id(take)}_{prompt}_{frame:03d}.json'
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    result = data.get('result')
    if data.get('error') or not isinstance(result, dict) or 'rle' not in result:
        raise ValueError(f'No SAM image result in {path.name}')
    runs = result['rle'] or []
    masks = [decode(rle, size) for rle in (runs if isinstance(runs, list) else [runs])]
    return [m for m in masks if m.any()]


def median(values):
    return float(np.median(values)) if values else None


def report(filename, data):
    text = json.dumps(data, indent=1, allow_nan=False)
    (ROOT / 'raw' / filename).write_text(text)
    print(text)


def group_mask(masks, size):
    result = np.zeros(size[::-1], np.uint8)
    for mask in masks:
        result |= mask
    return result


def class_frames(take, frames, fps):
    """Map video frame -> (zero-based scene frame, class PNG or class video frame)."""
    source = source_of(take)
    for owner in dict.fromkeys([source, take]):
        prefix = f'previz-{owner}-classes'
        movie = ROOT / 'shot' / f'{prefix}.mp4'
        stills = {int(path.stem.split('-')[-1]) - 1: path
                  for path in (ROOT / 'shot').glob(f'{prefix}-[0-9][0-9][0-9][0-9].png')}
        if stills or movie.exists():
            break
    job = ROOT / 'takes' / f'{source}.json'
    metadata = json.loads(job.read_text()) if job.exists() else {}
    rate = metadata.get('framesPerSecond', RATE)
    declared = metadata.get('classes')
    if isinstance(declared, list) and declared:
        samples = sorted(n - 1 for n in declared)
    elif stills:
        samples = sorted(stills)
    else:
        samples = range(0, lib.N, 12)
    movie_count, movie_fps = video_info(movie)[1:] if movie.exists() else (0, rate)
    pairs = {}
    for g in samples:
        f = round(g * fps / rate)
        if not 0 <= g < lib.N or not 0 <= f < frames:
            continue
        index = round(g * movie_fps / rate)
        pairs[f] = (g, stills.get(g, index if index < movie_count else None))
    # Keep person sampling available when class files were not retained.
    if not any(src is not None for _, src in pairs.values()):
        pairs = {round(g * fps / rate): (g, None) for g in range(0, lib.N, 12) if round(g * fps / rate) < frames}
    return owner, movie, pairs


def score(take, video, size, owner, movie, pairs, flowers):
    valid = {f: pair for f, pair in pairs.items() if pair[1] is not None}
    result = {'take': take, 'previz_of': source_of(take), 'class_source': owner if valid else None,
              'frames': sorted(valid), 'previz_frames': [valid[f][0] for f in sorted(valid)],
              'missing_class_frames': [f for f in pairs if f not in valid]}
    if not valid:
        result['reason'] = 'No matching previz class frames available'
    indices = {src for _, src in valid.values() if isinstance(src, int)}
    movies = dict(pictures(movie, indices))
    checks = {'people': 'person'}
    if flowers:
        checks['flowers'] = 'flowers'
    stats = {key: {'invented': [], 'missing': [], 'seen': [], 'expected': [], 'unchecked': []} for key in checks}
    sky_video, sky_previz = [], []
    margin = np.ones((2 * round(0.025 * size[1]) + 1,) * 2, np.uint8)
    for f, picture in pictures(video, valid):
        _, src = valid[f]
        truth = movies[src] if isinstance(src, int) else cv2.imread(str(src))
        if truth is None:
            raise ValueError(f'Cannot read {src}')
        if truth.shape[:2] != size[::-1]:
            truth = cv2.resize(truth, size, interpolation=cv2.INTER_NEAREST)
        # Blender colours people red/yellow, flowers green, sky white.
        b, g, r = (truth[:, :, c] > 128 for c in range(3))
        for key, prompt in checks.items():
            masks = detections(take, f, size, prompt)
            stat = stats[key]
            if masks is None:
                stat['unchecked'].append(f)
                continue
            seen = group_mask(masks, size)
            there = (r & ~b if key == 'people' else ~r & g & ~b).astype(np.uint8)
            a, b_count = cv2.countNonZero(seen), cv2.countNonZero(there)
            stat['seen'].append(100 * a / seen.size)
            stat['expected'].append(100 * b_count / there.size)
            if a:
                stat['invented'].append(cv2.countNonZero(seen & ~cv2.dilate(there, margin)) / a)
            if b_count:
                stat['missing'].append(cv2.countNonZero(there & ~cv2.dilate(seen, margin)) / b_count)
        blue, red = picture[:, :, 0], picture[:, :, 2]
        sky_video.append(float(100 * ((blue > 140) & (cv2.subtract(blue, red) > 25)).mean()))
        sky_previz.append(float(100 * (r & g & b).mean()))
    for key, stat in stats.items():
        result[key] = {'invented_share_median': median(stat['invented']), 'invented_share_max': max(stat['invented'], default=None),
                       'missing_share_median': median(stat['missing']), 'missing_share_max': max(stat['missing'], default=None),
                       'area_in_video_percent': median(stat['seen']), 'area_in_previz_percent': median(stat['expected']),
                       'frames_checked': len(stat['seen']), 'unchecked_frames': stat['unchecked']}
    if valid and not result['people']['frames_checked']:
        result['reason'] = 'No person detections available at the matching video frames'
    result['sky'] = {'video_percent_median': median(sky_video), 'previz_percent_median': median(sky_previz),
                     'video_method': 'Bright blue pixel proxy, not semantic sky segmentation'}
    report(f'classes_{take}.json', result)


def main():
    mode, take, video = sys.argv[1:4]
    size, frames, fps = video_info(video)
    owner, movie, pairs = class_frames(take, frames, fps)
    if mode == 'frames':
        for f, picture in pictures(video, pairs):
            path = ROOT / 'tmp' / f'check_{measurement_id(take)}_{f:03d}.jpg'
            if not cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f'Cannot write {path}')
        print(json.dumps(sorted(pairs)))
    elif mode == 'score':
        score(take, video, size, owner, movie, pairs, lib.PROJECT.get('measure_flowers', 'flowers' in sys.argv[4:]))
    else:
        sys.exit('Expected frames or score')


if __name__ == '__main__':
    main()
