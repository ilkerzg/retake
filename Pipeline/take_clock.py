"""Recover a small, *measured* duration mismatch without changing the source audio.

A short return can mean either a cut or a compressed performance. Compare the
same two clocks over the same observed face samples before interpolating. Do
not stretch a short return merely because its frame count differs.
"""
from pathlib import Path
import subprocess

import cv2
import numpy as np

import lib
import take_media as media
from face_motion import face_coordinates, signals


def evidence(source, result):
    """Compare actual time and endpoint-matched time on identical, visible frames."""
    n, count = len(source[0]), len(result[0])
    aligned = np.linspace(0, n - 1, count)
    a, b = np.floor(aligned).astype(int), np.ceil(aligned).astype(int)
    observed = np.isfinite(result).all(axis=0) & np.isfinite(source[:, :count]).all(axis=0)
    observed &= np.isfinite(source[:, a]).all(axis=0) & np.isfinite(source[:, b]).all(axis=0)
    indices = np.flatnonzero(observed)
    stats = {'observations': len(indices), 'apply': False}
    if len(indices) < max(24, count * .6) or np.count_nonzero(indices >= count * 2 / 3) < count * .12:
        return stats
    # The final third is where cumulative drift is greatest. A strong early
    # match alone does not justify inventing missing time at the end.
    tail = indices[indices >= count * 2 / 3]
    def compare(i, feature):
        actual = result[feature, i]
        same = source[feature, i]
        fit = np.interp(aligned[i], np.arange(n), source[feature])
        if min(np.std(x) for x in (actual, same, fit)) < .006:
            return None
        def corr(x):
            return float(np.corrcoef(x, actual)[0, 1])
        return {'native': corr(same), 'matched': corr(fit)}
    for k, label in enumerate(('mouth', 'width', 'corners', 'eyelids', 'brows')):
        stats[label] = compare(indices, k)
    late = stats['late_mouth'] = compare(tail, 0)
    lips = stats['mouth']
    support = [stats[k] for k in ('width', 'corners', 'eyelids', 'brows') if stats[k]]
    if lips and late and support:
        stats['apply'] = (lips['matched'] >= .50 and lips['matched'] - lips['native'] >= .035
                          and late['matched'] - late['native'] >= .035
                          and sum(d['matched'] > d['native'] for d in support) >= 2
                          and min(d['matched'] - d['native'] for d in support) > -.10)
    return stats


def curves(points):
    values = signals(face_coordinates(points)[0])
    return np.array([values['mouth'], values['width'], values['corners'],
                     (values['lid_left'] + values['lid_right']) / 2,
                     (values['brow_left'] + values['brow_right']) / 2])


def interpolate(src, dst, size, count, rate, output_frames):
    """Only adjacent frames, with bidirectional motion and disocclusion checks."""
    cv2.setNumThreads(2)
    w, h = size
    sw, sh = (w + 1) // 2, (h + 1) // 2
    base = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), axis=-1)
    coarse = np.stack(np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32)), axis=-1)
    scale = np.array([w / sw, h / sh], dtype=np.float32)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def small(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    def sample(image, grid):
        return cv2.remap(image, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    def warp(image, flow, inverse, t):
        # Pull each picture towards the intermediate instant. Where forward
        # and reverse disagree, trust the nearer unobstructed observation.
        delta = -t * flow
        offset = -t * sample(flow, coarse + delta)
        rev = sample(inverse, coarse + offset * (1 - 1 / t))
        error = np.linalg.norm(offset + t * rev, axis=2)
        weight = (1 - t) / (1 + error * error)
        warped = sample(image, base + cv2.resize(offset * scale, (w, h)))
        return warped, weight
    capture = cv2.VideoCapture(str(src))
    def read():
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f'Incomplete video: {src.name}')
        return frame, small(frame)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
           '-framerate', str(rate), '-i', '-', '-an', '-c:v', 'libx264', '-threads', '3', '-pix_fmt', 'yuv420p',
           '-crf', '15', '-movflags', '+faststart', str(dst)]
    try:
        previous, grey = read()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            encoder.stdin.write(previous.data)
            k = 1
            for i in range(1, count):
                current, new_grey = read()
                forward = backward = None
                while k * (count - 1) <= i * (output_frames - 1):
                    t = (k * (count - 1) - (i - 1) * (output_frames - 1)) / (output_frames - 1)
                    if t == 1:
                        frame = current
                    else:
                        if forward is None:
                            forward = dis.calc(grey, new_grey, None)
                            backward = dis.calc(new_grey, grey, None)
                        left, u = warp(previous, forward, backward, t)
                        right, v = warp(current, backward, forward, 1 - t)
                        amount = cv2.resize(v / (u + v), (w, h))
                        frame = cv2.blendLinear(left, right, 1 - amount, amount)
                    encoder.stdin.write(frame.data)
                    k += 1
                previous, grey = current, new_grey
            encoder.stdin.close()
            if encoder.wait() or k != output_frames:
                raise IOError('The clock correction did not produce a complete video')
    finally:
        capture.release()


def conform(name, raw, track, size, count, rate):
    """Unmodified model file stays on disk. Only promote a supported timing correction."""
    fps = lib.PROJECT['framesPerSecond']
    if not (0 < lib.N - count <= 4 and abs(rate - fps) < .001):
        return raw
    landmarks = media.ROOT / 'raw/landmarks_source.npz'
    report = media.ROOT / f'raw/timing_{name}.json'
    dest = media.ROOT / f'assets/timed_{name}.mp4'
    key = media.fingerprint([media.digest(raw), media.digest(landmarks), media.digest(track),
                             media.digest(Path(__file__)), lib.N, fps, lib.raw('face_performance')['unobserved_frames']])
    if report.is_file():
        previous = lib.raw('timing_' + name)
        if previous['key'] == key:
            if not previous['apply']:
                return raw
            if dest.exists() and media.digest(dest) == previous['sha256']:
                return dest
    with np.load(landmarks) as source, np.load(track) as result:
        if len(source['points']) != lib.N or len(result['points']) != count or abs(float(result['fps']) - fps) > .001:
            raise ValueError('Video and facial measurements do not share a clock')
        original = curves(source['points'])
        original[:, lib.raw('face_performance')['unobserved_frames']] = np.nan
        stats = evidence(original, curves(result['points']))
    stats.update(key=key, input_frames=count, source_frames=lib.N, fps=fps)
    if stats['apply']:
        pending = dest.with_suffix('.new.mp4')
        try:
            interpolate(raw, pending, size, count, rate, lib.N)
            pending.replace(dest)
        finally:
            pending.unlink(missing_ok=True)
        stats['sha256'] = media.digest(dest)
    media.store(report, stats)
    return dest if stats['apply'] else raw
