"""Optional local background pass. Blender owns camera motion and visible people."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np



class MissingRenderer(RuntimeError):
    pass


def identity(root):
    """Only opt-in takes depend on the survey, RGB-D inputs and renderer implementation."""
    import splat_field as field
    import take_media as media
    from executables import SPLAT_RENDERER
    try:
        data = field.survey(root)
        scene = json.loads((root / 'shot.json').read_text())
        poses = next(c['path'] for c in scene['takes'] if c['name'] == 'original')
        if data['camera'] != media.fingerprint(poses) or data['source'] != media.digest(root / 'segment.mp4'):
            raise field.InvalidSurvey('Source or cameras differ from the survey.')
        code = [Path(__file__), Path(field.__file__), SPLAT_RENDERER / 'capture.mjs', SPLAT_RENDERER / 'package-lock.json']
        return media.fingerprint([data, [media.digest(p) for p in code],
                                  [media.digest(p) for p in field.files(root, data)]])
    except (OSError, KeyError, TypeError, ValueError, StopIteration) as exc:
        raise field.InvalidSurvey('Missing or invalid RGB-D survey evidence.') from exc


def ramp(value, lo, hi):
    t = np.clip((value - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def view_weights(cameras, anchors):
    """Fade distant directions smoothly; never project the back of the set from a front view."""
    directions = np.asarray(cameras)[:, :3, 2]
    observed = np.asarray(anchors)[:, :3, 2]
    cosine = (directions @ observed.T).max(axis=1)
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return (1 - ramp(angle, 30, 60)).astype('f')


# The GPU returns premultiplied linear RGBA8, bottom row first. Convert to OpenCV BGR.
_linear = np.arange(256, dtype='f') / 255
_srgb = np.rint(255 * np.where(_linear <= .0031308, 12.92*_linear, 1.055*_linear**(1/2.4) - .055)).astype('uint8')
_unpremult = _srgb[np.minimum(255, np.rint(np.arange(256)[None, :] * 255 / np.maximum(1, np.arange(256)[:, None]))).astype('uint8')]


def layers(stream, fields, w, h):
    for name in fields:
        raw = stream.read(w * h * 4)
        if len(raw) != w * h * 4:
            raise RuntimeError('Incomplete WebGL2 frame. Check the local renderer log.')
        rgba = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[::-1]
        alpha = rgba[:, :, 3]
        yield name, _unpremult[alpha[:, :, None], rgba[:, :, 2::-1]], alpha


def compose(clay, matte, plates, confidence):
    """Blend only dense, class-compatible evidence, never through a visible person."""
    h, w = clay.shape[:2]
    b, g, r = (x > 127 for x in cv2.split(matte))
    people = r & ~b
    flowers = ~r & g & ~b
    floor = ~r & ~g & ~b
    built = r & ~g & b
    eligible = ~people
    feather = cv2.GaussianBlur(eligible.astype('f'), (0, 0), 1.35) * eligible * confidence
    applied = np.zeros((h, w), 'f')
    out = clay
    for name, color, alpha in plates:
        support = alpha > 195
        if not support.any():
            continue
        # Reject isolated dots and thin fringes that appear/disappear with camera motion.
        small = cv2.resize(support.astype('f'), (max(1, w//4), max(1, h//4)), interpolation=cv2.INTER_AREA)
        radius = max(1, min(w, h) / (320 if name == 'flowers' else 150))
        density = cv2.resize(cv2.GaussianBlur(small, (0, 0), radius), (w, h))
        amount = ramp(alpha.astype('f'), 150, 246) * ramp(density, .28, .89) * feather
        if name == 'background':
            amount *= ~(flowers | floor)
        elif name == 'ground':
            # Some fitted surfaces (decks, paving) are built geometry, not the base plane.
            amount *= (floor | built) * .86
            light = np.clip(cv2.cvtColor(clay, cv2.COLOR_BGR2GRAY).astype('f') / 167, .52, 1.02)
            color = cv2.convertScaleAbs(color * light[:, :, None])
        else:
            amount *= flowers * .87
        if amount.any():
            out = cv2.blendLinear(out, color, 1 - amount, amount)
            applied += (1 - applied) * amount
    coverage = np.count_nonzero(applied >= .5) / max(1, int(eligible.sum()))
    return out, coverage, bool(applied.any())


def composite(folder, clay, prefix, fields, job, weights, destination):
    """Stream layers directly to the compositor without a per-frame RGBA cache."""
    from executables import SPLAT_RENDERER, splat_browser
    from measure_classes import video_info
    from splat_field import image
    w, h = job['size']
    rate = job['framesPerSecond']
    cameras = job['takes'][0]['path']
    size, count, fps = video_info(clay)
    if size != (w, h) or count != len(cameras) or abs(rate - fps) > .001:
        raise ValueError('Incomplete or mistimed Blender input.')
    spec = {'width': w, 'height': h, 'lens': job['focalPixels'], 'fields': fields,
            'cameras': [cam for cam, weight in zip(cameras, weights) if weight > 0]}
    (folder / 'capture.json').write_text(json.dumps(spec, allow_nan=False))
    command = ['node', SPLAT_RENDERER / 'capture.mjs', splat_browser(), folder]
    encode = ['ffmpeg', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
              '-r', str(rate), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '13', '-threads', '4',
              '-pix_fmt', 'yuv420p', '-movflags', '+faststart', destination]
    allowed = ('HOME', 'PATH', 'TMPDIR', 'XDG_RUNTIME_DIR', 'LANG', 'TERN_PANE', 'TERN_WINDOW_KEY', 'TERN_DAEMON_SOCKET')
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    source = cv2.VideoCapture(str(clay))
    coverage, unchanged = [], 0
    try:
        with (folder / 'capture.log').open('w+') as log, \
             subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env) as gpu, \
             subprocess.Popen(encode, stdin=subprocess.PIPE) as encoder:
            try:
                for i, weight in enumerate(weights):
                    ok, frame = source.read()
                    if not ok:
                        raise ValueError(f'Cannot decode Blender frame {i}.')
                    share, used = 0., False
                    if weight > 0:
                        matte = image(folder / f'{prefix}-classes-{i+1:04d}.png', (h, w), cv2.IMREAD_COLOR)
                        frame, share, used = compose(frame, matte, layers(gpu.stdout, fields, w, h), weight)
                    coverage.append(round(share, 6))
                    unchanged += not used
                    encoder.stdin.write(frame.data)
                encoder.stdin.close()
                if gpu.wait(timeout=30) or encoder.wait(timeout=30):
                    raise RuntimeError('Splat capture or video encoding failed.')
            except RuntimeError as exc:
                log.seek(0)
                raise RuntimeError(f'{exc} {log.read()[-1200:]}') from exc
            finally:
                if gpu.poll() is None:
                    gpu.terminate()
                if encoder.poll() is None:
                    encoder.terminate()
    finally:
        source.release()
    return coverage, unchanged


def render(media, path, base, blender):
    """Use a private dense class job, retaining only the normal sparse measurement frames."""
    import splat_field as field
    from executables import splat_runtime
    root = media.ROOT
    job = json.loads(path.read_text())
    name = job['takes'][0]['name']
    prefix = 'previz-' + name
    scene = json.loads((root / 'shot.json').read_text())
    survey = field.survey(root)
    original = next(c['path'] for c in scene['takes'] if c['name'] == 'original')
    cameras = job['takes'][0]['path']
    weights = view_weights(cameras, [original[v['frame']] for v in survey['views']])
    with tempfile.TemporaryDirectory(dir=root / 'tmp') as scratch:
        folder = Path(scratch)
        fields = field.build(root, scene, survey, folder) if weights.any() else {}
        if fields and not all(splat_runtime().values()):
            raise MissingRenderer('Install the optional splat renderer before previewing.')
        samples = set(job['classes'])
        if fields:
            samples.update(i+1 for i, weight in enumerate(weights) if weight > 0)
        private = folder / 'blender.json'
        media.store(private, dict(job, output=str(folder / 'previz'), classes=sorted(samples), video=base is None))
        blender(private)
        clay = base or folder / (prefix + '.mp4')
        output = folder / 'composite.mp4'
        if fields:
            coverage, unchanged = composite(folder, clay, prefix, fields, job, weights, output)
        else:
            coverage, unchanged = [0.] * len(cameras), len(cameras)
        if unchanged == len(cameras):
            # Preserve the exact Blender bitstream when no supported pixels were available.
            if base:
                shutil.copyfile(clay, output)
            else:
                output = clay
        for i in job['classes']:
            mask = folder / f'{prefix}-classes-{i:04d}.png'
            mask.replace(media.SHOT / mask.name)
        output.replace(media.SHOT / (prefix + '.mp4'))
    second = round(job['framesPerSecond'])
    return {'points': sum(fields.values()), 'blender_only_frames': unchanged,
            'mean': round(float(np.mean(coverage)), 4), 'first_second': round(float(np.mean(coverage[:second])), 4),
            'last_second': round(float(np.mean(coverage[-second:])), 4), 'by_frame': coverage}
