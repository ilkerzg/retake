"""Drive the stabilized 3D head with same-frame facial observations, not another moment of speech.

face_motion.py build                -> assets/performance.npy, shot/face.mp4, raw/face_performance.json
face_motion.py targets <take>       -> tmp/face_targets_<take>.npy, for the fal face detector
face_motion.py score <take>         -> raw/performance_<take>.json, at the actual playback timestamps

Apertures are measured relative to eye separation in the head's own coordinates. These
are motion proxies, not verification of identity, phonemes, or whether someone is talking.
"""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

import lib

ROOT = Path(lib.ROOT)
RAW = ROOT / 'raw'
W, H, N = lib.W, lib.H, lib.N
FPS = lib.PROJECT['framesPerSecond']


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def basis(x, up):
    x = unit(x)
    z = unit(np.cross(x, up))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def head_axes(joints):
    names = lib.raw('body_shot_000')['result']['metadata']['keypoint_names']
    def at(name):
        return joints[:, names.index(name)]
    eyes = at('left-eye') - at('right-eye')
    tip = at('nose')
    forward = tip - (at('left-ear') + at('right-ear')) / 2
    return tip, basis(eyes, np.cross(forward, eyes)), np.linalg.norm(eyes, axis=1)


def face_coordinates(points):
    # The detector's z has the same units and sign convention as image x and y (z away).
    xyz = points * [1., -1., -1.]
    span = (xyz[:, 263] + xyz[:, 362] - xyz[:, 33] - xyz[:, 133]) / 2
    axes = basis(span, xyz[:, 168] - xyz[:, 2])
    scale = np.linalg.norm(span, axis=1)
    local = (xyz - xyz[:, 1:2]) @ axes / np.maximum(scale[:, None, None], 1e-6)
    return local, axes, scale


def signals(local):
    # Average several vertices of the inner contour. A blink closes a lid, it does not
    # move the whole eye when the actor nods. The sign of each separation matters.
    def opening(above, below):
        return np.maximum((local[:, above, 1] - local[:, below, 1]).mean(axis=1), 0.)
    return {'mouth': opening([82, 13, 312], [87, 14, 317]),
            'lid_left': opening([385, 386, 387], [380, 374, 373]),
            'lid_right': opening([160, 159, 158], [144, 145, 153]),
            'brow_left': (local[:, [336, 334, 300], 1].mean(axis=1) - local[:, 362, 1]),
            'brow_right': (local[:, [107, 105, 70], 1].mean(axis=1) - local[:, 133, 1]),
            'width': local[:, 291, 0] - local[:, 61, 0],
            'corners': (local[:, 61, 1] + local[:, 291, 1]) / 2 - local[:, 13, 1]}


def camera_data(name):
    path = ROOT / ('shot.json' if name == 'original' else f'takes/{name}.json')
    job = json.loads(path.read_text())
    matrices = np.array(next(t['path'] for t in job['takes'] if t['name'] == name))
    return job, matrices


def targets(name):
    job, cameras = camera_data(name)
    joints = np.load(ROOT / 'assets/joints_shot.npy')
    tip, axes, span = head_axes(joints)
    # Use the centre of the cranium rather than the tip of the nose, which can project
    # behind the hair at a steep angle. Radius is in units of picture width.
    centre = tip + axes[:, :, 1] * 0.025 - axes[:, :, 2] * 0.075
    q = np.einsum('fi,fij->fj', centre - cameras[:, :3, 3], cameras[:, :3, :3])
    xy, depth = lib.project(q, job['focalPixels'])
    radius = 3.5 * span * job['focalPixels'] / np.maximum(depth, 0.05)
    result = np.column_stack((xy[:, 0] / W, xy[:, 1] / H, radius / W))
    np.save(ROOT / 'tmp' / f'face_targets_{name}.npy', result)


def connected_head(local, faces):
    """Do not drive the fingers resting on a cheek, even if they are closer than the ear."""
    x, y, z = local.T
    region = (abs(x) < .12) & (y > -.115) & (y < .2) & (z > -.28) & (z < .035)
    triangles = faces[region[faces].all(axis=1)]
    a, b, c = triangles.T
    rows, cols = np.concatenate((a, b, c)), np.concatenate((b, c, a))
    graph = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(len(local), len(local)))
    _, labels = connected_components(graph, directed=False)
    return np.flatnonzero(labels == labels[np.argmin(np.sum(local**2, axis=1))])


def face_rig(body, joints, triangles, cameras, focal, points, valid):
    """One rest shape across all views; move it in head space, blend to the neck."""
    origin, axes, span = head_axes(joints)
    local = (body[::6] - origin[::6, None]) @ axes[::6]
    rest = np.median(local, axis=0)
    head = connected_head(rest, triangles)
    if len(head) < 100:
        raise ValueError('No connected head surface at the tracked nose')
    base = rest[head].astype(float)
    x, y, z = base.T
    local_face, tracked_axes, _ = face_coordinates(points)
    curves = signals(local_face)
    times = np.arange(len(points))
    good = times[valid]
    # Retain one-frame consonants and eyelid closures. Unsupported gaps fade out rather
    # than continuing the last seen expression indefinitely.
    def filtered(values, sigma=.6):
        flat = values.reshape(len(values), -1)
        out = np.stack([np.interp(times, good, c[valid]) for c in flat.T], axis=1)
        return gaussian_filter1d(out, sigma, axis=0, mode='nearest').reshape(values.shape)
    nearest = np.min(np.abs(times[:, None] - good), axis=1)
    trust = np.clip(1 - np.maximum(0, nearest - 1) / 3, 0, 1)
    size = float(np.median(span))
    def motion(key):
        return filtered(curves[key])
    def change(key):
        return (motion(key) - np.median(curves[key][valid])) * size
    # Calibrate the detector's anatomical frame to this particular SAM head. Correct
    # fast turns that torso smoothing would otherwise erase. Do not fit an absolute
    # depth from a 2D landmark track.
    observed = cameras[:, :3, :3] @ tracked_axes
    correction = Rotation.from_matrix(observed[valid].transpose(0, 2, 1) @ axes[valid]).mean().as_matrix()
    residual = np.zeros((N, 3))
    residual[valid] = Rotation.from_matrix(axes[valid].transpose(0, 2, 1) @ observed[valid] @ correction).as_rotvec()
    residual = filtered(residual, 1.1)
    residual *= (trust * np.minimum(1, np.deg2rad(12) / np.maximum(np.linalg.norm(residual, axis=1), 1e-6)))[:, None]
    rotation = axes @ Rotation.from_rotvec(residual).as_matrix()
    q = np.einsum('fi,fij->fj', origin - cameras[:, :3, 3], cameras[:, :3, :3])
    xy, depth = lib.project(q, focal)
    error = (points[:, 1, :2] - xy) * depth[:, None] / focal * [1, -1]
    bias = np.median(error[valid], axis=0)
    shift = filtered(error - bias, 1.0)
    shift *= (trust * np.minimum(1, .012 / np.maximum(np.linalg.norm(shift, axis=1), 1e-6)))[:, None]
    position = origin + np.einsum('fij,fj->fi', cameras[:, :3, :2], shift)
    # Locate the inner crease in the subject's actual lip topology, rather than
    # assuming a vertex id or the same mouth height for every actor.
    bands = np.linspace(0., .024, 7)
    crease = []
    for d in bands:
        lane = (abs(abs(x) - d) < .0025) & (y < -.023) & (y > -.047) & (z > -.042)
        if not lane.any():
            raise ValueError('The face mesh has no measurable lip crease')
        crease.append(np.median(y[lane & (z <= np.percentile(z[lane], 20))]))
    line = y - np.interp(abs(x), bands, crease)
    jaw = np.clip(.5 - line / .0025, 0, 1)
    aperture = np.clip(motion('mouth') * size, 0, .03)
    # Use a stable subject-specific resting width and lip-corner height as well as
    # the changes. SAM's neutral mouth is about 50 mm wide, with neutral corners
    # slightly below its centre. Depth from a single face detector is not metric.
    width = np.clip(motion('width') * size - .050, -.016, .019)
    smile = np.clip(motion('corners') * size + .003, -.012, .013)
    edge = np.clip((z + .07) / .025, 0, 1)
    lips = np.exp(-(x / .028)**4 - (line / .019)**2) * edge
    chin = np.exp(-(x / .047)**4 - (line / .06)**2) * edge
    corners = np.exp(-((abs(x) - .025) / .015)**2 - (line / .013)**2) * edge
    lid_controls = []
    for side, sign in [('left', 1), ('right', -1)]:
        centre = np.median(((joints[:, 1 if sign == 1 else 2, :] - origin)[:, None] @ axes)[:, 0], axis=0)
        dx, dy = x - centre[0], y - centre[1]
        lid = np.exp(-(dx / .015)**4 - (dy / .009)**2) * edge
        brow = np.exp(-(dx / .024)**4 - ((dy - .023) / .012)**2) * edge
        opening = motion('lid_' + side)
        closed = np.clip(1 - opening / max(np.percentile(opening, 90), .04), 0, 1)
        lid_controls.append((closed, lid * np.clip(dy + .002, -.004, .009),
                             np.clip(change('brow_' + side), -.009, .009), brow))
    # Broad changes of proportion only, from medians over the entire shot. Resolve
    # hair, ears and individual knuckles from the body, not the face detector.
    shape = np.median(local_face[valid], axis=0) * size
    jaw_span = np.clip((shape[397, 0] - shape[172, 0]) / .120, .9, 1.1)
    jaw_weight = np.exp(-((y + .045) / .034)**2 - ((z + .060) / .060)**2)
    chin_offset = np.clip(shape[152, 1] + .08, -.009, .009)
    identity = base.copy()
    identity[:, 0] *= 1 + jaw_weight * (jaw_span - 1)
    identity[:, 1] += chin_offset * np.exp(-((y + .078) / .021)**2 - (x / .035)**2) * edge
    identity[:, 1] += np.clip(shape[13, 1] + .035, -.005, .005) * lips
    weight = np.clip((y + .109) / .041, 0., 1.)[:, None]
    weight *= weight * (3 - 2 * weight)
    out = np.lib.format.open_memmap(ROOT / 'assets/performance.npy', mode='w+', dtype='float32', shape=body.shape)
    for f in times:
        surface = identity.copy()
        surface[:, 0] += width[f] * (np.clip(x / .025, -1, 1) * (lips + corners) * .34)
        surface[:, 1] += smile[f] * corners + aperture[f] * ((.20 - .58 * jaw) * lips - .42 * jaw * chin)
        surface[:, 2] -= aperture[f] * (.45 * lips * np.exp(-(line / .002)**2) + .13 * jaw * chin)
        for closed, lids, lift, brow in lid_controls:
            surface[:, 1] += lift[f] * brow - closed[f] * lids
        driven = surface @ rotation[f].T + position[f]
        out[f] = body[f]
        out[f, head] = body[f, head] + (driven - body[f, head]) * (weight * trust[f])
    out.flush()
    return {'rig_vertices': len(head), 'inner_lip_target_mm_p05_p95': (1000 * np.percentile(aperture[valid], [5, 95])).tolist(),
            'head_pose_correction_degrees_p90': float(np.rad2deg(np.percentile(np.linalg.norm(residual, axis=1), 90))),
            'nose_bias_mm': (bias * 1000).tolist(), 'jaw_width_factor': float(jaw_span),
            'chin_offset_mm': float(chin_offset * 1000)}


def face_video(points, valid):
    """Remove full-frame composition from the motion reference but retain every original timestamp."""
    xy = points[:, :, :2]
    centre = (xy.min(axis=1) + xy.max(axis=1)) / 2
    index = np.arange(len(xy))
    centre = np.stack([np.interp(index, index[valid], c[valid]) for c in centre.T], axis=1)
    centre = gaussian_filter1d(centre, 2, axis=0, mode='nearest')
    side = float(np.percentile(np.ptp(xy[valid], axis=1).max(axis=1), 95) * 1.48)
    # A person-only SAM mask cuts holes exactly where the phone or spectacles
    # touch the face. Preserve the original pixels inside the actual attached
    # prop projection; do not give the model a grey phone-shaped cutout.
    job, cameras = camera_data('original')
    props = lib.raw('attached_props')
    relevant = {r['name'] for r in props['report'] if r['kind'] in ('phone', 'glasses')}
    near_face = [np.load(a['vertices'], mmap_mode='r') for a in props['animated'] if a['name'] in relevant]
    dst = ROOT / 'shot/face.mp4'
    temporary = dst.with_suffix('.new.mp4')
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '512x512', '-r', str(FPS), '-i', '-',
            '-c:v', 'libx264', '-crf', '15', '-pix_fmt', 'yuv420p', '-an', str(temporary)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for f, (cx, cy) in enumerate(centre):
            image = cv2.imread(str(ROOT / f'shot/frames/{f:03d}.jpg'))
            mask = cv2.imread(str(ROOT / f'shot/masks/{f:03d}.png'), cv2.IMREAD_GRAYSCALE)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
            for prop in near_face:
                uv, z = lib.project((prop[f] - cameras[f, :3, 3]) @ cameras[f, :3, :3], job['focalPixels'])
                if (z > .05).all():
                    outline = cv2.convexHull(np.rint(uv).astype(np.int32))
                    cv2.fillConvexPoly(mask, outline, 255)
                    cv2.polylines(mask, [outline], True, 255, thickness=max(4, round(side * .06)))
            transform = np.array([[side / 512, 0, cx - side / 2], [0, side / 512, cy - side / 2]])
            crop = cv2.warpAffine(image, transform, (512, 512), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            alpha = cv2.warpAffine(mask, transform, (512, 512), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            alpha = cv2.GaussianBlur(alpha, (13, 13), 3).astype('float32')[:, :, None] / 255
            proc.stdin.write((crop * alpha + 118 * (1 - alpha)).astype('uint8').tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Could not write the synchronized facial reference')
    temporary.replace(dst)


def build():
    job, cameras = camera_data('original')
    with np.load(RAW / 'landmarks_source.npz') as track:
        points = track['points']
        if len(points) != N or abs(float(track['fps']) - FPS) > .001 or tuple(track['size']) != (W, H):
            raise ValueError('The face track and source do not share a camera or clock')
    body = np.load(ROOT / 'assets/dancer_shot.npy', mmap_mode='r')
    joints = np.load(ROOT / 'assets/joints_shot.npy')
    origin, _, span = head_axes(joints)
    xy, depth = lib.project(np.einsum('fi,fij->fj', origin - cameras[:, :3, 3], cameras[:, :3, :3]), job['focalPixels'])
    valid = np.isfinite(points).all(axis=(1, 2)) & (np.linalg.norm(points[:, 1, :2] - xy, axis=1) < span * job['focalPixels'] / depth)
    report = {'frames_detected': int(valid.sum()), 'frames_total': N, 'landmarks': points.shape[1],
              'unobserved_frames': np.flatnonzero(~valid).tolist(), 'active': bool(valid.mean() >= .75)}
    if report['active']:
        _, faces = lib.read_ply(job['animated'][0]['ply'])
        report.update(face_rig(body, joints, faces, cameras, job['focalPixels'], points, valid))
        face_video(points, valid)
    else:
        report['reason'] = 'Insufficient face coverage on the tracked subject; no expression rig was applied.'
    (RAW / 'face_performance.json').write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps(report))


def score(name):
    with np.load(RAW / 'landmarks_source.npz') as source, np.load(RAW / f'landmarks_{name}.npz') as final:
        src = signals(face_coordinates(source['points'])[0])
        dst = signals(face_coordinates(final['points'])[0])
        index = np.rint(np.arange(len(dst['mouth'])) * float(source['fps']) / float(final['fps'])).astype(int)
    index = index[index < N]
    missing = set(lib.raw('face_performance').get('unobserved_frames', []))
    paired = np.isfinite(dst['mouth'][:len(index)]) & np.isfinite(src['mouth'][index]) & ~np.isin(index, list(missing))
    report = {'frames_compared': int(paired.sum()), 'frames_returned': len(index), 'coverage': float(paired.mean())}
    def features(data):
        return {'mouth': data['mouth'], 'blink': -(data['lid_left'] + data['lid_right']) / 2,
                'brow': (data['brow_left'] + data['brow_right']) / 2, 'smile': data['corners']}
    measured = features(dst)
    for key, curve in features(src).items():
        a, b = curve[index[paired]], measured[key][:len(index)][paired]
        enough = len(a) >= max(12, len(index) // 3) and min(np.std(a), np.std(b)) > .003
        report[f'{key}_correlation'] = float(np.corrcoef(a, b)[0, 1]) if enough else None
    (RAW / f'performance_{name}.json').write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps(report))


if __name__ == '__main__':
    {'build': build, 'score': score, 'targets': targets}[sys.argv[1]](*sys.argv[2:])
