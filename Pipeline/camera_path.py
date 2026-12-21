"""The original camera's path over the clip, from MoGe depth of key frames.

Between two key frames, points of the standing scene are matched in the pictures; the earlier
frame's depth makes them 3D, and the later camera is solved from where they land (PnP, RANSAC).
People are left out. Poses are chained from frame 0, whose camera is the scene's frame:
x right, y up, looking down -z, in frame 0's MoGe metres. Frames are counted from the first frame
of the 6 second segment; the clip goes on after it.

Key frames solved in an earlier run keep their cameras: only new ones are solved, so what was
built on the earlier cameras stays valid.

Checked three ways and written out with the path: how many matches agree with each solved pose
and how far off they land; whether going from a key frame straight to the one after next ends
where the two single steps end; and the same over long spans, where slow drift would show.
"""
import glob, json, os, sys
import cv2
import numpy as np

ROOT = os.environ['RETAKE_PROJECT']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import W, H, N
OUT = f'{ROOT}/raw/camera_path.json'
cv2.setRNGSeed(7)
keys = sorted(int(os.path.basename(p)[11:14]) for p in glob.glob(f'{ROOT}/assets/moge_depth_*.npy'))
if len(keys) < 2 or keys[0] != 0:
    sys.exit('Camera tracking needs the first depth map and at least one later depth map.')
focals = {k: json.load(open(f'{ROOT}/raw/moge_{k:03d}.json'))['result']['intrinsics'][0][0] * W for k in keys}
old = json.load(open(OUT)) if os.path.exists(OUT) else None
# One focal length for the whole clip, fixed by the first run.
focal = old['summary']['focal_px'] if old else float(np.median(list(focals.values())))
# Pixel centres sit at whole numbers for OpenCV; the principal point is the middle of the picture.
K = np.array([[focal, 0, W / 2 - 0.5], [0, focal, H / 2 - 0.5], [0, 0, 1]])
flip = np.diag([1.0, -1.0, -1.0])
sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
matcher = cv2.BFMatcher(cv2.NORM_L2)

poses, scales, links, closure, long_closure = {keys[0]: (np.eye(3), np.zeros(3))}, {keys[0]: 1.0}, [], [], []
if old:
    for k, m, scale in zip(old['keys'], old['camera_to_scene'], old['depth_scale']):
        m = np.array(m)
        R = (flip @ m[:3, :3] @ flip).T
        poses[k], scales[k] = (R, -R @ (flip @ m[:3, 3])), scale
    links, closure, long_closure = old['links'], old['closure'], old['long_closure']
new = [k for k in keys if k not in poses]
# Features are only needed where something is solved: new frames and the few before them.
needed = set(new) | {k for k in keys if new and k >= keys[max(keys.index(new[0]) - 17, 0)]} if new else set()

frames = {}
for k in sorted(needed):
    gray = cv2.imread(f'{ROOT}/shot/frames/{k:03d}.jpg', cv2.IMREAD_GRAYSCALE)
    # A frame MoGe read with another focal length has its depths stretched by the same factor,
    # which leaves every point on its pixel.
    depth = np.load(f'{ROOT}/assets/moge_depth_{k:03d}.npy').astype(np.float64) * (focal / focals[k])
    people = f'{ROOT}/shot/people/{k:03d}.png'
    moving = cv2.imread(people if os.path.exists(people) else f'{ROOT}/shot/masks/{k:03d}.png', cv2.IMREAD_GRAYSCALE) > 0
    allowed = (~cv2.dilate(moving.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)).astype(np.uint8) * 255
    points, descriptors = sift.detectAndCompute(gray, allowed)
    xy = np.array([p.pt for p in points], np.float64)
    # Depth under each point: the middle of a small window, and only where the surface is not an edge.
    z = np.full(len(xy), np.nan)
    for n, (x, y) in enumerate(np.round(xy).astype(int)):
        window = depth[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
        valid = window[np.isfinite(window)]
        if len(valid) >= 6 and valid.max() / valid.min() < 1.06:
            z[n] = np.median(valid)
    frames[k] = {'xy': xy, 'descriptors': descriptors, 'z': z}


class TooFew(Exception):
    pass


def points3d(frame, index, scale):
    """Points of a frame in its camera (x right, y down, z forward), in frame 0's metres."""
    xy, z = frames[frame]['xy'][index], frames[frame]['z'][index] / scale
    return np.stack([(xy[:, 0] - K[0, 2]) * z / focal, (xy[:, 1] - K[1, 2]) * z / focal, z], axis=1)


STEP = 0.35        # metres a hand-held camera can move in a quarter of a second


def rays(xy):
    """Unit directions through pixels, in the camera's frame (x right, y down, z forward)."""
    d = np.stack([(xy[:, 0] - K[0, 2]) / focal, (xy[:, 1] - K[1, 2]) / focal, np.ones(len(xy))], axis=1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def turn_from(a, b):
    """The rotation that carries directions a onto directions b, least squares."""
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def turn_between(a, b, tolerance=2.0, tries=1500):
    """The turn most matched directions agree with (RANSAC over pairs of matches), and which do."""
    rng = np.random.default_rng(7)
    limit = np.cos(tolerance / focal)
    best = np.zeros(len(a), bool)
    for _ in range(tries):
        pick = rng.choice(len(a), 2, replace=False)
        fits = np.einsum('ij,ij->i', a @ turn_from(a[pick], b[pick]).T, b) > limit
        if fits.sum() > best.sum():
            best = fits
    for _ in range(3):
        if best.sum() < 3:
            break
        best = np.einsum('ij,ij->i', a @ turn_from(a[best], b[best]).T, b) > limit
    return (turn_from(a[best], b[best]) if best.sum() >= 3 else np.eye(3)), best


def solve(a, b, scale_a):
    """Camera b from camera a: x_b = R x_a + t, and b's depth scale in frame 0's metres.

    Where few points agree, or the solved step is longer than a person carries a camera in that
    time, the points cannot tell moving from turning. The camera is then taken to have only
    turned, which needs no depth: the turn is read from how the picture itself shifted.
    """
    if min(len(frames[f]['xy']) for f in (a, b)) < 2:
        raise TooFew(f'{a}->{b}: too few visible background features')
    pairs = matcher.knnMatch(frames[a]['descriptors'], frames[b]['descriptors'], k=2)
    every = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    good = [m for m in every if np.isfinite(frames[a]['z'][m.queryIdx])]
    if len(good) < 40:
        raise TooFew(f'{a}->{b}: {len(good)} matches')
    ia, ib = np.array([m.queryIdx for m in good]), np.array([m.trainIdx for m in good])
    world, image = points3d(a, ia, scale_a), frames[b]['xy'][ib]
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(world, image, K, None, iterationsCount=5000, reprojectionError=2.0, confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
    model = 'moved and turned'
    if ok and inliers is not None and len(inliers) >= 30:
        inliers = inliers[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(world[inliers], image[inliers], K, None, rvec, tvec)
        R = cv2.Rodrigues(rvec)[0]
    if not ok or inliers is None or len(inliers) < 150 or np.linalg.norm(tvec) > STEP * abs(b - a) / 6:
        ea, eb = np.array([m.queryIdx for m in every]), np.array([m.trainIdx for m in every])
        turn, kept = turn_between(rays(frames[a]['xy'][ea]), rays(frames[b]['xy'][eb]))
        agreeing = set(eb[kept].tolist())
        with_depth = np.array([n for n, m in enumerate(good) if m.trainIdx in agreeing], int)
        if kept.sum() >= 30 and len(with_depth) >= 20:
            R, tvec, inliers, model = turn, np.zeros((3, 1)), with_depth, 'turned only'
        elif ok and inliers is not None and len(inliers) >= 30:
            # Neither reading is sound here. The solved turn is kept and its step cut to what a
            # person can do; the frame is marked so nothing precise is built on it.
            tvec = tvec * min(1.0, STEP * abs(b - a) / 6 / np.linalg.norm(tvec))
            model = 'weak: step limited'
        else:
            raise TooFew(f'{a}->{b}: {int(kept.sum())} of {len(every)} matches agree with a turn, too few with a move')
    seen = world[inliers] @ R.T + tvec[:, 0]
    landed = seen[:, :2] / seen[:, 2:] * focal + K[:2, 2]
    miss = np.linalg.norm(landed - image[inliers], axis=1)
    own = frames[b]['z'][ib[inliers]]
    both = np.isfinite(own)
    if both.sum() < 20:
        raise TooFew(f'{a}->{b}: {int(both.sum())} agreeing matches have depth in the later frame')
    scale_b = float(np.median(own[both] / seen[both, 2]))
    stats = {'from': a, 'to': b, 'model': model, 'matches': len(good), 'agree': int(len(inliers)), 'miss_px_median': float(np.median(miss)),
             'depth_scale': scale_b, 'depth_spread_percent': float(100 * np.std(own[both] / seen[both, 2] / scale_b)),
             'matched_depth_m': [float(v) for v in np.percentile(seen[both, 2], [10, 50, 90])]}
    return R, tvec[:, 0], scale_b, stats


def compose(pose, R, t):
    """pose maps frame 0's camera to a; (R, t) maps a to b."""
    return R @ pose[0], R @ pose[1] + t


def centre(pose):
    return -pose[0].T @ pose[1]


def gap(a, c):
    """How far a single step from a to c ends from where the chain put c."""
    R, t, scale, stats = solve(a, c, scales[a])
    direct = compose(poses[a], R, t)
    angle = np.degrees(np.linalg.norm(cv2.Rodrigues(direct[0] @ poses[c][0].T)[0]))
    return {'from': a, 'to': c, 'agree': stats['agree'], 'rotation_gap_degrees': float(angle),
            'position_gap_m': float(np.linalg.norm(centre(direct) - centre(poses[c]))), 'moved_m': float(np.linalg.norm(centre(poses[c]) - centre(poses[a]))),
            'depth_scale_direct': scale, 'depth_scale_chain': scales[c], 'matched_depth_m': stats['matched_depth_m']}


for b in new:
    i = keys.index(b)
    # From the key frame before; if too little of it is still in view, from the one before that.
    for a in reversed(keys[max(i - 3, 0):i]):
        try:
            R, t, scale, stats = solve(a, b, scales[a])
        except TooFew as problem:
            print('skipped', problem, flush=True)
            continue
        poses[b], scales[b] = compose(poses[a], R, t), scale
        links.append(stats)
        break
    else:
        sys.exit(f'no camera for frame {b}: the three key frames before it share too little with it')
    if i >= 2 and stats['from'] == keys[i - 1]:
        try:
            closure.append(gap(keys[i - 2], b))
        except TooFew:
            pass

if not old:
    pairs = [(0, 24), (0, 48), (0, 72), (24, 72), (48, 96), (72, 120), (72, 142), (96, 142), (0, 96), (0, 142)]
else:
    start = keys.index(new[0]) if new else len(keys)
    pairs = [(keys[i - 8], keys[i]) for i in range(start + 7, len(keys), 8)] + [(keys[i - 16], keys[i]) for i in range(start + 15, len(keys), 16)]
for a, c in pairs:
    if a not in frames or c not in frames:
        continue
    try:
        long_closure.append(gap(a, c))
    except TooFew:
        long_closure.append({'from': a, 'to': c, 'agree': 0})

path = []
for k in keys:
    R, t = poses[k]
    m = np.eye(4)
    m[:3, :3] = flip @ R.T @ flip
    m[:3, 3] = flip @ (-R.T @ t)
    path.append(m.tolist())
segment_end = max(k for k in keys if k <= N - 1)
last, end = np.array(path[-1]), np.array(path[keys.index(segment_end)])
solid = [c for c in long_closure if c['agree']]
def gaps(samples, key):
    values = [c[key] for c in samples]
    return [float(np.median(values)), max(values)] if values else None


summary = {
    'focal_px': focal, 'focal_px_by_frame': [min(focals.values()), max(focals.values())], 'key_frames': len(keys), 'last_frame': keys[-1],
    'turns_degrees': float(np.degrees(np.linalg.norm(cv2.Rodrigues(end[:3, :3])[0]))), 'ends_m_from_start': float(np.linalg.norm(end[:3, 3])),
    'whole_clip_turns_degrees': float(np.degrees(np.linalg.norm(cv2.Rodrigues(last[:3, :3])[0]))), 'whole_clip_ends_m_from_start': float(np.linalg.norm(last[:3, 3])),
    'agree_min': min(s['agree'] for s in links), 'agree_median': float(np.median([s['agree'] for s in links])),
    'miss_px_median': float(np.median([s['miss_px_median'] for s in links])),
    'closure_rotation_gap_degrees': gaps(closure, 'rotation_gap_degrees'),
    'closure_position_gap_m': gaps(closure, 'position_gap_m'),
    'long_rotation_gap_degrees': gaps(solid, 'rotation_gap_degrees'),
    'long_position_gap_m': gaps(solid, 'position_gap_m'),
    'long_spans_without_enough_matches': len(long_closure) - len(solid),
    'depth_scale_by_frame': [min(scales.values()), max(scales.values())],
}
json.dump({'keys': keys, 'camera_to_scene': path, 'depth_scale': [scales[k] for k in keys], 'focal_by_frame': [focals[k] for k in keys],
           'summary': summary, 'links': links, 'closure': closure, 'long_closure': long_closure}, open(OUT, 'w'), indent=1)
print(json.dumps(summary, indent=1))
for c in long_closure[-12:]:
    print('long', json.dumps(c))
for s in links[-len(new):] if new else []:
    print('%3d -> %3d  matches %4d  agree %4d  miss %.2f px  depth scale %.3f (spread %.1f%%)' % (s['from'], s['to'], s['matches'], s['agree'], s['miss_px_median'], s['depth_scale'], s['depth_spread_percent']))
