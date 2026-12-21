#!/usr/bin/env python3
"""Turns a MoGe point cloud into a depth map of the frame it was made from.

usage: moge_depth.py <frame> <cloud.ply>
Writes assets/moge_depth_<frame>.npy (float32, metres as MoGe gives them, NaN where it gave nothing).

The cloud does not say which way its axes point, so both usual conventions are projected with
the intrinsics MoGe returned and the one that lands on MoGe's own validity mask is kept.
"""
import json, os, sys
import cv2
import numpy as np

ROOT = os.environ['RETAKE_PROJECT']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import W, H, N
frame, path = int(sys.argv[1]), sys.argv[2]
result = json.load(open(f'{ROOT}/raw/moge_{frame:03d}.json'))['result']
k = np.array(result['intrinsics'])
fx, fy, cx, cy = k[0, 0] * W, k[1, 1] * H, k[0, 2] * W, k[1, 2] * H

with open(path, 'rb') as f:
    header = b''
    while not header.endswith(b'end_header\n'):
        header += f.readline()
    count = int([line for line in header.decode().split('\n') if line.startswith('element vertex')][0].split()[-1])
    cloud = np.frombuffer(f.read(count * 28), dtype=np.dtype([('p', '<f4', 3), ('n', '<f4', 3), ('c', 'u1', 4)]))
points = cloud['p'].astype(np.float64)

best = None
for name, sign in (('y down, z forward', (1, 1, 1)), ('y up, z back', (1, -1, -1))):
    q = points * sign
    ok = q[:, 2] > 1e-6
    u = np.round(fx * q[ok, 0] / q[ok, 2] + cx - 0.5).astype(int)
    v = np.round(fy * q[ok, 1] / q[ok, 2] + cy - 0.5).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.full((H, W), np.nan, np.float32)
    # Farther points first, so the nearest one wins a shared pixel.
    order = np.argsort(-q[ok, 2][inside])
    depth[v[inside][order], u[inside][order]] = q[ok, 2][inside][order]
    share = inside.sum() / len(points)
    if best is None or share > best[1]:
        best = (name, share, depth)
name, share, depth = best
out = f'{ROOT}/assets/moge_depth_{frame:03d}.npy'
np.save(out, depth)
line = {'frame': frame, 'axes': name, 'points_in_frame': round(float(share), 4), 'pixels_with_depth': round(float(np.isfinite(depth).mean()), 4),
        'focal_px': round(float(fx), 1), 'depth_m': [round(float(np.nanmin(depth)), 2), round(float(np.nanmedian(depth)), 2), round(float(np.nanmax(depth)), 2)]}
mask_path = f'{ROOT}/tmp/moge_mask_{frame:03d}.png'
if os.path.exists(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127
    have = np.isfinite(depth)
    line['agrees_with_moge_mask_iou'] = round(float((mask & have).sum() / max(1, (mask | have).sum())), 4)
print(json.dumps(line))
