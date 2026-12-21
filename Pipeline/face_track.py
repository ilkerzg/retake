"""Measure a speaker on fal's ephemeral CPU runner without installing a model locally.

Usage: face_track.py <name> <fal video URL> <sha256> [expected centres.npy]
Only compact face coordinates come back. Keep the detector's missing frames: do not
turn a failed track or an occlusion into a neutral expression.
"""
import hashlib
import os
from pathlib import Path
import sys

# Use the system resolver for VPN and split DNS domains.
os.environ.setdefault('GRPC_DNS_RESOLVER', 'native')
import fal
import numpy as np


@fal.function(machine_type='S', requirements=['mediapipe==0.10.21', 'numpy<2', 'opencv-contrib-python==4.11.0.86'])
def landmarks(url, expected):
    import tempfile
    import urllib.request
    import shutil
    import cv2
    import mediapipe as mp
    import numpy as np

    with tempfile.NamedTemporaryFile(suffix='.mp4') as video:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=90) as response:
            shutil.copyfileobj(response, video)
        video.flush()
        cap = cv2.VideoCapture(video.name)
        if not cap.isOpened():
            raise ValueError('Could not decode the face reference on fal')
        rate = cap.get(cv2.CAP_PROP_FPS)
        tracks = []
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=4,
                                             refine_landmarks=True, min_detection_confidence=0.5,
                                             min_tracking_confidence=0.5) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                target = expected[min(len(tracks), len(expected) - 1)] if expected else None
                # Crop about the actual subject, not the biggest face in the frame. This also
                # gives a distant speaker enough pixels for the short-range face detector.
                x0 = y0 = 0
                if target is not None:
                    x, y, radius = target
                    x0, y0 = max(0, round((x - radius) * w)), max(0, round((y - radius * w / h) * h))
                    x1, y1 = min(w, round((x + radius) * w)), min(h, round((y + radius * w / h) * h))
                    if x1 - x0 < 32 or y1 - y0 < 32:
                        tracks.append(None)
                        continue
                    frame = frame[y0:y1, x0:x1]
                height, width = frame.shape[:2]
                result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                best, best_score = None, float('inf')
                for face in result.multi_face_landmarks or []:
                    points = np.array([(p.x * width + x0, p.y * height + y0, p.z * width) for p in face.landmark], dtype='float32')
                    if target is None:
                        score = -np.ptp(points[:, 1])
                    else:
                        score = np.linalg.norm(points[1, :2] - (x * w, y * h)) / (radius * w)
                        if score > 0.55:
                            continue
                    if score < best_score:
                        best, best_score = points, score
                tracks.append(best)
        cap.release()
        if not tracks:
            raise ValueError('No video frames decoded on fal')
        points = np.full((len(tracks), 478, 3), np.nan, np.float32)
        for f, item in enumerate(tracks):
            if item is not None:
                points[f] = item
        return points, [w, h], rate


if __name__ == '__main__':
    name, url, digest = sys.argv[1:4]
    path = Path(os.environ['RETAKE_PROJECT']) / 'raw' / f'landmarks_{name}.npz'
    target_file = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    target_digest = hashlib.sha256(target_file.read_bytes()).hexdigest() if target_file else ''
    base = name.partition('.')[0]
    matches = [path.with_name(f'landmarks_{base}{suffix}.npz') for suffix in ('','.native','.timed','.speech','.eyes')]
    for entry in dict.fromkeys([path,*matches]):
        if not entry.exists():
            continue
        with np.load(entry) as record:
            if str(record['input_digest']) != digest or str(record.get('target_digest', '')) != target_digest:
                continue
        if entry != path:
            temporary = path.with_suffix('.link')
            temporary.unlink(missing_ok=True)
            os.link(entry, temporary)
            temporary.replace(path)
        print('Cached face measurements:', name)
        sys.exit(0)
    targets = np.load(target_file).tolist() if target_file else None
    points, size, fps = landmarks(url, targets)
    temp = path.with_suffix('.new.npz')
    np.savez_compressed(temp, points=points, size=size, fps=fps, input_digest=digest, target_digest=target_digest)
    temp.replace(path)
    print(name, 'frames with face:', np.isfinite(points[:, 1, 0]).sum(), '/', len(points))
