#!/usr/bin/env python3
"""Starts a project: cuts the segment to rebuild out of a source video and writes its frames.

usage: RETAKE_PROJECT=<dir> prepare.py <source video> <start seconds> [<long side in pixels>]
       RETAKE_PROJECT=<dir> prepare.py <source preset.json>

The segment is 6 seconds at 24 frames a second, 144 frames, whatever the source's own rate, scaled
so its long side is at most the given size (1280 by default; both sides even). Writes segment.mp4,
shot/frames/000.jpg ... 143.jpg and project.json.
"""
import json, math, os, subprocess, sys
from pathlib import Path
from take_media import digest

ROOT = Path(os.environ['RETAKE_PROJECT']).resolve()
FRAMES, RATE = 144, 24
if not 2 <= len(sys.argv) <= 4:
    sys.exit(__doc__)
preset = Path(sys.argv[1]).resolve()
if not preset.is_file():
    sys.exit('Choose a local video file or source preset.')
locked = preset.suffix == '.json'
if locked:
    if len(sys.argv) != 2:
        sys.exit('A pinned source already defines the video and start frame.')
    spec = json.loads(preset.read_text())
    source = (preset.parent / spec['filename']).resolve()
    if source.parent != preset.parent or not source.is_file() or digest(source) != spec['sha256']:
        sys.exit('The original video is missing or has changed. Restore the exact file from ' + spec['source_url'])
    start = spec['start_frame'] / RATE
else:
    if len(sys.argv) < 3:
        sys.exit('A source video requires a start time in seconds.')
    source, start = preset, float(sys.argv[2])
long_side = int(sys.argv[3]) if len(sys.argv) > 3 else 1280
if not math.isfinite(start) or start < 0 or long_side < 2:
    sys.exit('A nonnegative start time and a positive picture size are required')
if os.path.isdir(ROOT) and any(name != '.DS_Store' for name in os.listdir(ROOT)):
    sys.exit('Choose an empty project directory. Existing frames and paid renders will not be overwritten.')
for folder in ('raw', 'params', 'assets', 'tmp', 'takes', 'shot/frames', 'shot/masks', 'shot/people'):
    os.makedirs(f'{ROOT}/{folder}', exist_ok=True)
probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-select_streams', 'v:0', '-show_entries', 'stream=width,height:stream_side_data=rotation',
                                   '-of', 'json', source], check=True, capture_output=True, text=True).stdout)['streams'][0]
width, height = probe['width'], probe['height']
turned = abs(int(float((probe.get('side_data_list') or [{}])[0].get('rotation', 0)))) in (90, 270)
if turned:
    width, height = height, width
scale = min(1.0, long_side / max(width, height))
w, h = 2 * round(width * scale / 2), 2 * round(height * scale / 2)
subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-ss', str(start), '-protocol_whitelist', 'file', '-i', source, '-t', str(FRAMES / RATE + 1), '-vf', f'fps={RATE},scale={w}:{h}',
                '-frames:v', str(FRAMES), '-an', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', f'{ROOT}/segment.mp4'], check=True)
subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', f'{ROOT}/segment.mp4', '-start_number', '0', '-q:v', '2', '%03d.jpg'],
               check=True, cwd=ROOT / 'shot/frames')
written = len([f for f in os.listdir(f'{ROOT}/shot/frames') if f.endswith('.jpg')])
if written != FRAMES:
    sys.exit(f'the source gave {written} frames from {start} s on, {FRAMES} are needed')
project = {'name': os.path.basename(os.path.normpath(ROOT)), 'source': os.path.abspath(source), 'start_seconds': start, 'size': [w, h], 'frames': FRAMES, 'framesPerSecond': RATE}
if locked:
    files = ['segment.mp4', *(f'shot/frames/{i:03d}.jpg' for i in range(FRAMES))]
    project.update(title=spec['title'], source_url=spec['source_url'], source_preset=str(preset),
                   source_lock={'preset': digest(preset), 'media': spec['sha256'],
                                'files': {name: digest(Path(ROOT, name)) for name in files}})
json.dump(project, open(f'{ROOT}/project.json', 'w'), indent=1)
print(json.dumps(project))
