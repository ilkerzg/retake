#!/usr/bin/env python3
"""Writes shot/people/<frame>.png, every person SAM 3.1 found in a frame, from raw/sam_people_<frame>.json.

usage: people_mask.py <frame> [<frame> ...]
"""
import json, os, sys
import cv2
import numpy as np

ROOT = os.environ['RETAKE_PROJECT']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib as sblib

for frame in map(int, sys.argv[1:]):
    result = json.load(open(f'{ROOT}/raw/sam_people_{frame:03d}.json'))['result']
    runs = result['rle'] or []
    rles = runs if isinstance(runs, list) else [runs]
    mask = np.zeros((sblib.H, sblib.W), bool)
    for rle in rles:
        mask |= sblib.rle_decode(rle)
    if not cv2.imwrite(f'{ROOT}/shot/people/{frame:03d}.png', mask.astype(np.uint8) * 255):
        raise OSError(f'Could not save the foreground mask for frame {frame}')
    print(frame, len(rles), 'people,', round(float(mask.mean()) * 100, 1), '% of the frame')
