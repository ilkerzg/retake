#!/usr/bin/env python3
"""Finds the person the shot follows and turns SAM 3.1's track of them into masks.

usage: subject.py prompts    which fitted body of frame 0 is the subject, and where to point SAM at it
       subject.py masks      shot/masks/<frame>.png from raw/sam_subject.json

prompts  The inventory of frame 0 marks one person as the main subject. The body of frame 0 whose
         nose lies in that person's box is theirs (the largest, if several do). Two points inside
         the widest parts of that body, chest and hips, are the prompts.
masks    Every frame's mask is the largest connected piece of what SAM tracked.
"""
import json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
from lib import ROOT, W, H, N

mode = sys.argv[1]
if mode == 'prompts':
    inventory = json.load(open(f'{ROOT}/inventory_000.json'))['objects']
    main = next((o for o in inventory if o['kind'] == 'person' and o.get('main_subject')), None)
    if main is None:
        people = [o for o in inventory if o['kind'] == 'person']
        if not people:
            sys.exit('the inventory lists no person in frame 0')
        main = max(people, key=lambda o: (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]))
    record = lib.raw('body_000')['result']['metadata']
    names = record['keypoint_names']
    best, best_area, best_mask = None, 0, None
    for i, person in enumerate(record['people']):
        nose = np.array(person['keypoints_3d'][names.index('nose')]) + np.array(person['pred_cam_t'])
        x, y = person['focal_length'] * nose[0] / nose[2] + W / 2, person['focal_length'] * nose[1] / nose[2] + H / 2
        if not (main['box'][0] - 10 <= x <= main['box'][2] + 10 and main['box'][1] - 10 <= y <= main['box'][3] + 10):
            continue
        vertices, faces = lib.read_ply(f'{ROOT}/assets/body_000_{i}.ply')
        mask = lib.silhouette(vertices, faces, person['focal_length'])
        if mask.sum() > best_area:
            best, best_area, best_mask = i, int(mask.sum()), mask
    if best is None:
        sys.exit(f"no fitted body has its nose in the main subject's box {main['box']}")
    rows = np.flatnonzero(best_mask.any(axis=1))
    tall = rows[-1] - rows[0]
    points = []
    for top, bottom in ((rows[0] + int(0.2 * tall), rows[0] + int(0.4 * tall)), (rows[0] + int(0.4 * tall), rows[0] + int(0.58 * tall))):
        part = np.zeros_like(best_mask)
        part[top:bottom] = best_mask[top:bottom]
        distance = cv2.distanceTransform(part.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(distance.argmax()), distance.shape)
        points.append({'x': int(x), 'y': int(y), 'label': 1, 'object_id': 1, 'frame_index': 0})
    lib.save_project(subject_id=main['id'], subject_body=best, subject_label=main.get('label', 'person'))
    print(json.dumps({'subject_id': main['id'], 'body': best, 'point_prompts': points}))
else:
    tracked = lib.raw('sam_subject')['result']['objects']
    empty, areas = [], []
    for f in range(N):
        mask = np.zeros((H, W), bool)
        for item in (tracked[f] if f < len(tracked) else []):
            mask |= lib.rle_decode(item['rle'])
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count > 1:
            mask = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        else:
            empty.append(f)
        areas.append(int(mask.sum()))
        cv2.imwrite(f'{ROOT}/shot/masks/{f:03d}.png', mask.astype(np.uint8) * 255)
    report = {'frames': N, 'frames_tracked': len(tracked), 'frames_without_the_subject': empty,
              'mask_share_of_frame_percent': [round(100 * min(areas) / (W * H), 2), round(100 * max(areas) / (W * H), 2)]}
    json.dump(report, open(f'{ROOT}/raw/subject_track.json', 'w'), indent=1)
    print(json.dumps(report))
    if len(empty) > 0.1 * N:
        sys.exit(f'SAM lost the subject in {len(empty)} of {N} frames')
