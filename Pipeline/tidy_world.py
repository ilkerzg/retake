"""Marks objects in world.json that cannot stand the way they were placed, so the previz leaves them out.

usage: tidy_world.py            after: Blender dump_glbs.py tmp/world_models.npz <every glb in world.json, in order>

Fit each model's major axes in the scene and test heights against the actual ground plane.
Being thin is not itself a defect: a tabletop, rug, frame or napkin may be a legitimate slab.
"""
import os, json
import numpy as np
from scene_detail import sam_vertices, source_id

ROOT = os.environ['RETAKE_PROJECT']
world = json.load(open(f'{ROOT}/world.json'))
dump = f'{ROOT}/tmp/world_models.npz'
shapes = np.load(dump) if os.path.exists(dump) else None
normal, on_ground = np.array(world['ground']['normal'], float), np.array(world['ground']['point'])
normal /= np.linalg.norm(normal)
report, represented = [], {}
for n, model in enumerate(world['models']):
    if shapes is None and not os.path.isfile(model['glb']):
        model['left_out'] = 'source GLB unavailable; cannot restore a pruned model'
        report.append({'name': model['name'], 'frame': model.get('frame', 0), 'size_m': None,
                       'slab': False, 'left_out': model['left_out']})
        continue
    model.pop('left_out', None)
    m = np.array(model['matrix'])
    shape = shapes[f'v_{n}'] if shapes is not None else sam_vertices(model['glb'])
    points = shape[::max(1, len(shape) // 10000)] @ m[:3, :3].T + m[:3, 3]
    centred = points - points.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    extent = 4 * spread / np.sqrt(len(points))           # about the full size along each main axis
    tilt = float(np.degrees(np.arccos(min(1.0, abs(axes[2] @ normal)))))   # of the thinnest axis from straight up
    slab = extent[2] < 0.18 * extent[1]
    heights = (points - on_ground) @ normal
    under = float((heights < -0.05).mean())
    entry = {'name': model['name'], 'frame': model.get('frame', 0), 'size_m': [round(float(e), 2) for e in extent], 'slab': bool(slab),
             'thin_axis_from_up_degrees': round(tilt, 1), 'share_under_ground': round(under, 2), 'bottom_m': round(float(np.percentile(heights, 1)), 2)}
    key = source_id(model)
    words = set((key + ' ' + model.get('label', '')).lower().replace('_', ' ').split())
    upright = words & {'wall', 'partition', 'facade', 'pier', 'column', 'tree', 'hedge', 'bush'}
    if under > 0.5 and not world['ground'].get('guessed'):
        entry['left_out'] = f'{100 * under:.0f}% of it is under the ground'
    elif slab and upright and tilt < 65 and not words & {'light', 'lights', 'lamp', 'shelf', 'awning'}:
        entry['left_out'] = f'an upright structure collapsed into a slab tilted {tilt:.0f} degrees'
    elif key in represented:
        entry['left_out'] = f'already represented by {represented[key]}'
    if 'left_out' in entry:
        model['left_out'] = entry['left_out']
    else:
        represented[key] = model['name']
    report.append(entry)
if shapes is not None:
    shapes.close()
json.dump(world, open(f'{ROOT}/world.json', 'w'), indent=1)
json.dump(report, open(f'{ROOT}/raw/tidy_world.json', 'w'), indent=1)
out = [r for r in report if 'left_out' in r]
print(len(report), 'objects checked,', len(out), 'left out')
for r in out:
    print('   %-34s frame %3d  size %s  %s' % (r['name'], r['frame'], r['size_m'], r['left_out']))
slabs = [r for r in report if r['slab'] and 'left_out' not in r]
print('slabs kept:', [(r['name'], r['thin_axis_from_up_degrees']) for r in slabs])
