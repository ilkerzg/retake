"""Integrate the source survey and articulated detail without changing a camera or timebase.

scene_finish.py --stage leaves the current camera jobs and shot untouched; a
pilot can use raw/dressed_shot.json. Without --stage, install the same result.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

import lib
import take_media as media
from scene_detail import Scene
import costume_detail
import face_detail
import floral_detail
import interior_detail
import observed_detail
import street_detail
import venue_detail

ROOT = Path(lib.ROOT)


def finish_surface(entry):
    """Keep clay monochrome, but separate adjacent physical surfaces in the light."""
    name = entry['name']
    if name == 'detail_interior_ceiling':
        entry['enclosure'] = True
    if 'clay' in entry:
        return
    values = [('sunglasses|prop_.*phone|neckwear', .26), ('suiting|wardrobe_(blazer|vest)|loafers', .43),
              ('_hair|parking|mullion|window_frame', .405), ('window_bay|glazing|banquette|guest_phones', .51),
              ('_tree|hedg|palm|plant|foliage', .54), ('window|streetbed|floor|court|wall|brick|resort|masonry', .64),
              ('petal|border|shirt|towel', .88)]
    entry['clay'] = next((value for pattern, value in values if re.search(pattern, name)), .76)


def set_notes(survey, job):
    """A single material and location lock, shared by the whole shot, including custom angles."""
    parts = {p['name'] for p in job['meshes']}
    if 'aisle' in survey['layout']:
        return ('Use one continuous white raised aisle, low airy ivory flower borders, pale steps, staggered guest seats and palms. '
                'Keep the same guests, rows, phones and architecture fixed to their 3D locations as the camera moves.')
    if 'detail_interior_banquette' in parts:
        return ('Keep the deep burgundy button-tufted booth, paneled masonry walls, amber bulbs, frames, wood boards and dining table fixed. '
                'Preserve glass, folded napkins and silverware on that table and the towel on the original shoulder.')
    if 'detail_street_streetbed' in parts:
        return ('Retain the recessed brick piers, metal-framed shop windows, concrete slab joints, curb, trees and parked cars in their guide locations. '
                'Preserve the handset at the same ear and the hanging bag on the same shoulder.')
    return 'Keep all props and surfaces stationary in 3D. ' + survey['setting'][:320]


def build(job, survey, folder='set_detail'):
    root = ROOT
    original = next(t['path'] for t in job['takes'] if t['name'] == 'original')
    if survey['source'] != media.digest(root / 'segment.mp4') or survey['camera'] != media.fingerprint(original):
        raise ValueError('Source or camera changed since the survey. Run the survey stage again.')
    scene = Scene(root, json.loads((root / 'world.json').read_text()), job)
    scene.folder = root / 'assets' / folder
    scene.folder.mkdir(exist_ok=True)
    for layer in (venue_detail, floral_detail, street_detail, interior_detail, observed_detail):
        layer.enrich(scene, job, survey)
    costume_detail.dress_background(scene, job, survey)
    extra = costume_detail.enrich(scene, job, survey) + face_detail.enrich(scene, job, survey)
    for group in ('models', 'meshes'):
        job[group] = [a for a in job[group] if a['name'] not in scene.replace]
    job['meshes'].extend(scene.meshes)
    job['animated'].extend(extra)
    all_parts = job['meshes'] + job['models'] + job['animated']
    counts = Counter(m['name'] for m in all_parts)
    for entry in all_parts:
        name = entry['name']
        if counts[name] != 1:
            raise ValueError(f'Multiple scene parts named {name}')
        for field in ('ply', 'glb', 'vertices', 'colours'):
            if field in entry and not Path(entry[field]).is_file():
                raise FileNotFoundError(entry[field])
        if 'vertices' in entry:
            points = np.load(entry['vertices'], mmap_mode='r')
            if len(points) != len(original) or points.shape[-1] != 3 or not np.isfinite(points).all():
                raise ValueError(f'Incomplete vertex motion for {name}')
        finish_surface(entry)
    if scene.meshes:
        job['ground']['grid'] = 0
    if getattr(scene, 'floor_offset', None) is not None:
        job['ground']['surfaceOffset'] = scene.floor_offset
    new_detail = [d for d in scene.details if 'displacement_ground_m' not in d]
    observed = survey['objects']
    stats = {'source_views': len(survey['views']), 'observations': len(observed),
             'segmented': sum('mask' in o for o in observed), 'registered': sum(o['centre_ground_m'] is not None for o in observed),
             'multi_view_tracks': sum(len(t['members']) > 1 for t in survey['tracks']),
             'new_solids': len(new_detail), 'new_static_triangles': sum(d['triangles'] for d in new_detail),
             'supported_guests': len(scene.details) - len(new_detail), 'inferred_seats': getattr(scene, 'inferred_guests', 0),
             'static_parts': len(job['models']) + len(job['meshes']),
             'animated_parts': len(job['animated']), 'retained_models': len(job['models'])}
    job.update(detailed=True, decimate=.06, samples=16, set_detail={'summary':stats, 'lock':set_notes(survey,job)})
    report = {'summary': stats, 'layout': survey['layout'], 'setting': survey['setting'], 'details': scene.details,
              'replaced': sorted(scene.replace), 'animated': [m['name'] for m in extra], 'source':survey['source']}
    return job, report


def main(stage=False):
    media.verify_source()
    current = json.loads((ROOT / 'shot.json').read_text())
    if not (current.get('detailed') or current.get('registered_stage')):
        raise ValueError('The calibrated body, camera and first-pass set must be ready before finishing.')
    active = current if current.get('set_detail') else None
    if active:
        current = lib.raw('base_set')
    else:
        media.store(ROOT / 'raw/base_set.json', current)
    # Staging against an already dressed shot must never rewrite a mesh or
    # report still in use by a paid take or an active preview.
    job, report = build(current, lib.raw('scene_survey'), 'staged_set' if active and stage else 'set_detail')
    media.store(ROOT / 'raw/dressed_shot.json', job)
    media.store(ROOT / ('raw/staged_set.json' if stage else 'raw/set_detail.json'), report)
    # Unchanged content must not invalidate the comparison grids.
    if not stage and (not active or media.fingerprint(job) != media.fingerprint(active)):
        media.store(ROOT / 'shot.json', job)
    print('Set:', json.dumps(report['summary']))


if __name__ == '__main__':
    main('--stage' in sys.argv)
