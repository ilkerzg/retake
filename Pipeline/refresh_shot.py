"""Puts the scene as it now stands in world.json into the shot's previz job.

The subject's motion and the original camera in shot.json are kept as they are; only what stands
in the scene is replaced. Every entry gets the class the measuring pass colours it with.
"""
import json, os, sys
from pathlib import Path

ROOT = os.environ['RETAKE_PROJECT']
world = json.load(open(f'{ROOT}/world.json'))
job = json.load(open(f'{ROOT}/shot.json'))


def kind(name):
    if any(word in name for word in ('flower', 'floral', 'blossom', 'bouquet')):
        return 'flowers'
    if any(word in name for word in ('palm', 'hedge', 'shrub', 'planting', 'tree', 'bush', 'foliage', 'plant')):
        return 'plant'
    return 'built'


def evidence(key):
    return json.loads(Path(ROOT, 'raw', key + '.json').read_text())


# Rebuild from the base records, never by appending to yesterday's dressed shot.
detail = '--detail' in sys.argv
scenery = evidence('scene_detail') if detail else {}
replaced = set(scenery.get('replace_models', []))
job['models'] = [dict(m, **{'class': kind(m['name'])}) for m in world['models']
                 if 'left_out' not in m and m['name'] not in replaced]
job['meshes'] = [dict(m, **{'class': 'person'}) for m in world['meshes']]
job['meshes'].extend(scenery.get('meshes', []))
job['ground'] = dict(world['ground'], grid=0 if scenery.get('meshes') else 1.5)
actor = next(m for m in job['animated'] if m['name'] == 'dancer')
active_face = detail and evidence('face_performance')['active']
actor['vertices'] = f'{ROOT}/assets/' + ('performance.npy' if active_face else 'dancer_shot.npy')
actor['class'] = 'dancer'
actor.pop('colours', None)
if 'colour' in world['ground'] and os.path.isfile(f'{ROOT}/assets/colours/dancer.npy'):
    actor['colours'] = f'{ROOT}/assets/colours/dancer.npy'
job['animated'] = [actor]
if detail:
    job['animated'].extend(evidence('wardrobe')['animated'])
    job['animated'].extend(evidence('attached_props')['animated'])
job['detailed'] = detail
job.pop('set_detail', None)
names = set()
for entry in job['models'] + job['meshes'] + job['animated']:
    if entry['name'] in names:
        raise ValueError(f'Duplicate model: {entry["name"]}')
    names.add(entry['name'])
    for key in ('glb', 'ply', 'vertices'):
        if key in entry and not os.path.isfile(entry[key]):
            raise FileNotFoundError(entry[key])
    if 'colours' in entry and not os.path.isfile(entry['colours']):
        entry.pop('colours')
path = Path(ROOT, 'shot.json')
temporary = path.with_suffix('.new')
temporary.write_text(json.dumps(job, allow_nan=False))
temporary.replace(path)
print(len(job['models']), 'SAM objects |', len(job['meshes']), 'static meshes |', len(job['animated']), 'animated meshes')
