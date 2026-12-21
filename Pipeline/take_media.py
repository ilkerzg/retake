"""Content-checked local artefacts for one shot. A render is never a cache key by itself."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import lib

ROOT = Path(lib.ROOT)
SHOT = ROOT / 'shot'
SOUND = SHOT / 'source_audio.wav'


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def store(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.new')
    temporary.write_text(json.dumps(data, indent=1, allow_nan=False))
    temporary.replace(path)


def shot_digest(worker):
    job = json.loads((ROOT / 'shot.json').read_text())
    parts = job.get('animated', []) + job.get('models', []) + job.get('meshes', [])
    paths = {p[k] for p in parts for k in ('vertices', 'ply', 'glb', 'colours') if k in p}
    return fingerprint([job, digest(worker), digest(Path(__file__).with_name('add_take.py')),
                        {path: digest(path) for path in sorted(paths)}])


def take_digest(scene, take):
    inputs = [scene, take['keys'], bool(take.get('paint'))]
    if take.get('splats'):
        from splat_guide import identity
        inputs.append({'splats': identity(ROOT)})
    return fingerprint(inputs)


def preview_record(scene, take):
    """A renderable preview requires the exact camera job, scene and reviewed movie."""
    name = take['name']
    path = ROOT / 'takes' / f'{name}.json'
    clip = SHOT / f'previz-{name}.mp4'
    stamp = path.with_suffix('.done')
    if not (path.is_file() and stamp.is_file() and clip.is_file() and stamp.stat().st_size):
        return None
    record = json.loads(stamp.read_text())
    if take.get('splats') and not record.get('splat_coverage'):
        return None
    try:
        key = take_digest(scene, take)
    except ValueError:
        # Incomplete or mismatched survey evidence cannot authorize an old guide.
        return None
    if (record.get('key') == key and record.get('sha256') == digest(clip)
            and record.get('job') == digest(path)):
        return record
    return None


def verify_source():
    """A pinned source and its actual cut must agree before any upload or render."""
    project = lib.PROJECT
    lock = project.get('source_lock')
    if not lock:
        if project.get('source_preset') or project.get('registered_stage'):
            raise ValueError('Missing source lock. Restore the pinned project manifest.')
        return
    preset = Path(project['source_preset'])
    if digest(preset) != lock['preset']:
        raise ValueError('This source preset changed; prepare a separate project for a different cut.')
    spec = json.loads(preset.read_text())
    if (project['source_url'] != spec['source_url'] or project['start_seconds'] != spec['start_frame'] / project['framesPerSecond']
            or digest(project['source']) != spec['sha256'] or spec['sha256'] != lock['media']):
        raise ValueError('The source no longer matches the pinned video: ' + spec['source_url'])
    if project['framesPerSecond'] != 24 or lib.N != 144:
        raise ValueError('The pinned source clock changed. Restore the original project manifest.')
    if (ROOT / 'raw/sound.json').exists():
        sound = lib.raw('sound')
        if (sound['source']['source_sha256'] != lock['media'] or sound['source']['start'] != project['start_seconds']
                or sound['available'] and digest(SOUND) != sound['sha256']):
            raise ValueError('The audio does not belong to the pinned source and cut.')
    for relative in ['segment.mp4', *(f'shot/frames/{f:03d}.jpg' for f in range(lib.N))]:
        if digest(ROOT / relative) != lock['files'][relative]:
            raise ValueError(f'{relative} no longer belongs to this cut. Restore the pinned source before rendering.')


def extract_audio():
    project = lib.PROJECT
    source = Path(project['source'])
    key = {'file': str(source), 'source_sha256': digest(source), 'start': project['start_seconds'],
           'duration': lib.N / project['framesPerSecond']}
    record = ROOT / 'raw/sound.json'
    if record.exists():
        old = json.loads(record.read_text())
        if key == old['source'] and (not old['available'] or SOUND.exists() and digest(SOUND) == old['sha256']):
            return old['available']
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=index',
                                     '-of', 'csv=p=0', str(source)], text=True).strip()
    info = {'source': key, 'available': bool(probe)}
    if probe:
        temp = SOUND.with_suffix('.new.wav')
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-ss', str(key['start']), '-i', str(source),
                        '-map', '0:a:0', '-vn', '-af', 'aresample=async=1:first_pts=0,apad', '-t', str(key['duration']),
                        '-ac', '1', '-ar', '32000', '-c:a', 'pcm_s16le', str(temp)], check=True)
        temp.replace(SOUND)
        info['sha256'] = digest(SOUND)
    store(record, info)
    return bool(probe)


def has_sound():
    return (ROOT / 'raw/sound.json').exists() and lib.raw('sound')['available']


def measurement_id(name):
    """Paid image and tracking results belong to a specific sequence of pixels."""
    path = ROOT / f'raw/assembled_{name}.json'
    if path.exists():
        info = json.loads(path.read_text())
        for kind in ('speech','eyes'):
            if info.get(kind+'_refined'):
                return name + '.' + kind + '_' + info['output'][:12]
        if info.get('clock_matched'):
            return name + '.timed'
    return name


def measured_video(name):
    identifier = measurement_id(name)
    if identifier != name:
        edit = identifier[len(name)+1:].partition('_')[0]
        file = f'assets/{edit}_{name}.mp4'
        entry = lib.raw('uploads')[file]
        if not entry['verified'] or entry['sha256'] != digest(ROOT / file):
            raise ValueError(f'{name}: the corrected movie no longer matches its upload')
        return ROOT / file, entry['url']
    return ROOT / f'assets/happywan_{name}.mp4', lib.raw('retake_' + name)['result']['video']['url']


def assemble(name, silent, sound):
    """Mux the matching original audio. Never stretch a voice or pad a missing tail."""
    final = SHOT / f'retake_{name}.mp4'
    previz = SHOT / f'previz-{name}.mp4'
    compare = SHOT / f'compare_{name}.mp4'
    manifest = ROOT / 'raw' / f'assembled_{name}.json'
    key = fingerprint([digest(silent), digest(previz), digest(ROOT / 'segment.mp4'), digest(SOUND) if sound else None])
    if manifest.exists() and final.exists() and compare.exists():
        saved = json.loads(manifest.read_text())
        if saved['key'] == key and saved['output'] == digest(final) and saved['comparison'] == digest(compare):
            return
    with tempfile.TemporaryDirectory(dir=SHOT) as tmp:
        movie = Path(tmp) / final.name
        mix = Path(tmp) / compare.name
        if sound:
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', silent, '-i', SOUND, '-map', '0:v:0', '-map', '1:a:0',
                            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-shortest', '-movflags', '+faststart', movie], check=True)
        else:
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', silent, '-map', '0:v:0', '-c:v', 'copy', '-an',
                            '-movflags', '+faststart', movie], check=True)
        w, h = lib.W, lib.H
        rate = lib.PROJECT['framesPerSecond']
        filters = ';'.join(f'[{i}:v]setpts=PTS-STARTPTS,fps={rate},scale={w}:{h},setsar=1[v{i}]' for i in range(3))
        filters += ';[v0][v1][v2]hstack=inputs=3:shortest=1,scale=1800:-2[comparison]'
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', ROOT / 'segment.mp4', '-i', previz, '-i', movie,
                        '-filter_complex', filters, '-map', '[comparison]', '-map', '2:a:0?', '-c:a', 'copy', '-c:v', 'libx264',
                        '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mix], check=True)
        movie.replace(final)
        mix.replace(compare)
    eyes = silent.name == f'eyes_{name}.mp4'
    timed = lib.raw('eyes_'+name)['clock_matched'] if eyes else silent.name == f'timed_{name}.mp4'
    store(manifest, {'key': key, 'output': digest(final), 'comparison': digest(compare), 'sound': bool(sound),
                     'clock_matched': timed, 'eyes_refined': eyes,
                     'speech_refined': silent.name == f'speech_{name}.mp4'})


def export_scene(takes, scene, blender, worker):
    """One reopenable Blender scene, one set of mesh caches and every active camera."""
    path = ROOT / 'takes/scene.json'
    stamp = ROOT / 'takes/scene.done'
    job = json.loads((ROOT / 'shot.json').read_text())
    for take in takes:
        data = json.loads((ROOT / 'takes' / (take['name'] + '.json')).read_text())
        job['takes'].extend(data['takes'])
    job.update(output=str(SHOT / 'scene'), paint=False, video=False, save=True, classes=[], stills=[],
               decimate=job['decimate'] if job.get('set_detail') else .15)
    key = fingerprint([job['takes'], scene])
    outputs = [SHOT / 'scene.blend'] + [SHOT / f"scene-{a['name']}.pc2" for a in job['animated']]
    if stamp.exists() and stamp.read_text() == key and all(p.is_file() and p.stat().st_size for p in outputs):
        return
    store(path, job)
    log = blender(worker, '--', path)
    if not all(p.is_file() and p.stat().st_size for p in outputs):
        raise IOError('Blender did not finish writing the scene and motion caches')
    (ROOT / 'raw/scene_export.log').write_text('\n'.join(s for s in log.splitlines() if s.startswith('PREVIZ cache ')))
    stamp.write_text(key)
