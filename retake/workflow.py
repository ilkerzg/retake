"""One process owns one pipeline project. No persistent worker imports the scene."""
import fcntl
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from . import Doctor, ExportScene, Gallery, Measure, Paid, Prepare, Preview, Reconstruct, Render, Status

PIPELINE = Path(__file__).resolve().parents[1] / 'Pipeline'


class Problem(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def read(path):
    return json.loads(path.read_text())


def doctor(workspace, allow_paid):
    from executables import blender_path, splat_runtime
    executables = {name: bool(shutil.which(command)) for name, command in
                   [('ffmpeg', 'ffmpeg'), ('ffprobe', 'ffprobe'), ('blender', blender_path())]}
    packages = {}
    for package in ('fal', 'numpy', 'opencv-python-headless', 'pillow', 'scipy', 'mcp', 'pydantic'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {'python': sys.version.split()[0], 'executables': executables, 'packages': packages,
            'workspace_ready': bool(workspace and workspace.is_dir() and os.access(workspace, os.W_OK)),
            'optional': {'splats': splat_runtime()}, 'paid_enabled': allow_paid, 'fal_auth': 'not_checked'}


def source_id(root, project, media):
    # A non-preset clip needs the same stale-input protection as a pinned one.
    if project.get('source_lock'):
        return media.fingerprint(project['source_lock'])  # verify_source checks the actual files
    files = [Path(project['source']), root / 'segment.mp4']
    files.extend(root / f'shot/frames/{i:03d}.jpg' for i in range(144))
    return media.fingerprint([project['start_seconds'], project['size'], [media.digest(p) for p in files]])


def prepare(workspace, root, request):
    if root.exists():
        raise Problem('already_exists', 'Choose a new project name. Existing projects are never overwritten.')
    relative = Path(request.source)
    source = (workspace / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not source.is_relative_to(workspace) or not source.is_file():
        raise Problem('invalid_source', 'Supply a local file inside the workspace, using a relative path.')
    if source.suffix != '.json' and source.suffix.lower() not in ('.mov', '.mp4', '.m4v', '.webm', '.mkv', '.avi'):
        raise Problem('invalid_source', 'Expected a local movie or a pinned .json source preset.')
    args = [sys.executable, str(PIPELINE / 'prepare.py'), str(source)]
    if source.suffix == '.json':
        if request.start_seconds is not None:
            raise Problem('invalid_source', 'The preset already defines the starting frame.')
    else:
        args.append(str(request.start_seconds or 0))
    # Short or unreadable media must not reserve the project name or leave partial frames.
    with tempfile.TemporaryDirectory(dir=workspace) as temp:
        stage = Path(temp) / root.name
        result = subprocess.run(args, env=dict(os.environ, RETAKE_PROJECT=str(stage)),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            short = re.search(r'the source gave \d+ frames .*? are needed', result.stderr)
            raise Problem('invalid_source', short.group() if short else 'Check the local movie, start time and preset checksum. Six seconds of decodable video are required.')
        project = read(stage / 'project.json')
        import take_media as media
        media.store(stage / 'raw/agent.json', {'source_id': source_id(stage, project, media), 'through': None})
        stage.rename(root)
    return {'project': root.name, 'frames': project['frames'], 'fps': project['framesPerSecond'],
            'size': project['size'], 'start_seconds': project['start_seconds'], 'segment': 'segment.mp4'}


def pending(root):
    return [{'job': path.name.removesuffix('.json.pending'),
             'action': 'resume_same_job' if read(path).get('request_id') else 'check_fal_history'}
            for path in sorted((root / 'raw').glob('*.json.pending'))]


def status(root, project, state):
    from gallery import review_warning, group
    takes = []
    for take in project.get('takes', []):
        name = take['name']
        files = [f'shot/previz-{name}.mp4', f'shot/retake_{name}.mp4', f'shot/compare_{name}.mp4',
                 f'raw/measure_{name}.json', f'raw/camera_audit_{name}.json']
        takes.append({'take': name, 'active': not group(take), 'references': take.get('references', 'segment'),
                      'splats': take.get('splats', False),
                      'artifacts': [path for path in files if (root / path).is_file()], 'warning': review_warning(root, name)})
    face = root / 'raw/face_performance.json'
    return {'project': root.name, 'through': state.get('through'), 'frames': project['frames'],
            'fps': project['framesPerSecond'], 'size': project['size'], 'pending': pending(root), 'takes': takes,
            'face_active': read(face)['active'] if face.exists() else None,
            'artifacts': [p for p in ('segment.mp4', 'raw/subject_track.json', 'raw/camera_path.json', 'world.json',
                                      'shot.json', 'raw/set_detail.json', 'shot/scene.blend', 'shot/gallery.html',
                                      'raw/consistency.json') if (root / p).is_file()]}


def reconstruct(run, root, state, until):
    stages = run.STEPS
    first = stages.index(state['through']) + 1 if state['through'] else 0
    if first <= stages.index(until):
        if run.PROJECT.get('takes') or any((root / 'raw').glob('retake_*.json*')):
            raise Problem('scene_in_use', 'Preserve existing cameras and paid jobs. Reconstruct in a new project.')
        if stages.index(until) >= stages.index('scene') and not shutil.which(run.BLENDER):
            raise Problem('missing_blender', 'Install Blender or set RETAKE_BLENDER before continuing.')

        def checkpoint(stage):
            state['through'] = stage
            run.media.store(root / 'raw/agent.json', state)

        run.run_steps(stages[first], until, checkpoint=checkpoint)
    return status(root, run.lib.load_project(), state)


def check_scene(root):
    path = root / 'shot.json'
    if not path.is_file():
        raise Problem('scene_required', 'Reconstruct through finish before choosing a camera.')
    shot = read(path)
    if not shot.get('set_detail'):
        raise Problem('scene_required', 'Complete the survey and finish stages before previewing.')
    for group in ('animated', 'meshes', 'models'):
        for part in shot[group]:
            if Path(part['name']).name != part['name']:
                raise Problem('invalid_scene', 'Asset names must not contain path separators.')
            for field in ('glb', 'ply', 'vertices', 'colours'):
                if field in part and not Path(part[field]).resolve().is_relative_to(root / 'assets'):
                    raise Problem('invalid_scene', 'All geometry must belong to this project.')


def choose_camera(run, request):
    current = next((t for t in run.PROJECT.get('takes', []) if t['name'] == request.take), None)
    if current and run.group(current):
        raise Problem('take_conflict', 'That name belongs to an archived take. Choose a new name.')
    if request.keys:
        take = {'keys': [[k.frame, k.orbit, k.elevation, k.distance] for k in request.keys],
                'title': request.take.replace('_', ' ').replace('-', ' ').capitalize(), 'detailed': True,
                'camera': 'the exact camera path, lens and framing of the 3D guide'}
    elif request.preset:
        take = next(item for item in run.default_takes() if item['name'] == request.preset)
    elif current:
        take = dict(current)
    else:
        raise Problem('camera_required', 'For a new take, provide a preset or a list of keys.')
    take['name'] = request.take
    take['references'] = request.references or (current['references'] if current else 'frames')
    if request.match_view is not None or not current:
        take['match_view'] = bool(request.match_view)
    elif 'match_view' in current:
        take['match_view'] = current['match_view']
    if request.splats is True or (request.splats is None and current and current.get('splats')):
        take['splats'] = True
    else:
        take.pop('splats', None)
    if current and current != take:
        raise Problem('take_conflict', 'This take already has different settings. Choose a new take name.')
    if take['references'] == 'performance' and not run.lib.raw('face_performance')['active']:
        raise Problem('no_face_track', 'This cut has no reliable face track. Use frames or segment.')
    return take, current is None


def review(run, take, scene):
    media, name = run.media, take['name']
    stamp = media.preview_record(scene, take)
    if not stamp:
        raise Problem('stale_preview', 'Preview this take again. Its guide, camera or scene is missing or changed.')
    plan = run.edit_plan(take, read(media.ROOT / f'takes/{name}.json'))
    inputs = {path for field in ('reference_video_urls', 'reference_audio_urls', 'reference_image_urls')
              for path in plan.get(field, [])}
    still_model = None
    generate_still = False
    if take.get('match_view'):
        from view_reference import IMAGE_MODEL, submitted_plate
        saved = submitted_plate(name)
        generate_still = saved is None
        still_model = IMAGE_MODEL if generate_still else saved.get('model_id')
        inputs.update([run.frame(0), run.frame(run.N // 2), f'shot/masks/{run.N // 2:03d}.png'])
    if media.has_sound():
        inputs.add('shot/source_audio.wav')
    hashes = {path: media.digest(media.ROOT / path) for path in sorted(inputs)}
    approved = [run.HAPPYWAN, take, stamp, plan, hashes]
    if still_model:
        approved.append(still_model)
    coverage = stamp.get('splat_coverage')
    return {'take': name, 'guide': plan['video_url'], 'guide_sha256': stamp['sha256'],
            'splats': take.get('splats', False),
            'splat_coverage': {k: v for k, v in coverage.items() if k != 'by_frame'} if coverage else None,
            'review_id': media.fingerprint(approved), 'model': run.HAPPYWAN,
            'references': take['references'], 'generate_matched_still': generate_still, 'matched_still_model': still_model,
            'planned_inputs': plan, 'camera': run.lib.raw('take_' + name)}


def camera_action(run, root, request):
    check_scene(root)
    media = run.media
    scene = media.shot_digest(run.PREVIZ)
    if isinstance(request, Preview):
        take, new = choose_camera(run, request)
        if take.get('splats'):
            from splat_field import InvalidSurvey
            from splat_guide import MissingRenderer
            try:
                run.preview(take, scene)
            except InvalidSurvey as exc:
                raise Problem('splat_inputs', 'Restore the calibrated survey, depth and masks for this cut. No online repairs were requested.') from exc
            except MissingRenderer as exc:
                raise Problem('splat_unavailable', 'Check doctor.optional.splats. Install Node 22.12+, Chrome with WebGL2 and run npm ci --ignore-scripts --prefix Pipeline/splats.') from exc
        else:
            run.preview(take, scene)
        result = review(run, take, scene)
        if new:
            media.store(root / 'project.json', dict(run.PROJECT, takes=[*run.PROJECT.get('takes', []), take]))
        return result
    active = run.active_takes() if run.PROJECT.get('takes') else []
    if isinstance(request, ExportScene):
        if any(not media.preview_record(scene, t) for t in active):
            raise Problem('stale_preview', 'Preview every active camera against the current scene before exporting.')
        media.export_scene(active, scene, run.blender, run.PREVIZ)
        return {'scene': 'shot/scene.blend', 'motion': sorted(str(p.relative_to(root)) for p in media.SHOT.glob('scene-*.pc2'))}
    take = next((t for t in active if t['name'] == request.take), None)
    if not take:
        raise Problem('preview_required', 'Preview this camera locally before requesting a paid operation.')
    name = take['name']
    checked = review(run, take, scene)
    movie = f'shot/retake_{name}.mp4'
    if isinstance(request, Render):
        if request.review_id != checked['review_id']:
            raise Problem('review_mismatch', 'The reviewed inputs changed. Reopen preview and get fresh approval.')
        run.render_take(take, reviewed_guide=checked['guide_sha256'])
        return {'movie': movie, 'comparison': f'shot/compare_{name}.mp4', 'assembly': run.lib.raw('assembled_' + name)}
    if isinstance(request, Measure):
        if not (root / movie).is_file() or run.lib.raw('assembled_' + name)['output'] != media.digest(root / movie):
            raise Problem('render_required', 'A current, unmodified assembled movie is required for measurement.')
        run.step_measure([take])
        body = run.lib.raw('measure_' + name)
        return {'take': name, 'camera': run.lib.raw('camera_audit_' + name), 'tracker': body['tracker_status'],
                'closer_to': body['person_is_closer_to'], 'report': f'raw/measure_{name}.json'}
    raise TypeError('Unknown camera action')


def execute(request, workspace, allow_paid):
    sys.path.insert(0, str(PIPELINE))
    if isinstance(request, Doctor):
        return doctor(workspace, allow_paid)
    if isinstance(request, Paid) and not (allow_paid and request.approve):
        raise Problem('approval_required', 'Requires a host started with --allow-paid and explicit approve: true for this call.')
    if not workspace or not workspace.is_dir():
        raise Problem('workspace_required', 'Create the workspace directory first.')
    root = workspace / request.project
    os.environ['RETAKE_PROJECT'] = str(root)
    if root.is_symlink():
        raise Problem('linked_path', 'Do not use a linked project.')
    if isinstance(request, Prepare):
        return prepare(workspace, root, request)
    if not (root / 'project.json').is_file():
        raise Problem('not_found', 'No prepared project with this name in the workspace.')
    if any(p.is_symlink() for p in root.rglob('*')):
        raise Problem('linked_path', 'Use a project without symbolic links.')
    project = read(root / 'project.json')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', t['name']) for t in project.get('takes', [])):
        raise Problem('invalid_project', 'Unsafe take name in project.json.')
    state_file = root / 'raw/agent.json'
    if isinstance(request, Status):
        return status(root, project, read(state_file) if state_file.exists() else {})
    with (root / 'raw/run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import run
        if isinstance(request, Gallery):
            run.step_gallery()
            return {'gallery': 'shot/gallery.html'}
        state = read(state_file) if state_file.exists() else {}
        if not state or any(not Path(run.PROJECT[key]).resolve().is_relative_to(workspace)
                            for key in ('source', 'source_preset') if key in run.PROJECT):
            raise Problem('invalid_project', 'Use a tool-prepared project and keep its source inside this workspace.')
        if isinstance(request, Paid) and any(p['action'] == 'check_fal_history' for p in pending(root)):
            raise Problem('uncertain_submission', 'A submission has no request ID. Check fal history; never delete or resubmit it blindly.')
        try:
            run.media.verify_source()
            current = source_id(root, run.PROJECT, run.media)
        except (ValueError, FileNotFoundError) as issue:
            raise Problem('source_changed', 'Restore the original source, preset and cut before continuing.') from issue
        if current != state['source_id'] or run.N != 144 or run.PROJECT['framesPerSecond'] != 24:
            raise Problem('source_changed', 'The source or prepared cut changed. Restore it or prepare a new project.')
        try:
            if isinstance(request, Reconstruct):
                return reconstruct(run, root, state, request.until)
            return camera_action(run, root, request)
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as issue:
            # Keep sensitive diagnostic context in the project, not in a tool response.
            run.log_file.write(f'{type(request).__name__}: {str(issue)[-1500:]}\n')
            run.log_file.flush()
            raise
