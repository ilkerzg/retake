"""Offline, consumer-facing checks. No model requests or downloaded media."""
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

from Pipeline.executables import blender_path, splat_runtime
from Pipeline.splat_field import observe
from Pipeline.splat_guide import compose

ROOT = Path(__file__).resolve().parents[1]


def movie(workspace):
    source = workspace / 'clip with spaces.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                    'testsrc2=size=96x128:rate=30:duration=6', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', source], check=True)
    return source


def command(workspace, tool, data, *, paid=False):
    args = [sys.executable, '-m', 'retake', '--workspace', str(workspace)]
    if paid:
        args.append('--allow-paid')
    # No user account or API keys in child environments, even on a developer machine.
    env = {'HOME': str(workspace), 'PATH': os.environ['PATH'], 'RETAKE_BLENDER': blender_path()}
    if tool == 'preview' and data.get('splats'):
        for key in ('RETAKE_CHROME', 'TERN_PANE', 'TERN_DAEMON_SOCKET', 'TERN_WINDOW_KEY'):
            if key in os.environ:
                env[key] = os.environ[key]
        if 'TERN_PANE' in env and sys.platform == 'darwin':
            env.setdefault('TERN_DAEMON_SOCKET', str(Path.home() / 'Library/Application Support/Tern/daemon.sock'))
    proc = subprocess.run([*args, 'call', tool, '-'], input=json.dumps(data), capture_output=True,
                          text=True, cwd=ROOT, env=env, timeout=120)
    if not proc.stdout:
        raise AssertionError(proc.stderr)
    result = json.loads(proc.stdout)
    if proc.returncode != (0 if result['ok'] else 1):
        raise AssertionError((result, proc.returncode))
    return result


def add_geometry(root):
    """Small known 3D motion so tests can exercise real Cycles without remote fitting."""
    ply = root / 'assets/actor.ply'
    points = np.array([[-.42, -.65, -3.3], [.42, -.65, -3.3], [0, -.65, -2.6], [0, .65, -3]], dtype='<f4')
    with ply.open('wb') as out:
        out.write(b'ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nproperty float y\n'
                  b'property float z\nelement face 4\nproperty list uchar int vertex_indices\nend_header\n')
        points.tofile(out)
        for tri in ((0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)):
            out.write(struct.pack('<Biii', 3, *tri))
    vertices = root / 'assets/motion.npy'
    motion = np.repeat(points[None], 144, axis=0)
    motion[:, :, 0] += np.linspace(-.2, .2, 144)[:, None]
    np.save(vertices, motion)
    shot = {'size': [96, 128], 'focalPixels': 123, 'framesPerSecond': 24, 'samples': 1, 'decimate': 1,
            'ground': {'point': [0, -.65, 0], 'normal': [0, 1, 0], 'grid': 1}, 'models': [], 'meshes': [],
            'animated': [{'name': 'dancer', 'ply': str(ply), 'vertices': str(vertices)}],
            'takes': [{'name': 'original', 'path': [np.eye(4).tolist()] * 144}],
            'detailed': True, 'set_detail': {'lock': 'Keep the ground fixed.'}}
    (root / 'shot.json').write_text(json.dumps(shot))
    project = json.loads((root / 'project.json').read_text())
    (root / 'project.json').write_text(json.dumps(dict(project, look='A moving tetrahedron.')))
    (root / 'raw/face_performance.json').write_text(json.dumps({'active': False}))
    progress = root / 'raw/agent.json'
    progress.write_text(json.dumps(dict(json.loads(progress.read_text()), through='finish')))


def add_survey(root):
    shot = json.loads((root / 'shot.json').read_text())
    path = json.dumps(shot['takes'][0]['path'], separators=(',', ':')).encode()
    views = []
    actor = Image.new('L', (96, 128))
    actor.paste(255, (30, 33, 66, 95))
    depth = np.where(np.asarray(actor), 3., 6.).astype('f')
    for f in (0, 36, 72, 108, 142):
        views.append({'frame': f, 'metres_per_depth_unit': 1.})
        actor.save(root / f'shot/masks/{f:03d}.png')
        Image.new('L', actor.size).save(root / f'shot/people/{f:03d}.png')
        np.save(root / f'assets/moge_depth_{f:03d}.npy', depth)
    survey = {'camera': hashlib.sha256(path).hexdigest(), 'views': views, 'objects': [],
              'source': hashlib.sha256((root / 'segment.mp4').read_bytes()).hexdigest()}
    (root / 'raw/scene_survey.json').write_text(json.dumps(survey))


class ToolChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.space = Path(tmp.name).resolve()
        self.root = self.space / 'walk'

    def call(self, tool, *, paid=False, fail=None, **data):
        result = command(self.space, tool, {'project': 'walk', **data}, paid=paid)
        log = self.root / 'run.log'
        self.assertEqual(result.get('code'), fail, (result, log.read_text()[-800:] if log.exists() else ''))
        return result

    def test_short_cut_does_not_reserve_name_and_success_is_immutable(self):
        source = movie(self.space).name
        self.call('prepare', source=source, start_seconds=2.5, fail='invalid_source')
        self.assertFalse(self.root.exists())
        cut = self.call('prepare', source=source)
        self.assertEqual((cut['frames'], cut['fps'], cut['size']), (144, 24, [96, 128]))
        self.assertEqual(len(list((self.root / 'shot/frames').glob('*.jpg'))), 144)
        self.call('prepare', source=source, fail='already_exists')
        (self.root / 'shot/frames/072.jpg').write_bytes(b'changed')
        self.call('preview', take='new', preset='high', fail='source_changed')

    def test_pinned_cut_rejects_replacement_and_retiming(self):
        source = movie(self.space)
        spec = {'filename': source.name, 'title': 'Test', 'source_url': 'https://example.org/source',
                'start_frame': 0, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
        (self.space / 'preset.json').write_text(json.dumps(spec))
        self.call('prepare', source='preset.json', start_seconds=1, fail='invalid_source')
        self.call('prepare', source='preset.json')
        source.write_bytes(b'not the original')
        self.call('export_scene', fail='source_changed')

    def test_no_workspace_escape_or_scope_injection(self):
        self.call('status', project='../escape', fail='invalid_input')
        self.call('prepare', source='/tmp/foreign.mp4', fail='invalid_source')
        self.call('prepare', source='../outside.mp4', fail='invalid_source')
        with tempfile.TemporaryDirectory() as outside:
            outside_movie = Path(outside) / 'outside.mp4'
            outside_movie.touch()
            (self.space / 'link.mp4').symlink_to(outside_movie)
            self.call('prepare', source='link.mp4', fail='invalid_source')
            self.root.symlink_to(outside, target_is_directory=True)
            self.call('status', fail='linked_path')
        self.call('status', workspace=str(self.space.parent), fail='invalid_input')

    def test_remote_work_needs_both_approvals_and_a_known_receipt(self):
        for name, data in [('reconstruct', {'until': 'subject'}), ('render', {'take': 'a', 'review_id': '0' * 64}),
                           ('measure', {'take': 'a'})]:
            self.call(name, **data, approve=True, fail='approval_required')
            self.call(name, **data, paid=True, approve=False, fail='approval_required')
            self.call(name, **data, paid=True, approve='true', fail='invalid_input')
        self.call('reconstruct', until='takes', approve=True, fail='invalid_input')
        self.call('prepare', source=movie(self.space).name)
        receipt = self.root / 'raw/retake_first.json.pending'
        receipt.write_text(json.dumps({'params': {'private': 'not-for-client'}}))
        state = self.call('status')
        self.assertEqual(state['pending'], [{'job': 'retake_first', 'action': 'check_fal_history'}])
        self.assertNotIn('not-for-client', json.dumps(state))
        self.call('render', paid=True, take='first', approve=True, review_id='0' * 64, fail='uncertain_submission')
        receipt.write_text(json.dumps({'request_id': 'recorded'}))
        self.assertEqual(self.call('status')['pending'][0]['action'], 'resume_same_job')
        with (self.root / 'raw/run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.call('gallery', fail='busy')
            self.assertEqual(self.call('status')['frames'], 144)

    def test_ambiguous_or_unbounded_camera_is_rejected_before_blender(self):
        key = {'frame': 0, 'orbit': 0, 'elevation': 0}
        for values in ([key, key], [dict(key, frame=2), key], [dict(key, frame=144)], [dict(key, frame=True)],
                       [dict(key, orbit=float('nan'))], [dict(key, distance=-1)], [dict(key, elevation=90)],
                       [key, dict(key, frame=1, distance=3)]):
            self.call('preview', take='cam', keys=values, fail='invalid_input')
        self.call('preview', take='cam', keys=[key], preset='high', fail='invalid_input')
        self.call('preview', take='cam', keys=[key], splats='true', fail='invalid_input')
        for reserved in ('scene', 'original', 'source', '../camera'):
            self.call('preview', take=reserved, keys=[key], fail='invalid_input')

    def test_mcp_isolates_projects_and_preserves_explicit_denials(self):
        source = movie(self.space)

        async def exercise():
            params = StdioServerParameters(command=sys.executable, cwd=str(ROOT),
                                           args=['-m', 'retake', '--workspace', str(self.space), 'mcp'])
            async with stdio_client(params) as streams, ClientSession(*streams) as session:
                await session.initialize()
                tools = {t.name: t for t in (await session.list_tools()).tools}
                self.assertIn('review_id', tools['render'].inputSchema['required'])
                self.assertFalse(tools['preview'].annotations.openWorldHint)
                self.assertIn('splats', tools['preview'].inputSchema['properties'])
                self.assertNotIn('splats', tools['render'].inputSchema['properties'])
                prepared = await session.call_tool('prepare', {'project': 'one', 'source': source.name})
                self.assertEqual(prepared.structuredContent['frames'], 144)
                absent = await session.call_tool('status', {'project': 'two'})
                self.assertTrue(absent.isError)
                self.assertEqual(absent.structuredContent['code'], 'not_found')
                denied = await session.call_tool('reconstruct', {'project': 'one', 'until': 'subject', 'approve': True})
                self.assertTrue(denied.isError)
                self.assertEqual(denied.structuredContent['code'], 'approval_required')
                current = await session.call_tool('status', {'project': 'one'})
                self.assertFalse(current.isError)
                self.assertEqual(current.structuredContent['pending'], [])
                self.assertIsNone(current.structuredContent['through'])
        asyncio.run(exercise())

    def test_gaps_in_crowd_masks_do_not_bake_nearby_people_into_the_background(self):
        self.call('prepare', source=movie(self.space).name)
        add_geometry(self.root)
        add_survey(self.root)
        crowd = Image.new('L', (96, 128))
        crowd.paste(255, (72, 36, 86, 60))
        crowd.save(self.root / 'shot/people/000.png')
        depth = self.root / 'assets/moge_depth_000.npy'
        z = np.load(depth)
        z[:, :14] = 12
        np.save(depth, z)
        # A static-object detection wrongly includes an unmasked guest at the same depth.
        (self.root / 'assets/survey').mkdir()
        Image.new('L', (10, 20), 255).save(self.root / 'assets/survey/foliage.png')
        item = {'frame': 0, 'label': 'shrub', 'box': [17, 35, 27, 55], 'mask': 'assets/survey/foliage.png'}
        scene = json.loads((self.root / 'shot.json').read_text())
        _, _, labels = observe(self.root, {'frame': 0, 'metres_per_depth_unit': 1.}, [item], scene, np.eye(4))
        self.assertEqual(labels[45, 21], 0)   # unmasked guest in front of the shrub
        self.assertEqual(labels[45, 8], 1)    # distant wall behind the crowd
        self.assertEqual(labels[15, 21], 1)   # unobstructed row at the same depth
        self.assertEqual(labels[45, 77], 0)   # segmented guest

    def test_splat_composition_preserves_occlusion_and_rejects_thin_support(self):
        clay = np.full((64, 80, 3), 170, np.uint8)
        matte = np.full_like(clay, 255)
        matte[:, 20:30] = (0, 0, 255)     # actor
        matte[:, 30:40] = (0, 255, 255)   # guest
        matte[:, 40:50] = (0, 255, 0)     # foreground flowers
        color = np.full_like(clay, (40, 80, 120))
        alpha = np.full(clay.shape[:2], 255, np.uint8)
        out, share, used = compose(clay, matte, [('background', color, alpha)], 1.)
        self.assertTrue(used)
        self.assertGreater(share, .5)
        np.testing.assert_array_equal(out[:, 20:50], clay[:, 20:50])
        np.testing.assert_array_equal(out[20, 65], color[20, 65])
        alpha.fill(0)
        alpha[:, 66] = 255
        out, share, used = compose(clay, matte, [('background', color, alpha)], 1.)
        self.assertFalse(used)
        self.assertEqual(share, 0.)
        np.testing.assert_array_equal(out, clay)

    def test_missing_or_mismatched_splat_evidence_never_orders_a_repair(self):
        self.call('prepare', source=movie(self.space).name)
        add_geometry(self.root)
        spec = json.loads((ROOT / 'examples/splats.json').read_text())
        self.call('preview', **spec, fail='splat_inputs')
        add_survey(self.root)
        survey = self.root / 'raw/scene_survey.json'
        data = json.loads(survey.read_text())
        survey.write_text(json.dumps(dict(data, camera='0'*64)))
        self.call('preview', **spec, fail='splat_inputs')
        survey.write_text(json.dumps(dict(data, objects=[{'mask': '../foreign.png'}])))
        self.call('preview', **spec, fail='splat_inputs')
        self.assertFalse(self.call('status')['takes'])
        self.assertFalse((self.root / 'raw/uploads.json').exists())

    @unittest.skipUnless(shutil.which(blender_path()), 'Install Blender for the full fallback and review check')
    def test_unobserved_camera_falls_back_and_stale_depth_blocks_approval(self):
        self.call('prepare', source=movie(self.space).name)
        add_geometry(self.root)
        add_survey(self.root)
        keys = [{'frame': 0, 'orbit': 90, 'elevation': 0}]
        plain = self.call('preview', take='clay', keys=keys)
        self.assertFalse(plain['splats'])
        self.call('preview', take='clay', splats=True, fail='take_conflict')
        mixed = self.call('preview', take='turn', keys=keys, splats=True)
        self.assertEqual(mixed['splat_coverage']['blender_only_frames'], 144)
        self.assertEqual(mixed['splat_coverage']['mean'], 0.)
        self.assertEqual(mixed['guide_sha256'], plain['guide_sha256'])
        self.assertEqual(self.call('preview', take='turn')['review_id'], mixed['review_id'])
        self.call('preview', take='turn', splats=False, fail='take_conflict')
        self.call('render', take='turn', paid=True, approve=True, review_id=plain['review_id'], fail='review_mismatch')
        np.save(self.root / 'assets/moge_depth_036.npy', np.full((128, 96), 5., 'f'))
        self.call('render', take='turn', paid=True, approve=True, review_id=mixed['review_id'], fail='stale_preview')
        self.assertEqual(self.call('preview', take='clay', splats=False)['review_id'], plain['review_id'])
        self.assertFalse((self.root / 'raw/uploads.json').exists())

    @unittest.skipUnless(shutil.which(blender_path()) and all(splat_runtime().values()),
                         'Install Blender and the optional WebGL2 renderer')
    def test_local_webgl_preview_keeps_the_sparse_paid_measurement_schedule(self):
        self.call('prepare', source=movie(self.space).name)
        add_geometry(self.root)
        add_survey(self.root)
        keys = [{'frame': 0, 'orbit': 0, 'elevation': 0}, {'frame': 24, 'orbit': 85, 'elevation': 0}]
        mixed = self.call('preview', take='moving', keys=keys, splats=True, references='segment')
        self.assertTrue(mixed['splats'])
        self.assertGreater(mixed['splat_coverage']['first_second'], .05)
        self.assertEqual(mixed['splat_coverage']['last_second'], 0.)
        self.assertEqual(mixed['planned_inputs']['reference_video_urls'], ['segment.mp4'])
        self.assertEqual(mixed['planned_inputs']['video_url'], mixed['guide'])
        self.assertEqual(mixed['guide_sha256'], hashlib.sha256((self.root / mixed['guide']).read_bytes()).hexdigest())
        self.assertTrue(self.call('status')['takes'][0]['splats'])
        masks = list((self.root / 'shot').glob('previz-moving-classes-*.png'))
        self.assertEqual(sorted(int(p.stem.split('-')[-1]) for p in masks), list(range(2, 144, 12)))
        self.assertEqual(self.call('preview', take='moving')['review_id'], mixed['review_id'])
        (self.root / 'shot/people/072.png').unlink()
        self.call('render', take='moving', paid=True, approve=True, review_id=mixed['review_id'], fail='stale_preview')
        self.assertFalse((self.root / 'raw/uploads.json').exists())
        self.assertFalse(list((self.root / 'tmp').rglob('*.bin')))

    @unittest.skipUnless(shutil.which(blender_path()), 'Install Blender to run the real Cycles integration')
    def test_matched_still_approval_does_not_reorder_a_submitted_reference(self):
        self.call('prepare', source=movie(self.space).name)
        add_geometry(self.root)
        mask = Image.new('L', (96, 128))
        mask.paste(255, (31, 37, 65, 91))
        mask.save(self.root / 'shot/masks/072.png')
        result = self.call('preview', take='framed', match_view=True, keys=[{'frame': 0, 'orbit': 40, 'elevation': 5}])
        self.assertTrue(result['generate_matched_still'])
        self.assertEqual(result['matched_still_model'], 'google/nano-banana-3/edit')
        self.assertEqual(result['planned_inputs']['reference_image_urls'], [])
        raw = self.root / 'raw'
        (raw / 'retake_framed.json.pending').write_text(json.dumps({'request_id': 'recorded'}))
        record = raw / 'photo_check_framed.json'
        record.write_text(json.dumps({'accepted': True, 'model_id': result['matched_still_model']}))
        resumed = self.call('preview', take='framed')
        self.assertFalse(resumed['generate_matched_still'])
        self.assertEqual(resumed['review_id'], result['review_id'])
        # An older accepted still must not be presented as a fresh edit by the current model.
        record.write_text(json.dumps({'accepted': True}))
        previous = self.call('preview', take='framed')
        self.assertFalse(previous['generate_matched_still'])
        self.assertIsNone(previous['matched_still_model'])
        self.assertNotEqual(previous['review_id'], result['review_id'])
        self.assertFalse((raw / 'uploads.json').exists())

    @unittest.skipUnless(shutil.which(blender_path()), 'Install Blender to run the real Cycles integration')
    def test_moving_camera_export_review_and_stale_guide(self):
        self.call('prepare', source=movie(self.space).name)
        add_geometry(self.root)
        self.call('preview', take='face', references='performance', keys=[{'frame': 0, 'orbit': 5, 'elevation': 1}], fail='no_face_track')
        spec = json.loads((ROOT / 'examples/orbit.json').read_text())
        preview = self.call('preview', **spec)
        plan = preview['planned_inputs']
        self.assertNotIn('reference_video_urls', plan)
        self.assertEqual(plan['reference_image_urls'], [f'shot/frames/{f:03d}.jpg' for f in (0, 72, 143)])
        self.assertIn('Keep the ground fixed.', plan['prompt'])
        self.assertEqual(self.call('preview', take='orbit')['review_id'], preview['review_id'])
        self.call('preview', take='orbit', references='segment', fail='take_conflict')
        guide = self.root / preview['guide']
        frames = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                          'stream=nb_frames', '-of', 'csv=p=0', guide], text=True)
        self.assertEqual(int(frames), 144)
        camera = json.loads((self.root / 'takes/orbit.json').read_text())['takes'][0]['path']
        self.assertGreater(camera[72][0][3] - camera[0][0][3], 1)
        self.assertGreater(camera[72][1][3], camera[0][1][3])
        files = self.call('export_scene')
        self.assertTrue((self.root / files['scene']).is_file())
        self.assertEqual(files['motion'], ['shot/scene-dancer.pc2'])
        self.call('measure', paid=True, take='orbit', approve=True, fail='render_required')
        self.call('render', paid=True, take='orbit', approve=True, review_id='0' * 64, fail='review_mismatch')
        guide.write_bytes(b'not the reviewed guide')
        self.call('render', paid=True, take='orbit', approve=True, review_id=preview['review_id'], fail='stale_preview')
        self.assertFalse((self.root / 'raw/uploads.json').exists())
        self.assertFalse(list((self.root / 'raw').glob('retake_*')))
