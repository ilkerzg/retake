"""Opt-in fal GPU execution of the same Blender scene used for local previz.

Only the listed geometry files and the camera job leave the project. No
reference footage, audio, local paths or credentials are part of this bundle.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

os.environ.setdefault('GRPC_DNS_RESOLVER', 'native')
import fal
from fal.toolkit import File

import take_media as media


@fal.function(machine_type='GPU-RTXPRO6000', requirements=['bpy==4.5.4', 'numpy==1.26.4', 'fal-client', 'imageio-ffmpeg'])
def _render(worker, assets_url, assets_hash, job):
    from collections import deque
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import tempfile
    import urllib.request
    import zipfile

    print('Loading camera geometry', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive = root / 'geometry.zip'
        req = urllib.request.Request(assets_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=180) as response, archive.open('wb') as stream:
            shutil.copyfileobj(response, stream)
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != assets_hash:
                raise ValueError('The transferred geometry differs from the local scene.')
        with zipfile.ZipFile(archive) as z:
            for key in z.namelist():
                if Path(key).name != key or Path(key).suffix not in ('.npy', '.ply', '.glb'):
                    raise ValueError('Unexpected geometry bundle member.')
                z.extract(key, root)
        for group in ('meshes', 'models', 'animated'):
            for part in job[group]:
                for field in ('ply', 'glb', 'vertices', 'colours'):
                    if field in part:
                        part[field] = str(root / part[field])
        # Run bpy in a clean process: the next camera cannot inherit objects,
        # callbacks, a frame clock or materials from this render.
        (root/'worker.py').write_text(worker)
        # bpy's Python extension can hang during interpreter teardown after
        # Cycles closes the MP4. The subprocess owns no files after `done`.
        launch = '''import os, runpy, sys
try:
    runpy.run_path("worker.py", run_name="__main__")
except SystemExit as result:
    if result.code:
        raise
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
'''
        job.update(device='OPTIX', save=False, output=str(root/'previz'))
        (root/'job.json').write_text(json.dumps(job))
        print('Rendering', job['takes'][0]['name'], len(job['takes'][0]['path']), 'frames', flush=True)
        # bpy inherits the host's CPU count, not necessarily the runner's
        # quota. Bound render/denoising threads and stream actual progress.
        env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
        history = deque(maxlen=18)
        with subprocess.Popen([sys.executable, '-u', '-c', launch, '--', 'job.json'], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as p:
            done = False
            for line in p.stdout:
                history.append(line[-240:])
                if line.startswith('PREVIZ ') or 'Error' in line or ' | Rendering ' in line:
                    print(line.strip(), flush=True)
                done |= 'PREVIZ done' in line
            if p.wait() or not done:
                raise RuntimeError('Cycles worker failed: ' + ''.join(history)[-2400:])
        name = job['takes'][0]['name']
        prefix = root/('previz-' + name)
        movie = prefix.with_suffix('.mp4').read_bytes()
        masks = {i: (root/f'previz-{name}-classes-{i:04d}.png').read_bytes() for i in job['classes']}
        print('Transferring', len(movie) + sum(map(len, masks.values())), 'bytes', flush=True)
        return movie, masks


class Renderer:
    def __init__(self, worker):
        self.worker = Path(worker).read_text()
        self.bundle = None
        self.files = {}

    def _prepare(self, parts):
        root = media.ROOT.resolve()
        assets = (root/'assets').resolve()
        if assets.parent != root:
            raise ValueError('Geometry must belong to the current project.')
        hashes = {}
        for part in parts:
            for field in ('ply','glb','vertices','colours'):
                if field not in part:
                    continue
                path = Path(part[field]).resolve()
                if not path.is_relative_to(assets) or path.suffix not in {'.npy','.ply','.glb'}:
                    raise ValueError(f'Unexpected geometry input for {part["name"]}.')
                if path not in self.files:
                    digest = media.digest(path)
                    member = digest + path.suffix
                    hashes[member] = path
                    self.files[path] = member
        key = media.fingerprint(sorted(hashes))
        receipt = root/'raw/cycles_geometry.json'
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved['key'] == key:
                return saved
        with tempfile.TemporaryDirectory(dir=root/'tmp') as tmp:
            archive = Path(tmp)/'geometry.zip'
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for member, path in hashes.items():
                    z.write(path, member)
            url = File.from_path(str(archive), content_type='application/zip', repository='fal_v3').url
            record = {'key':key, 'url':url, 'sha256':media.digest(archive), 'objects':len(hashes)}
            media.store(receipt, record)
            return record

    def __call__(self, path):
        job = json.loads(path.read_text())
        if len(job['takes']) != 1 or not job['video'] or job['save'] or job['stills']:
            raise ValueError('The GPU runner expects one video camera job, not a scene export.')
        name = job['takes'][0]['name']
        if not name or not name.replace('_','').replace('-','').isalnum():
            raise ValueError('Invalid camera name.')
        parts = job['models'] + job['meshes'] + job['animated']
        # White and painted takes can share the same geometry bundle within a batch.
        if self.bundle is None:
            self.bundle = self._prepare(parts)
        for part in parts:
            for field in ('ply','glb','vertices','colours'):
                if field in part:
                    part[field] = self.files[Path(part[field]).resolve()]
        remote = {key:job[key] for key in ('models','meshes','animated','takes','size','ground','framesPerSecond',
                                           'focalPixels','video','save','classes','samples','decimate','paint')}
        remote.update(detailed=job.get('detailed',False), set_detail=bool(job.get('set_detail')))
        movie, masks = _render(self.worker, self.bundle['url'], self.bundle['sha256'], remote)
        if not movie or set(masks)!=set(job['classes']):
            raise IOError('Incomplete Cycles result.')
        with tempfile.TemporaryDirectory(dir=media.SHOT) as tmp:
            camera = 'previz-' + name
            clip = Path(tmp)/(camera+'.mp4')
            clip.write_bytes(movie)
            for i,data in masks.items():
                if not data.startswith(b'\x89PNG\r\n\x1a\n'):
                    raise IOError(f'Invalid class pass for frame {i}.')
                image = Path(tmp)/f'{camera}-classes-{i:04d}.png'
                image.write_bytes(data)
                image.replace(media.SHOT/image.name)
            clip.replace(media.SHOT/clip.name)
        media.store(media.ROOT/f'raw/cycles_{name}.json', {
            'geometry':self.bundle['key'], 'worker':hashlib.sha256(self.worker.encode()).hexdigest(),
            'job':media.digest(path), 'video':hashlib.sha256(movie).hexdigest(),
            'blender':'4.5.4', 'backend':'fal / OptiX', 'samples':job['samples']})


if __name__ == '__main__':
    # Dispatch as a standalone script so fal serializes the function by
    # value. The remote worker has no access to local project modules.
    worker = Path(__file__).resolve().parents[1]/'BlenderWorker/scene_previz.py'
    Renderer(worker)(Path(sys.argv[1]))
