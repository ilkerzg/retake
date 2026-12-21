"""Resolve the same local executables for preflight and rendering."""
import json
import os
from pathlib import Path
import shutil
import sys


def blender_path():
    bundle = Path('/Applications/Blender.app/Contents/MacOS/Blender')
    return (os.environ.get('RETAKE_BLENDER') or shutil.which('blender')
            or (str(bundle) if bundle.is_file() else 'blender'))


SPLAT_RENDERER = Path(__file__).with_name('splats')


def splat_browser():
    if os.environ.get('RETAKE_CHROME'):
        return shutil.which(os.environ['RETAKE_CHROME'])
    if sys.platform == 'darwin' and os.environ.get('TERN_PANE', '').isdigit() and shutil.which('tern'):
        return 'tern'
    return (shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser') or
            shutil.which('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'))


def splat_runtime():
    deps = json.loads((SPLAT_RENDERER / 'package.json').read_text())['dependencies']

    def installed(name, version):
        path = SPLAT_RENDERER / 'node_modules' / name / 'package.json'
        return path.is_file() and json.loads(path.read_text()).get('version') == version

    return {'node': bool(shutil.which('node')), 'browser': bool(splat_browser()),
            'packages': all(installed(k, v) for k, v in deps.items())}
