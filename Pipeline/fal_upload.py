#!/usr/bin/env python3
"""Upload local files to the fal CDN with the CLI login and verify the round trip.

usage: fal_upload.py <path> [<path> ...]
Writes/updates raw/uploads.json: {relative path: {url, sha256, bytes, verified}}.
The login is used only through fal.toolkit (never read directly).
"""
import fcntl, hashlib, json, mimetypes, os, sys, tempfile
from pathlib import Path

from fetch import open_result

PROJECT = Path(os.path.abspath(os.environ['RETAKE_PROJECT']))
ROOT = PROJECT.resolve()
LEDGER = ROOT / 'raw/uploads.json'
LOCK = LEDGER.with_suffix('.json.lock')


def main():
    led = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    for p in sys.argv[1:]:
        path = Path(os.path.abspath(p))
        source = path.resolve()
        if not source.is_relative_to(ROOT) or not source.is_file():
            sys.exit('Upload inputs must be regular files inside the project.')
        # Keep the caller's ledger key even when the project directory is a symlink.
        rel = str(path.relative_to(PROJECT) if path.is_relative_to(PROJECT) else source.relative_to(ROOT))
        ap = str(source)
        with open(ap, 'rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if rel in led and led[rel]["sha256"] == sha and led[rel]["verified"]:
            print(rel, led[rel]["url"], "(cached)")
            continue
        from fal.toolkit import File
        ctype = mimetypes.guess_type(ap)[0] or "application/octet-stream"
        f = File.from_path(ap, content_type=ctype, repository="fal_v3")
        with open_result(f.url, timeout=120) as back:
            ok = hashlib.file_digest(back, 'sha256').hexdigest() == sha
        led[rel] = {"url": f.url, "sha256": sha, "bytes": os.stat(ap).st_size, "verified": ok}
        with tempfile.NamedTemporaryFile('w', dir=LEDGER.parent, delete=False) as stream:
            try:
                json.dump(led, stream, indent=1)
                stream.close()
                os.replace(stream.name, LEDGER)
            finally:
                Path(stream.name).unlink(missing_ok=True)
        print(rel, f.url, "byte-identical" if ok else "MISMATCH")
        if not ok:
            sys.exit(2)


if __name__ == "__main__":
    if any(path.is_symlink() for path in (LEDGER.parent, LEDGER, LOCK)):
        sys.exit('Upload metadata must not use symbolic links.')
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
