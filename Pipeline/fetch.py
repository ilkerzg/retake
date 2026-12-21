#!/usr/bin/env python3
"""Download result files into the project. usage: fetch.py <url> <dest> [<url> <dest> ...]"""
import os, shutil, sys, tempfile, urllib.request
from pathlib import Path
from urllib.parse import urlsplit


def _check_url(url):
    parts = urlsplit(url)
    local = parts.scheme == 'http' and parts.hostname in ('localhost', '127.0.0.1', '::1')
    if not parts.hostname or parts.username is not None or (parts.scheme != 'https' and not local):
        raise ValueError('Use an HTTPS result URL or a loopback HTTP URL.')


class _ResultRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_ResultRedirect)


def open_result(url, timeout):
    _check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return _opener.open(req, timeout=timeout)


def download(root, url, name):
    path = root / name
    parent = path.parent.resolve()
    if not parent.is_relative_to(root) or path.name in ('', '..') or path.is_symlink():
        sys.exit('Download destinations must be files inside the project.')
    dest = parent / path.name
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=parent, delete=False) as tmp:
        try:
            with open_result(url, timeout=600) as stream:
                shutil.copyfileobj(stream, tmp, length=1024 * 1024)
                size = tmp.tell()
                full = stream.headers.get('Content-Length')
                if not size or (full is not None and size != int(full)):
                    raise IOError(f'Incomplete download: {dest}')
            tmp.close()
            os.replace(tmp.name, dest)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    print(dest, size)


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args or len(args) % 2:
        sys.exit('usage: fetch.py <url> <dest> [<url> <dest> ...]')
    root = Path(os.environ['RETAKE_PROJECT']).resolve()
    for url, name in zip(args[::2], args[1::2]):
        download(root, url, name)
