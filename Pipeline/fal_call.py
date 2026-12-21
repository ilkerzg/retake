#!/usr/bin/env python3
"""Call one fal endpoint with the CLI login (same path as `fal api`) and keep the raw result.

usage: fal_call.py <name> <model_id> <params.json>
Writes raw/<name>.json = {name, model_id, request_id, params, seconds, logs_tail, result | error}.
Refuses to overwrite an existing raw/<name>.json (a paid call is never silently repeated).
"""
import fcntl, json, os, sys, time
from pathlib import Path

import fal.apps

ROOT = os.environ['RETAKE_PROJECT']


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.new')
    temporary.write_text(json.dumps(value, indent=1, allow_nan=False))
    temporary.replace(path)


def main():
    name, model_id, params_path = sys.argv[1:4]
    out = Path(ROOT, 'raw', name + '.json')
    pending = out.with_suffix('.json.pending')
    params = json.loads(Path(params_path).read_text())
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists() or pending.exists():
            rec = json.loads((out if out.exists() else pending).read_text())
            if rec.get('model_id') != model_id or rec.get('params') != params:
                sys.exit(f'{name}: different inputs already recorded; choose a new job name')
            if out.exists():
                print('Reusing receipt:', out)
                return
            if not rec.get('request_id'):
                sys.exit(f'{name}: submission not confirmed. Check fal history before retrying.')
            handle = fal.apps.RequestHandle(app_id=model_id, request_id=rec['request_id'])
        else:
            rec = dict(name=name, model_id=model_id, params=params, submitted_unix=time.time())
            # Reserve the name before submit. An interrupted submit may still be billable.
            save(pending, rec)
            handle = fal.apps.submit(model_id, params)
            rec['request_id'] = handle.request_id
            save(pending, rec)
        print('request_id', handle.request_id, flush=True)
        logs = []
        # Network errors leave the request resumable. Never submit again to recover it.
        for ev in handle.iter_events(logs=True):
            if isinstance(ev, fal.apps.InProgress) and ev.logs:
                logs.extend(str(line.get('message', line)) for line in ev.logs)
                logs = logs[-40:]
            time.sleep(1.0)
        try:
            rec['result'] = handle.fetch_result()
        except Exception as error:
            rec['last_fetch_error'] = repr(error)[:1000]
            save(pending, rec)
            raise
        rec.pop('last_fetch_error', None)
        rec.update(seconds=round(time.time() - rec['submitted_unix'], 1), logs_tail=logs)
        save(out, rec)
        pending.unlink()
        print('seconds', rec['seconds'], 'ok')


if __name__ == "__main__":
    main()
