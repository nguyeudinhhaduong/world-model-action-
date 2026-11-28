"""Capture a bounded snapshot of a Kaggle run without persisting credentials."""
import getpass
import json
import os
from pathlib import Path
import sys
import threading
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '.kaggle_cli_runtime'))
os.environ['KAGGLE_API_TOKEN'] = getpass.getpass('Token: ')
import kaggle

KERNEL = 'duong125/talp-c11-full-20261103-79a20f'
assert kaggle.api.config_values.get('username') == 'duong125'
status = kaggle.api.kernels_status(KERNEL)
print('STATUS', status, flush=True)
events = []


def read_stream():
    try:
        for event in kaggle.api.kernels_logs_stream(KERNEL + '/2'):
            events.append(event)
    except Exception as exc:
        print('Stream ended:', type(exc).__name__, flush=True)


worker = threading.Thread(target=read_stream, daemon=True)
worker.start()
worker.join(15)
snapshot = list(events)
out = Path(__file__).parent / 'monitor_snapshot.json'
out.write_text(json.dumps({'captured_utc': datetime.now(timezone.utc).isoformat(),
                           'kernel': KERNEL, 'version': 2, 'status': str(status),
                           'events': snapshot}, indent=2), encoding='utf-8')
lines = ''.join(str(event.get('data', '')) for event in snapshot).splitlines()
print('\n'.join(lines[-25:]), flush=True)
print('SNAPSHOT', out, 'EVENTS', len(snapshot), flush=True)
