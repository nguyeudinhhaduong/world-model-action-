"""Stream the pilot log and download small outputs after completion.

The access token is requested through getpass and stays in this process only.
"""
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'.kaggle_cli_runtime'))
os.environ['KAGGLE_API_TOKEN'] = getpass.getpass('Token: ')
import kaggle

KERNEL = 'duong125/talp-c11-calibration-pilot-20261103-827e97'
assert kaggle.api.config_values.get('username') == 'duong125'
seen = set()
logpath = HERE/'live_log.jsonl'
while True:
    status = kaggle.api.kernels_status(KERNEL)
    print('STATUS', status, datetime.now(timezone.utc).isoformat(), flush=True)
    if getattr(status.status, 'name', str(status.status)).upper() not in ('RUNNING', 'QUEUED', 'PENDING', 'NEW_SCRIPT'):
        print('FINAL_STATUS', status, flush=True)
        files, _ = kaggle.api.kernels_output(KERNEL, str(HERE/'output'),
                        file_pattern=r'\.json$|run\.log$', page_size=100)
        print('DOWNLOADED', len(files), 'files', flush=True)
        break
    try:
        for event in kaggle.api.kernels_logs_stream(KERNEL+'/1'):
            key = json.dumps(event, sort_keys=True)
            if key not in seen:
                seen.add(key)
                with logpath.open('a', encoding='utf-8') as f:
                    f.write(key+'\n')
                line = str(event.get('data', '')).strip()
                if line and ('[C11' in line or 'CALIBRATION' in line or 'RESULT' in line or
                             'Traceback' in line or 'Error' in line or 'COMPLETE' in line):
                    print(line, flush=True)
    except Exception as exc:
        print('STREAM_RECONNECT', type(exc).__name__, flush=True)
    time.sleep(10)
