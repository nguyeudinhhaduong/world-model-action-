"""Extract reported mean returns from the separately supplied Kaggle console log.

This deliberately does not infer per-seed statistics or run provenance.
"""
from pathlib import Path
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
source = ROOT / 'user_pasted_log.txt'
raw = source.read_bytes()
pattern = re.compile(
    r'^\[C11 (?P<seconds>[\d.]+)s\] (?P<dataset>[\w-]+) duration '
    r'(?P<mode>task|bc_ensemble|random_p10|proposal_p10|planq_p10|guard_p10): '
    r'raw=(?P<return>[-\d.]+) edits=(?P<edits>\d+)$', re.MULTILINE)
rows = []
for match in pattern.finditer(raw.decode('utf-8-sig').replace('\r\n', '\n')):
    item = match.groupdict()
    item['seconds'] = float(item['seconds'])
    item['return'] = float(item['return'])
    item['edits'] = int(item['edits'])
    rows.append(item)
if not rows:
    raise ValueError('No evaluation rows found in source log')
groups = {}
for row in rows:
    dataset = groups.setdefault(row['dataset'], {})
    if row['mode'] in dataset:
        raise ValueError('Duplicate dataset/mode in source log')
    dataset[row['mode']] = row
for dataset in groups.values():
    if set(dataset) != {'task', 'bc_ensemble', 'random_p10', 'proposal_p10', 'planq_p10', 'guard_p10'}:
        raise ValueError('Incomplete mode set')
for row in rows:
    modes = groups[row['dataset']]
    row['delta_vs_task'] = round(row['return'] - modes['task']['return'], 3)
    row['delta_vs_bc_ensemble'] = round(row['return'] - modes['bc_ensemble']['return'], 3)
    row['delta_vs_random'] = round(row['return'] - modes['random_p10']['return'], 3)
with (ROOT / 'pasted_summary.csv').open('w', newline='', encoding='utf-8') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
(ROOT / 'pasted_summary.json').write_text(json.dumps({
    'input_sha256': hashlib.sha256(raw).hexdigest(),
    'provenance': 'User-pasted console output; separate run, metadata not yet available',
    'limitation': 'Only printed aggregate returns and edit counts; no training-seed uncertainty',
    'rows': rows,
}, indent=2), encoding='utf-8')
print(f'Parsed {len(rows)} mode rows across {len(groups)} datasets')
for name, modes in groups.items():
    print(name, 'proposal-task', round(modes['proposal_p10']['delta_vs_task'], 3),
          'guard-task', round(modes['guard_p10']['delta_vs_task'], 3),
          'guard-proposal', round(modes['guard_p10']['return'] - modes['proposal_p10']['return'], 3))
