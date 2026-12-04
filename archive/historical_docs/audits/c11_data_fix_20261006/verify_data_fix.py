"""Verify ZIP notebook smoke and compare numerical behavior to the audited v5 smoke."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
before = ROOT/'logs/c11_audit_8seed_smoke_20261006'
after = ROOT/'logs/c11_v6_zip_smoke_final_20261006'
old = torch.load(before/'hopper-medium.pt', map_location='cpu', weights_only=False)
new = torch.load(after/'hopper-medium.pt', map_location='cpu', weights_only=False)
assert set(old['model']) == set(new['model'])
for name, value in old['model'].items():
    torch.testing.assert_close(value, new['model'][name], rtol=0, atol=0)
previous = json.loads((before/'hopper-medium.json').read_text(encoding='utf-8'))
current = json.loads((after/'hopper-medium.json').read_text(encoding='utf-8'))
assert previous['data'] == current['data']
assert previous['evaluation']['reset_seeds'] == current['evaluation']['reset_seeds']
rollouts = 0
for mode, row in current['evaluation']['modes'].items():
    for field in ('returns', 'lengths', 'terminated', 'truncated', 'edits'):
        a, b = np.asarray(previous['evaluation']['modes'][mode][field]), np.asarray(row[field])
        assert a.shape == b.shape == (8, 2)
        np.testing.assert_array_equal(a, b)
    rollouts += len(row['returns'])*len(row['returns'][0])
manifest = json.loads((after/'manifest.json').read_text(encoding='utf-8'))
assert manifest['status'] == 'complete'
source = (ROOT/'code/talp_c11_kaggle.py').read_text(encoding='utf-8')
assert hashlib.sha256(source.encode()).hexdigest() == manifest['source_sha256']
assert manifest['config']['seeds'] == list(range(501, 509))
discovery = json.loads((after/'data_discovery.json').read_text(encoding='utf-8'))
assert not discovery['missing_datasets']
cached_files = list((after/'dataset_cache').rglob('main_data.hdf5'))
assert len(cached_files) == 1
verification = {'version': manifest['version'], 'source_sha256': manifest['source_sha256'],
                'code_fingerprint': manifest['code_fingerprint'], 'execution': 'pasted Kaggle cell; no __file__; notebook argv ignored',
                'input': str(ROOT/'archives/minari_mujoco10.zip'), 'requested_datasets': manifest['config']['datasets'],
                'cached_hdf5_files': len(cached_files), 'new_weights_equal_v5_bitwise': True,
                'raw_episode_fields_equal_v5_bitwise': True, 'data_provenance_equal_v5': True,
                'status': manifest['status'], 'rollouts': rollouts, 'shape_each_mode': [8, 2],
                'seconds': manifest['seconds'], 'claim_status': 'technical smoke, not efficacy or GPU validation'}
(OUT/'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(verification, ensure_ascii=False, indent=2))
