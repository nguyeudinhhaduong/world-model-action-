"""Verify the completed eight-seed notebook smoke and export official baseline settings."""
from pathlib import Path
import ast
import csv
import difflib
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
run = ROOT/'logs/c11_audit_8seed_smoke_20261006'
manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
result = json.loads((run/'hopper-medium.json').read_text(encoding='utf-8'))
assert manifest['status'] == 'complete'
assert manifest['config']['seeds'] == list(range(501, 509))
assert result['evaluation']['reset_seeds'] == [8810000, 8810001]
assert manifest['source_sha256'] is not None
source = (OUT/'talp_c11_v5_audited_source.py').read_text(encoding='utf-8')
assert hashlib.sha256(source.encode()).hexdigest() == manifest['source_sha256']
assert manifest['code_fingerprint'] == result['signature']['code']
shapes = {}
for mode, row in result['evaluation']['modes'].items():
    for key in ('returns', 'lengths', 'terminated', 'truncated', 'edits'):
        assert len(row[key]) == 8 and all(len(seed) == 2 for seed in row[key])
    shapes[mode] = [8, 2]
verification = {'status': 'passed', 'version': manifest['version'], 'execution': 'pasted cell; no __file__; argv contains -f kernel.json',
                'source_sha256': manifest['source_sha256'], 'code_fingerprint': manifest['code_fingerprint'],
                'seeds': manifest['config']['seeds'], 'shapes': shapes, 'rollouts': 96,
                'reset_panel': result['evaluation']['reset_seeds'], 'seconds': manifest['seconds'],
                'claim_status': 'technical smoke only; no efficacy inference'}
(OUT/'smoke_8seed_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
settings = {}
for agent in ('gfp', 'fql'):
    with (OUT/f'primary_sources/hyperparams/{agent}_params.csv').open(encoding='utf-8', newline='') as stream:
        settings[agent] = [r for r in csv.DictReader(stream) if r['benchmark'] == 'Minari' and r['env_name'].startswith('mujoco_')]
    assert len(settings[agent]) == 9
settings['commit'] = json.loads((OUT/'primary_sources/gfp_commit.json').read_text())['sha']
settings['source'] = 'GFP official repository Minari port; original FQL experiments are a separate protocol'
settings['evaluations'] = {'training_seeds': 8, 'episodes_per_seed': 100, 'checkpoint': 'last', 'is_final': True}
(OUT/'gfp_fql_minari_reference_configs.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
before = ast.parse((OUT/'talp_c11_v4_before_audit.py').read_text(encoding='utf-8-sig'))
after = ast.parse(source)
assert any(isinstance(n, ast.ClassDef) and n.name == 'C11Model' for n in after.body)
diff = difflib.unified_diff((OUT/'talp_c11_v4_before_audit.py').read_text(encoding='utf-8-sig').splitlines(True),
                            source.splitlines(True), fromfile='talp_c11_v4_before_audit.py', tofile='code/talp_c11_kaggle.py')
(OUT/'code_changes.patch').write_text(''.join(diff), encoding='utf-8')
with zipfile.ZipFile(ROOT/'archives/legacy_talp_before_pro_cleanup_20261005.zip') as archive:
    legacy_source = archive.read('code/talp10_kaggle.py')
legacy_tree = ast.parse(legacy_source.decode('utf-8-sig'))
legacy_cfg = next(n.value for n in legacy_tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'CFG' for t in n.targets))
reference_keys = {'seeds', 'eval_episodes', 'eval_seed0', 'eval_chunk', 'batch', 'hidden', 'depth',
                  'task_heads', 'world_members', 'steps', 'lr', 'world_lr', 'val_frac', 'fqe_gamma'}
legacy = {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(legacy_cfg.keys, legacy_cfg.values)
          if ast.literal_eval(k) in reference_keys}
legacy.update(member='code/talp10_kaggle.py', member_sha256=hashlib.sha256(legacy_source).hexdigest(),
              cosine_lr_present='math.cos(math.pi * it / st["task"])' in legacy_source.decode('utf-8-sig'))
(OUT/'talp10_legacy_reference.json').write_text(json.dumps(legacy, indent=2), encoding='utf-8')
print('eight-seed notebook smoke passed:', shapes, '96 technical rollouts')
print('official Minari baseline configurations exported: 9 GFP + 9 FQL')
