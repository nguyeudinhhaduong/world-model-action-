"""Paired development statistics from C11 Kaggle JSON outputs.

Resample training-seed means, never episodes as independent training runs.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'user_outputs' / 'talp_c11_v6'
manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
seeds = manifest['config']['seeds']
episodes = manifest['config']['eval_episodes']
seed0 = manifest['config']['validation_seed0']
datasets = manifest['config']['datasets']
expected_shape = (len(seeds), episodes)
pairs = [('proposal_p10', 'task'), ('guard_p10', 'task'),
         ('proposal_p10', 'bc_ensemble'), ('guard_p10', 'bc_ensemble'),
         ('guard_p10', 'proposal_p10'), ('guard_p10', 'random_p10')]
output = {'source_notebook': 'duong125/fork-of-world-model',
          'dataset_type': 'development; comparisons selected after viewing log',
          'config': {'seeds': seeds, 'eval_episodes': episodes, 'validation_seed0': seed0},
          'manifest_sha256': hashlib.sha256((ROOT / 'manifest.json').read_bytes()).hexdigest(),
          'bootstrap': '20000 paired resamples of training-seed mean differences; fixed reset panel',
          'datasets': {}}
for name in datasets:
    path = ROOT / (name + '.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    cfg, ev = data['config'], data['evaluation']
    if cfg['seeds'] != seeds or cfg['eval_episodes'] != episodes:
        raise ValueError('Seed or episode configuration mismatch: ' + name)
    if ev['reset_seeds'] != list(range(seed0, seed0 + episodes)):
        raise ValueError('Reset panel mismatch: ' + name)
    mode_values = {}
    for mode, entry in ev['modes'].items():
        arrays = {key: np.asarray(entry[key], dtype=float)
                  for key in ('returns', 'edits', 'lengths', 'terminated')}
        if any(a.shape != expected_shape or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Bad shape/nonfinite values: ' + name + '/' + mode)
        mode_values[mode] = arrays
    out = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'modes': {}, 'pairs': {}}
    for mode, arrays in mode_values.items():
        out['modes'][mode] = {'return_mean': float(arrays['returns'].mean()),
                              'return_by_seed': arrays['returns'].mean(axis=1).tolist(),
                              'edits': int(arrays['edits'].sum()),
                              'edit_rate': float(arrays['edits'].sum() / arrays['lengths'].sum()),
                              'terminal_rate': float(arrays['terminated'].mean())}
    for left, right in pairs:
        difference = (mode_values[left]['returns'] - mode_values[right]['returns']).mean(axis=1)
        rng = np.random.default_rng(20261103)
        boot = difference[rng.integers(0, len(seeds), size=(20000, len(seeds)))].mean(axis=1)
        edits = mode_values[left]['edits'] - mode_values[right]['edits']
        out['pairs'][left + ' vs ' + right] = {
            'raw_delta_mean': float(difference.mean()),
            'raw_delta_ci95_seed': np.quantile(boot, [.025, .975]).tolist(),
            'raw_delta_by_seed': difference.tolist(),
            'seeds_improved': int((difference > 0).sum()),
            'exact_edit_counts_equal': bool((edits == 0).all())}
    output['datasets'][name] = out
(HERE / 'raw_seed_analysis.json').write_text(
    json.dumps(output, indent=2, allow_nan=False), encoding='utf-8', newline='\n'
)
for name, result in output['datasets'].items():
    print('\n' + name)
    for pair, row in result['pairs'].items():
        lo, hi = row['raw_delta_ci95_seed']
        print(f"{pair}: {row['raw_delta_mean']:+.1f} [{lo:+.1f}, {hi:+.1f}], "
              f"{row['seeds_improved']}/{len(seeds)} seeds")
