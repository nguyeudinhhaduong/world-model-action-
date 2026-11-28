"""Independently recompute paired C11 pilot statistics from downloaded raw arrays."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'output/talp_c11_calibration_pilot'
CHECKPOINTS = HERE.parent/'kaggle_run_c11_20261103/user_outputs/talp_c11_v6'
manifest = json.loads((OUTPUT/'manifest.json').read_text(encoding='utf-8'))
if manifest['status'] != 'complete' or manifest['device'] != 'cuda':
    raise ValueError('Pilot is not completed on CUDA')
seeds = list(range(501, 509))
rows = {}
for task in ('hopper-medium', 'hopper-expert'):
    path = OUTPUT/(task+'.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    cfg, sig, ev = data['config'], data['signature'], data['evaluation']
    if cfg['seeds'] != seeds or cfg['eval_episodes'] != 20:
        raise ValueError('Unexpected panel')
    if ev['reset_seeds'] != list(range(15_810_000, 15_810_020)):
        raise ValueError('Unexpected reset seeds')
    if hashlib.sha256((CHECKPOINTS/(task+'.pt')).read_bytes()).hexdigest() != sig['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    modes = ev['modes']
    arrays = {}
    for mode, data_mode in modes.items():
        arrays[mode] = {k: np.asarray(data_mode[k], dtype=float) for k in ('returns', 'edits', 'lengths', 'terminated', 'truncated')}
        if any(v.shape != (8, 20) or not np.isfinite(v).all() for v in arrays[mode].values()):
            raise ValueError('Invalid raw array: '+task+'/'+mode)
        if (arrays[mode]['edits'] > np.floor(.1*arrays[mode]['lengths']+1e-9)).any():
            raise ValueError('Edit budget exceeded')
    result = {'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'modes': {}, 'pairs': {}}
    for mode, d in arrays.items():
        result['modes'][mode] = {'mean_return': float(d['returns'].mean()),
            'return_by_seed': d['returns'].mean(1).tolist(),
            'edit_rate': float(d['edits'].sum()/d['lengths'].sum()),
            'edits': int(d['edits'].sum()), 'terminated_rate': float(d['terminated'].mean())}
    for baseline, recorded in data['calibrated_pairs'].items():
        diff = (arrays['calibrated_p10']['returns']-arrays[baseline]['returns']).mean(1)
        rng = np.random.default_rng(20261103)
        boot = diff[rng.integers(0, 8, (20000, 8))].mean(1)
        interval = np.quantile(boot, [.025, .975])
        np.testing.assert_allclose(diff, recorded['delta_by_seed'], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(interval, recorded['ci95_seed'], rtol=1e-10, atol=1e-10)
        result['pairs'][baseline] = {'mean': float(diff.mean()), 'ci95': interval.tolist(),
                                     'seeds_improved': int((diff > 0).sum()),
                                     'exact_edits_matched': bool(np.array_equal(arrays['calibrated_p10']['edits'], arrays[baseline]['edits']))}
    rows[task] = result
(HERE/'audit_results.json').write_text(
    json.dumps({'status': 'passed', 'datasets': rows}, indent=2), encoding='utf-8', newline='\n'
)
for name, result in rows.items():
    print('\n'+name)
    for mode, d in result['modes'].items():
        print(f"{mode}: return={d['mean_return']:.1f}, edit_rate={d['edit_rate']:.4f}, termination={d['terminated_rate']:.3f}")
    for mode, d in result['pairs'].items():
        print(f"  calibrated - {mode}: {d['mean']:+.1f} CI={np.round(d['ci95'], 1).tolist()} seeds={d['seeds_improved']}/8")
