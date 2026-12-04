"""Recompute paired C11 development statistics from raw returns, without reranking seeds."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = {'hopper': (-20.272305, 3234.3), 'walker2d': (1.629008, 4592.3),
       'halfcheetah': (-280.178953, 12135.), 'ant': (-325.6, 3879.7)}
OUT = ROOT/'experiments/logs/c11_analysis_20261006'


def ci(x):
    rng = np.random.default_rng(7102)
    boot = np.asarray(x)[rng.integers(0, len(x), (20000, len(x)))].mean(1)
    return np.quantile(boot, [.025, .975]).tolist()


def pair(a, b, scale):
    delta = ((np.asarray(a, float)-np.asarray(b, float))*scale).mean(1)
    return {'mean': float(delta.mean()), 'ci_seed': ci(delta), 'delta_by_seed': delta.tolist(),
            'seeds_improved': int(np.sum(delta > 0)), 'seeds': len(delta)}


def analyze(runname):
    base = ROOT/'experiments/logs'/runname
    results, rows, pairs = {}, [], []
    for variant in ('plain', 'mc_init', 'potential', 'duration', 'double_raw'):
        for path in sorted((base/variant).glob('*-medium.json')):
            data = json.loads(path.read_text(encoding='utf-8'))
            name = path.stem
            low, high = REF[name.split('-')[0]]
            scale = 100/(high-low)
            modes = data['evaluation']['modes']
            results[(variant, name)] = data
            for mode, values in modes.items():
                raw = np.asarray(values['returns'], float)
                normalized = (raw-low)*scale
                rows.append({'run': runname, 'variant': variant, 'dataset': name, 'mode': mode,
                             'raw_mean': float(raw.mean()), 'norm_mean': float(normalized.mean()),
                             'norm_sd_seed': float(normalized.mean(1).std(ddof=1)),
                             'raw_mean_by_seed': json.dumps(raw.mean(1).tolist()),
                             'edit_count': int(np.asarray(values['edits']).sum()),
                             'edit_rate': float(np.asarray(values['edits']).sum()/np.asarray(values['lengths']).sum()),
                             'termination_rate': float(np.asarray(values['terminated']).mean())})
                if mode != 'task':
                    pairs.append({'run': runname, 'variant': variant, 'dataset': name, 'contrast': mode+' vs task',
                                  **pair(values['returns'], modes['task']['returns'], scale)})
            if 'guard_p10' in modes and 'random_p10' in modes:
                difference = (np.asarray(modes['guard_p10']['edits'])-np.asarray(modes['random_p10']['edits']))
                pairs.append({'run': runname, 'variant': variant, 'dataset': name, 'contrast': 'guard_p10 vs random_p10',
                              **pair(modes['guard_p10']['returns'], modes['random_p10']['returns'], scale),
                              'edit_difference_by_seed_episode': difference.tolist(), 'exact_counts_match': bool(np.all(difference == 0))})
    for (variant, name), data in results.items():
        for control in ('plain', 'mc_init', 'double_raw'):
            if variant == control or (control, name) not in results:
                continue
            other = results[(control, name)]
            if data['evaluation']['reset_seeds'] != other['evaluation']['reset_seeds'] or data['config']['seeds'] != other['config']['seeds']:
                raise ValueError('Comparison panel/seed mismatch')
            if data['data'] != other['data']:
                raise ValueError('Comparison data mismatch')
            np.testing.assert_array_equal(data['evaluation']['modes']['task']['returns'], other['evaluation']['modes']['task']['returns'])
            low, high = REF[name.split('-')[0]]
            for mode in ('guard_p10', 'planq_p10', 'proposal_p10'):
                pairs.append({'run': runname, 'variant': variant, 'dataset': name,
                              'contrast': mode+' vs '+control+'/'+mode,
                              **pair(data['evaluation']['modes'][mode]['returns'], other['evaluation']['modes'][mode]['returns'], 100/(high-low))})
    sources = {variant: hashlib.sha256((base/variant/'sources/talp_c11_kaggle.py').read_bytes()).hexdigest()
               for variant in {v for v, _ in results}}
    return {'run': runname, 'rows': rows, 'pairs': pairs, 'source_sha256': sources,
            'source_same': len(set(sources.values())) <= 1,
            'uncertainty': 'exploratory bootstrap over 3 training seeds; conditional on fixed reset panel; no multiple-testing correction'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for runname in ('c11_critic_round1_20261006', 'c11_critic_round2_20261006', 'c11_validation_20261006'):
        result = analyze(runname)
        if not result['rows']:
            continue
        (OUT/(runname+'.json')).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        with (OUT/(runname+'.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result['rows'][0]))
            writer.writeheader(); writer.writerows(result['rows'])
        print(runname, 'source_same', result['source_same'])
        for row in result['rows']:
            if row['mode'] in ('task', 'guard_p10', 'planq_p10'):
                print(row['variant'], row['dataset'], row['mode'], round(row['norm_mean'], 3))


if __name__ == '__main__':
    main()
