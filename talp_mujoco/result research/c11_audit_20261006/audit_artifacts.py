"""Read-only corpus/protocol audit and recomputation of historical C11 returns.

Run from workspace root with the TALP CPU launcher. No training or new rollout.
"""
from pathlib import Path
import ast
import csv
import hashlib
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'code'))
# Keep this historical audit tied to the source that produced its v5 smoke.
spec = importlib.util.spec_from_file_location('talp_c11_kaggle', OUT/'talp_c11_v5_audited_source.py')
c11 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = c11
spec.loader.exec_module(c11)
import summarize_talp_c11 as analysis
import numpy as np


def read_cfg(path):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'CFG' for t in n.targets))
    return {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(node.keys, node.values)
            if isinstance(v, (ast.Constant, ast.List, ast.Dict, ast.UnaryOp))}


def main():
    cfg = c11.settings({'profile': 'full'})
    cfg_before = read_cfg(OUT/'talp_c11_v4_before_audit.py')
    corpus = []
    for name in cfg['datasets']:
        folder = c11.directory(ROOT/'data_minari', name)
        metadata = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        spec = json.loads(metadata.get('eval_env_spec', metadata['env_spec']))
        records = c11.episode_records(folder)
        labels, split = c11.grouped_split(records, cfg['split_seed'], cfg['val_frac'], cfg['test_frac'])
        H = spec['max_episode_steps']
        assert metadata['dataset_id'] == c11.DATASETS[name]
        assert len(set(r['id'] for r in records)) == len(records)
        assert max(r['length'] for r in records) <= H
        early = sum(r['truncated'] and not r['terminated'] and r['length'] < H for r in records)
        assert early == 0
        collection = {r['seed'] for r in records if r['seed'] is not None}
        assert not collection.intersection(range(cfg['validation_seed0'], cfg['validation_seed0']+cfg['eval_episodes']))
        assert not collection.intersection(range(cfg['test_seed0'], cfg['test_seed0']+cfg['reserved_panel_size']))
        provenance = {'dataset_id': c11.DATASETS[name], 'data_sha256': c11.file_hash(folder/'main_data.hdf5'),
                      'metadata_sha256': c11.file_hash(folder/'metadata.json'), 'split_sha256': split['sha256']}
        row = {'dataset': name, 'env_id': spec['id'], 'horizon': H,
               'episodes': len(records), 'transitions': sum(r['length'] for r in records),
               'episodes_by_split': {s: int(np.sum(labels == s)) for s in c11.SPLITS},
               'transitions_by_split': split['transitions'],
               'genuine_terminations': sum(r['terminated'] for r in records),
               'early_truncations': early, 'metadata_requirements': metadata.get('requirements'),
               'additional_wrappers': spec.get('additional_wrappers', []), 'provenance': provenance}
        corpus.append(row)
        print(name, row['episodes'], row['transitions'], row['episodes_by_split'], flush=True)

    recomputed = analysis.analyze('c11_validation_20261006')
    previous = json.loads((ROOT/'logs/c11_analysis_20261006/c11_validation_20261006.json').read_text(encoding='utf-8'))
    assert recomputed == previous, 'Historical analysis changed'
    contrasts = []
    per_dataset = []
    for item in corpus:
        name = item['dataset']
        path = ROOT/'logs/c11_validation_20261006/duration'/(name+'.json')
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding='utf-8'))
        assert raw['data']['data_sha256'] == item['provenance']['data_sha256']
        assert raw['data']['metadata_sha256'] == item['provenance']['metadata_sha256']
        c11.validate_eval(raw['evaluation'], raw['config'], type('D', (), {'t_max': item['horizon']})())
        modes = raw['evaluation']['modes']
        scale = 100/(c11.REFS[name.split('-')[0]][1]-c11.REFS[name.split('-')[0]][0])
        per_dataset.append(analysis.pair(modes['guard_p10']['returns'], modes['task']['returns'], scale)['delta_by_seed'])
        for control in ('task', 'bc_ensemble', 'random_p10', 'proposal_p10', 'planq_p10'):
            contrasts.append({'dataset': name, 'contrast': 'duration/guard_p10 vs '+control,
                              **analysis.pair(modes['guard_p10']['returns'], modes[control]['returns'], scale),
                              'guard_edit_rate': float(np.asarray(modes['guard_p10']['edits']).sum()/np.asarray(modes['guard_p10']['lengths']).sum()),
                              'control_edit_rate': float(np.asarray(modes[control]['edits']).sum()/np.asarray(modes[control]['lengths']).sum())})
    seed_delta = np.array(per_dataset).mean(0)
    aggregate = {'weighting': 'equal four medium datasets, conditional on fixed tasks/reset panel',
                 'delta_by_seed': seed_delta.tolist(), 'mean': float(seed_delta.mean()),
                 'ci_seed': analysis.ci(seed_delta)}
    c11.atomic_json(OUT/'resolved_full_config.json', cfg)
    c11.atomic_json(OUT/'corpus_audit.json', {'datasets': corpus, 'total_episodes': sum(x['episodes'] for x in corpus),
                                           'total_transitions': sum(x['transitions'] for x in corpus)})
    c11.atomic_json(OUT/'historical_validation_recomputed.json', recomputed)
    c11.atomic_json(OUT/'duration_contrasts.json', {'contrasts': contrasts, 'aggregate_vs_task': aggregate,
                                                'historical_analysis_matches': True, 'claim_status': 'exploratory v4; not v5 efficacy'})
    with (OUT/'duration_contrasts.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    c11.atomic_json(OUT/'verification.json', {
        'audit_date_local': '2026-10-06', 'version': c11.VERSION, 'code_fingerprint': c11.code_fingerprint(),
        'source_before_sha256': c11.file_hash(OUT/'talp_c11_v4_before_audit.py'),
        'source_after_sha256': c11.file_hash(ROOT/'code/talp_c11_kaggle.py'),
        'full_training_seeds_before': cfg_before['seeds'], 'full_training_seeds_after': cfg['seeds'],
        'full_eval_episodes_before': cfg_before['eval_episodes'], 'full_eval_episodes_after': cfg['eval_episodes'],
        'nominal_optimizer_updates_per_seed_dataset': sum(cfg['steps'].values()),
        'expected_rollouts_full': len(cfg['datasets'])*len(cfg['seeds'])*cfg['eval_episodes']*len(cfg['modes']),
        'audit_script_runs_training_or_rollouts': False, 'historical_analysis_exact_match': True,
        'corpus_datasets_checked': len(corpus), 'packages': {p: c11.package_version(p) for p in ('torch','numpy','h5py','gymnasium','mujoco')},
        'gfp_commit': json.loads((OUT/'primary_sources/gfp_commit.json').read_text())['sha']})
    print('historical aggregate', aggregate, flush=True)


if __name__ == '__main__':
    main()
