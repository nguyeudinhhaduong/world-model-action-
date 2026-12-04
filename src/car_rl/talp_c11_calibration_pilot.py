# -*- coding: utf-8 -*-
"""Two-task exploratory C11 factual-TD advantage calibration pilot.

Uses a completed C11 notebook as an input; never trains on simulator rollouts.
See research/TALP_C11_CALIBRATION_PILOT_20261103.md for the locked protocol.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve()
ON_KAGGLE = Path('/kaggle/input').is_dir()
SMOKE = os.environ.get('TALP_CAL_SMOKE') == '1'
REPO = HERE.parents[2]
OUT = Path('/kaggle/working/talp_c11_calibration_pilot') if ON_KAGGLE else REPO/'experiments/logs/c11_calibration_smoke_20261103'
DATASETS = ('hopper-medium', 'hopper-expert') if not SMOKE else ('hopper-medium',)
MODES = ['task', 'bc_ensemble', 'proposal_p10', 'guard_p10',
         'modelgate_p10', 'randomhalf_p10', 'calibrated_p10']
RESET0 = 15_810_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def find_inputs():
    if ON_KAGGLE:
        options = [p for p in Path('/kaggle/input').rglob('talp_c11_source.py')
                   if (p.parent/'hopper-medium.pt').is_file() and (p.parent/'hopper-expert.pt').is_file()]
        roots = [p.parent.parent.parent.parent for p in Path('/kaggle/input').rglob('metadata.json')
                 if p.as_posix().endswith('/mujoco/hopper/medium-v0/data/metadata.json')]
        if len(options) != 1 or len(roots) != 1:
            raise RuntimeError(f'Expected one source/checkpoint directory and one corpus, got {options}, {roots}')
        # parent x5 from metadata: data, medium-v0, hopper, mujoco, corpus root.
        return options[0], roots[0].parent
    outputs = REPO/'experiments/runs/kaggle_run_c11_20261103/user_outputs/talp_c11_v6'
    return outputs/'talp_c11_source.py', REPO/'data_minari'


def group_folds(D):
    """Split validation by existing connected-episode groups, not by transition."""
    membership = {}
    for key, group in D.split['groups'].items():
        if group['split'] == 'validation':
            fold = 'holdout' if int(hashlib.sha256(('cal-fold:'+key).encode()).hexdigest()[:8], 16) % 4 == 0 else 'fit'
            for episode in group['episode_ids']:
                membership[episode] = fold
    parts = {'fit': [], 'holdout': []}
    offset = 0
    for record in D.records:
        length = record['length']
        fold = membership.get(record['id'])
        if fold:
            parts[fold].append((offset, offset+length))
        offset += length
    rng = c.np.random.default_rng(20261103)
    answer = {}
    for fold, spans in parts.items():
        if not spans:
            raise ValueError('Empty calibration episode-group fold: '+fold)
        indexes = c.np.concatenate([c.np.arange(start, end) for start, end in spans])
        cap = (128 if SMOKE else 8192) if fold == 'fit' else (64 if SMOKE else 2048)
        answer[fold] = rng.choice(indexes, min(cap, len(indexes)), replace=False)
    if c.np.intersect1d(answer['fit'], answer['holdout']).size:
        raise AssertionError('Fold overlap')
    return answer


def features(m, D, o, a, tau):
    base = m.base(o)
    paired = m.score_members(o, a, tau)-m.score_members(o, base, tau)
    model = paired.mean(1)/D.vs
    direct = m.q_ta(o, a, tau)-m.q_ta(o, base, tau)
    spread = paired.std(1, unbiased=False)/D.vs
    distance = (a-base).square().mean(-1).sqrt()
    return c.torch.stack((model, direct, spread, distance, distance*tau/m.t_max), -1)


def collect(m, D, indices, dev):
    xs, ys = [], []
    for start in range(0, len(indices), 512):
        selected = indices[start:start+512]
        idx = c.torch.as_tensor(c.np.tile(selected, (m.S, 1)), device=dev)
        o, a, tau = D.obs[idx], D.act[idx], D.tau[idx]
        x = features(m, D, o, a, tau)
        y = (D.rew[idx]*D.rs/D.vs + m.gamma*(1-D.done[idx]) *
             m.value(D.nxt[idx], (tau-1).clamp(min=0)) - m.q_ta(o, m.base(o), tau))
        xs.append(x)
        ys.append(y)
    return c.torch.cat(xs, dim=1), c.torch.cat(ys, dim=1)


def fit_calibrator(m, D, dev):
    folds = group_folds(D)
    with c.torch.no_grad():
        x, y = collect(m, D, folds['fit'], dev)
        h, hy = collect(m, D, folds['holdout'], dev)
        scale = x.square().mean(1).sqrt().clamp_min(1e-5)
        x = (x/scale[:, None, :]).clamp(-20, 20)
        h = (h/scale[:, None, :]).clamp(-20, 20)
        eye = c.torch.eye(x.shape[-1], device=dev).unsqueeze(0)
        beta = c.torch.linalg.solve(x.transpose(1, 2)@x/x.shape[1]+0.1*eye,
                                    (x.transpose(1, 2)@y.unsqueeze(-1)/x.shape[1])).squeeze(-1)
        pred = (h*beta[:, None, :]).sum(-1)
        if not c.torch.isfinite(beta).all() or not c.torch.isfinite(pred).all():
            raise FloatingPointError('Nonfinite calibration')
        stats = {'fit_transitions': len(folds['fit']), 'holdout_transitions': len(folds['holdout']),
                 'fold_unit': 'connected episode group', 'features': ['model_delta', 'critic_delta',
                 'member_spread', 'action_distance', 'distance_x_remaining_fraction'],
                 'ridge_lambda': 0.1, 'scale': scale.cpu().tolist(), 'beta': beta.cpu().tolist(),
                 'holdout_mse': (pred-hy).square().mean(1).cpu().tolist(),
                 'holdout_zero_mse': hy.square().mean(1).cpu().tolist(),
                 'holdout_model_mse': (h[..., 0]*scale[:, None, 0]-hy).square().mean(1).cpu().tolist(),
                 'holdout_sign_agreement': ((pred > 0) == (hy > 0)).float().mean(1).cpu().tolist(),
                 'estimand': 'factual one-step plus frozen BC critic tail; not true counterfactual'}
    return scale, beta, stats


def bind_selector(m, D, scale, beta):
    original = c.select_action
    def select(model, mode, o, t, sched, rchoice, edits, cfg):
        if mode not in ('modelgate_p10', 'randomhalf_p10', 'calibrated_p10'):
            return original(model, mode, o, t, sched, rchoice, edits, cfg)
        S, N, _ = o.shape
        base = model.base(o)
        budget = sched.unsqueeze(0).expand(S, N) & (edits < int(cfg['edit_budget']*(t+1)+1e-9))
        if not budget.any():
            return base, c.torch.zeros_like(budget)
        tau = c.torch.full((S, N), model.t_max-t, device=o.device)
        proposal = model.proposal(o, base, tau)
        if mode == 'randomhalf_p10':
            accept = (rchoice.unsqueeze(0).expand(S, N) <= 7)
        else:
            x = features(model, D, o, proposal, tau)
            if mode == 'modelgate_p10':
                accept = x[..., 0] > 0
            else:
                accept = ((x/scale[:, None, :]).clamp(-20, 20)*beta[:, None, :]).sum(-1) > 0
        change = budget & accept & ((proposal-base).abs().amax(-1) > 1e-7)
        return c.torch.where(change.unsqueeze(-1), proposal, base), change
    c.select_action = select


def summarize_pairs(result):
    modes = result['modes']
    out = {}
    for base in ('task', 'bc_ensemble', 'proposal_p10', 'guard_p10', 'modelgate_p10', 'randomhalf_p10'):
        delta = (c.np.asarray(modes['calibrated_p10']['returns'])-c.np.asarray(modes[base]['returns'])).mean(1)
        rng = c.np.random.default_rng(20261103)
        boot = delta[rng.integers(0, len(delta), (20000, len(delta)))].mean(1)
        out[base] = {'delta_raw': float(delta.mean()), 'ci95_seed': c.np.quantile(boot, [.025, .975]).tolist(),
                     'delta_by_seed': delta.tolist(), 'seeds_improved': int((delta > 0).sum())}
    return out


def main():
    global c
    OUT.mkdir(parents=True, exist_ok=True)
    source, data_root = find_inputs()
    expected_source = 'eb9beaa2a3679ffb4252e9bef6e196a0a5b2e60c2efb0ca845d14a8c818e67be'
    if sha(source) != expected_source:
        raise ValueError('Unexpected source snapshot; refusing mismatched notebook input')
    os.environ['TALP_C11_AUTORUN'] = '0'
    if not ON_KAGGLE:
        os.environ['TALP_C11_CFG'] = '{"windows_no_wmi":true,"auto_install":false}'
    spec = importlib.util.spec_from_file_location('frozen_c11_source', source)
    c = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = c
    spec.loader.exec_module(c)
    c.torch.set_num_threads(2)
    dev = c.torch.device('cuda' if c.torch.cuda.is_available() else 'cpu')
    if ON_KAGGLE and dev.type != 'cuda':
        raise RuntimeError('GPU requested but CUDA unavailable')
    manifest = {'status': 'running', 'datasets': {}, 'source_sha256': sha(source),
                'pilot_sha256': sha(HERE), 'device': str(dev), 'reset0': RESET0,
                'episodes': 1 if SMOKE else 20, 'modes': MODES,
                'claim': 'exploratory factual-TD calibration; not a safety guarantee'}
    c.atomic_json(OUT/'manifest.json', manifest)
    c._RUN_START = time.monotonic()
    c._LOG_FILE = str(OUT/'run.log')
    original_selector = c.select_action
    for name in DATASETS:
        try:
            cp_path = source.parent/(name+'.pt')
            cp = c.torch.load(cp_path, map_location=dev, weights_only=False)
            if cp.get('phase') != 'complete':
                raise ValueError('Checkpoint incomplete')
            cfg = cp['cfg'].copy()
            cfg.update({'validation_seed0': RESET0, 'eval_episodes': 1 if SMOKE else 20,
                        'eval_chunk': 1 if SMOKE else 10, 'time_budget_h': 2.5,
                        'out_dir': str(OUT), 'modes': MODES})
            D = c.load_data(name, cfg, data_root, dev)
            if D.provenance != cp['data_provenance']:
                raise ValueError('Checkpoint and corpus/split provenance differ')
            m = c.C11Model(D, cfg).to(dev)
            m.load_state_dict(cp['model'], strict=True)
            m.requires_grad_(False).eval()
            scale, beta, stats = fit_calibrator(m, D, dev)
            c.atomic_json(OUT/(name+'_calibration.json'), stats)
            print('CALIBRATION', name, json.dumps({'fit': stats['fit_transitions'],
                  'holdout': stats['holdout_transitions'], 'mse': stats['holdout_mse'],
                  'zero_mse': stats['holdout_zero_mse']}), flush=True)
            c.select_action = original_selector
            bind_selector(m, D, scale, beta)
            signature = {'source_sha256': sha(source), 'pilot_sha256': sha(HERE),
                         'checkpoint_sha256': sha(cp_path), 'data': D.provenance,
                         'seed0': RESET0, 'episodes': cfg['eval_episodes'], 'modes': MODES,
                         'calibration': stats}
            evaluation = c.evaluate_c11(m, D, cfg, dev, OUT, signature)
            pair = summarize_pairs(evaluation)
            c.atomic_json(OUT/(name+'.json'), {'signature': signature, 'config': cfg,
                          'evaluation': evaluation, 'calibrated_pairs': pair})
            manifest['datasets'][name] = {'status': 'complete', 'pairs': pair}
            print('RESULT', name, json.dumps(pair), flush=True)
            del m, D, cp
            if dev.type == 'cuda':
                c.torch.cuda.empty_cache()
        except Exception:
            manifest['datasets'][name] = {'status': 'error', 'traceback': traceback.format_exc()}
            manifest['status'] = 'failed'
            c.atomic_json(OUT/'manifest.json', manifest)
            raise
        finally:
            c.select_action = original_selector
        c.atomic_json(OUT/'manifest.json', manifest)
    manifest['status'] = 'complete'
    c.atomic_json(OUT/'manifest.json', manifest)
    print('COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    main()
