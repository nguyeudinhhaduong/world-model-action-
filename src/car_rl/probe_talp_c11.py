"""Locked-candidate scientific diagnostic; never supplies oracle labels to training."""
from __future__ import annotations
import copy
import importlib.util
import json
import os
from pathlib import Path
import time

os.environ['TALP_C11_CFG'] = '{"profile":"pilot","windows_no_wmi":true,"auto_install":false}'
BASE = Path(__file__).resolve().parents[1]
RUN = BASE/'logs/c11_critic_round1_20261006'
OUT = BASE/'logs/c11_locked_candidate_oracle_20261006'
SOURCE = RUN/'plain/sources/talp_c11_kaggle.py'
spec = importlib.util.spec_from_file_location('frozen_c11', SOURCE)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
np, torch, gym, mujoco = c.np, c.torch, c.gym, c.mujoco
torch.set_num_threads(2)


def snapshot(env):
    u = env.unwrapped
    wrappers = []
    w = env
    while w is not u:
        wrappers.append({key: copy.deepcopy(value) for key, value in vars(w).items()
                         if key in ('_elapsed_steps', '_has_reset', '_checked_reset', '_checked_step')})
        w = w.env
    return {'data': copy.copy(u.data), 'wrappers': wrappers, 'rng': copy.deepcopy(u.np_random.bit_generator.state)}


def restore(env, state):
    u = env.unwrapped
    u.data = copy.copy(state['data'])
    u.np_random.bit_generator.state = copy.deepcopy(state['rng'])
    w = env
    for values in state['wrappers']:
        for key, value in values.items():
            setattr(w, key, copy.deepcopy(value))
        w = w.env


def ranks(x):
    order = np.argsort(x, kind='stable')
    rank = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i+1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        rank[order[i:j]] = (i+j-1)/2
        i = j
    return rank


def correlation(x, y):
    x, y = ranks(np.asarray(x)), ranks(np.asarray(y))
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else None


@torch.no_grad()
def probe(name):
    cfg = c.settings(json.loads((RUN/'plain/config.json').read_text(encoding='utf-8')))
    D = c.load_data(name, cfg, Path(cfg['data_root']), torch.device('cpu'))
    models, hashes = {}, {}
    for variant in ('plain', 'mc_init', 'potential'):
        source = RUN/variant/'sources/talp_c11_kaggle.py'
        if c.file_hash(source) != c.file_hash(SOURCE):
            raise ValueError('Variants have different algorithm source')
        cp_path = RUN/variant/(name+'.pt')
        cp = torch.load(cp_path, weights_only=False)
        if cp['phase'] != 'complete' or cp['data_provenance'] != D.provenance:
            raise ValueError('Incomplete/mismatched checkpoint')
        if cp['cfg']['anchor'] != 'head0':
            raise ValueError('Oracle continuation must match trained FQE policy')
        m = c.C11Model(D, cp['cfg'])
        m.load_state_dict(cp['model']); m.requires_grad_(False).eval()
        models[variant] = m; hashes[variant] = c.file_hash(cp_path)
    m = models['plain']
    def env():
        return gym.make(D.spec['id'], max_episode_steps=D.t_max, **D.spec.get('kwargs', {}))
    refs, branches = [env() for _ in range(m.S)], [env() for _ in range(m.S*cfg['candidates'])]
    def normal(obs):
        return torch.tensor(np.asarray(obs), dtype=torch.float32).sub(torch.tensor(D.obs_mean)).div(torch.tensor(D.obs_std)).clamp(-20, 20)
    def physical(a):
        return (D.low+.5*(a.numpy()+1)*(D.high-D.low)).astype(np.float32)
    seed, t = 13_810_000, 20
    try:
        obs = np.stack([e.reset(seed=seed)[0] for e in refs])
        active = np.ones(m.S, bool)
        for step in range(t):
            actions = physical(m.base(normal(obs).view(m.S, 1, -1))[:, 0])
            for s in np.flatnonzero(active):
                ob, _, te, tr, _ = refs[s].step(actions[s]); obs[s] = ob
                active[s] = not (te or tr)
        states = [snapshot(e) for e in refs]
        o = normal(obs).view(m.S, 1, -1)
        tau = torch.full((m.S, 1), D.t_max-t)
        bank = m.candidates(o, m.base(o), tau)[:, 0]
        C = bank.shape[1]
        for s in range(m.S):
            for k in range(C):
                branches[s*C+k].reset(seed=seed)
                restore(branches[s*C+k], states[s])
        # Native MjData cache must be retained; mj_forward restoration changes Ant reward.
        for s in np.flatnonzero(active):
            action = physical(bank)[s, 0]
            a = branches[s*C].step(action)
            restore(branches[s*C], states[s]); b = branches[s*C].step(action)
            np.testing.assert_array_equal(a[0], b[0]); assert a[1:4] == b[1:4]
            restore(branches[s*C], states[s])
        observations = np.repeat(obs[:, None], C, axis=1)
        alive = np.repeat(active[:, None], C, axis=1)
        returns, lengths = np.zeros((m.S, C)), np.zeros((m.S, C), int)
        first_reward, first_done, first_next = np.zeros((m.S, C)), np.zeros((m.S, C)), np.zeros((m.S, C, m.d), np.float32)
        for step in range(t, D.t_max):
            if not alive.any():
                break
            action = bank if step == t else m.base(normal(observations))
            actions = physical(action)
            for s, k in zip(*np.nonzero(alive)):
                ob, r, te, tr, _ = branches[s*C+k].step(actions[s, k])
                observations[s, k] = ob
                returns[s, k] += (m.gamma**(step-t))*r; lengths[s, k] += 1
                if step == t:
                    first_reward[s, k], first_done[s, k], first_next[s, k] = r, int(te), normal(ob).numpy()
                if te or tr:
                    alive[s, k] = False
        true_delta = returns-returns[:, :1]
        oc = o.expand(m.S, C, m.d)
        tc = tau.expand(m.S, C)
        rows = []
        for variant, model in models.items():
            qm = model.q_members(oc, bank, tc)*D.vs
            score = model.score_members(oc, bank, tc)
            gate = (score-score[..., :1]).mean(1)-cfg['kappa']*(score-score[..., :1]).std(1, unbiased=False)
            direct = qm.mean(1)-qm.mean(1)[:, :1]
            pred = score.mean(1)-score.mean(1)[:, :1]
            real = first_reward+model.gamma*(1-first_done)*model.value(torch.tensor(first_next), tc-1).numpy()*D.vs
            real_delta = real-real[:, :1]
            for s in np.flatnonzero(active):
                selected = {}
                for selector, values in (('direct_q', direct[s].numpy()), ('guard', gate[s].numpy())):
                    k = int(np.argmax(values)); k = k if values[k] > 0 else 0
                    selected[selector] = {'candidate': k, 'true_advantage': float(true_delta[s, k]),
                                          'false_positive': bool(k > 0 and true_delta[s, k] <= 0),
                                          'rho': correlation(values[1:], true_delta[s, 1:])}
                rows.append({'dataset': name, 'variant': variant, 'training_seed': cfg['seeds'][s], 'reset_seed': seed, 't': t,
                             'actual_returns': returns[s].tolist(), 'true_advantages': true_delta[s].tolist(),
                             'actual_lengths': lengths[s].tolist(), 'direct_q_advantages': direct[s].tolist(),
                             'guard_advantages': gate[s].tolist(), 'model_advantages': pred[s].tolist(),
                             'real_transition_learned_tail_advantages': real_delta[s].tolist(), 'selectors': selected,
                             'world_rank_rmse_raw': float(np.sqrt(np.mean((pred[s].numpy()[1:]-real_delta[s, 1:])**2))),
                             'tail_rank_rmse_raw': float(np.sqrt(np.mean((real_delta[s, 1:]-true_delta[s, 1:])**2)))})
        return {'rows': rows, 'checkpoint_sha256': hashes, 'data_provenance': D.provenance,
                'restoration_repeat': 'bitwise passed', 'candidate_bank': 'plain, locked across critics'}
    finally:
        for e in refs+branches:
            e.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c.atomic_json(OUT/'protocol.json', {'source_sha256': c.file_hash(SOURCE), 'probe_source_sha256': c.file_hash(Path(__file__)),
                                      'reset_seed': 13810000, 't': 20, 'oracle_labels_used_for_training': False})
    for name in ('hopper-medium', 'walker2d-medium', 'halfcheetah-medium', 'ant-medium'):
        started = time.monotonic()
        result = probe(name)
        c.atomic_json(OUT/(name+'.json'), result)
        for variant in ('plain', 'mc_init', 'potential'):
            rows = [r for r in result['rows'] if r['variant'] == variant]
            print(name, variant, 'guard_true_advantage', np.mean([r['selectors']['guard']['true_advantage'] for r in rows]),
                  'tail_error', np.mean([r['tail_rank_rmse_raw'] for r in rows]), flush=True)
        print(f'{name} finished {time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
