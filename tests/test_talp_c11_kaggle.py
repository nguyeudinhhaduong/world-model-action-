"""Scientific identities and notebook/resume regressions for the standalone C11 runner."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
import pytest
import torch

import talp_c11_kaggle as c11


def input_corpus(root, name, content=b'example corpus'):
    folder = root/c11.DATASETS[name]/'data'
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'main_data.hdf5').write_bytes(content)
    (folder/'metadata.json').write_text(json.dumps({'dataset_id': c11.DATASETS[name]}), encoding='utf-8')
    return folder


def input_zip(path, name='hopper-medium', content=b'example corpus', prefix='wrapper/minari_mujoco10'):
    path.parent.mkdir(parents=True, exist_ok=True)
    base = prefix+'/'+c11.DATASETS[name]+'/data/'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(base+'main_data.hdf5', content)
        archive.writestr(base+'metadata.json', json.dumps({'dataset_id': c11.DATASETS[name]}))
        archive.writestr('../../outside.txt', 'must never be extracted')
        archive.writestr(prefix+'/unrequested/large.bin', b'unrequested')
    return path


def discovery_cfg(search, **kw):
    return cfg(datasets=['hopper-medium'], data_search=[str(search)], data_root=None, **kw)


def test_discovery_handles_nested_extracted_corpus(tmp_path):
    source = input_corpus(tmp_path/'input/dataset/extra-wrapper', 'hopper-medium')
    root = c11.discover_data(discovery_cfg(tmp_path/'input'), tmp_path/'out')
    assert (c11.directory(root, 'hopper-medium')/'main_data.hdf5').read_bytes() == (source/'main_data.hdf5').read_bytes()


def test_discovery_handles_zip_and_only_extracts_requested_files(tmp_path):
    archive = input_zip(tmp_path/'input/dataset/minari_mujoco10.zip')
    conf = discovery_cfg(tmp_path/'input')
    root = c11.discover_data(conf, tmp_path/'out')
    assert (c11.directory(root, 'hopper-medium')/'main_data.hdf5').read_bytes() == b'example corpus'
    assert not (tmp_path/'outside.txt').exists()
    assert not list((tmp_path/'out').rglob('large.bin'))
    assert len(list((tmp_path/'out/dataset_cache').rglob('main_data.hdf5'))) == 1
    assert archive.is_file()


def test_explicit_data_root_accepts_a_zip(tmp_path):
    archive = input_zip(tmp_path/'input/custom.zip')
    conf = cfg(datasets=['hopper-medium'], data_root=str(archive), data_search=[])
    root = c11.discover_data(conf, tmp_path/'out')
    assert (c11.directory(root, 'hopper-medium')/'metadata.json').is_file()


def test_discovery_accepts_metadata_id_when_directory_was_flattened(tmp_path):
    source = tmp_path/'input/my-data/hopper_medium'
    source.mkdir(parents=True)
    (source/'main_data.hdf5').write_bytes(b'flattened corpus')
    (source/'metadata.json').write_text(json.dumps({'dataset_id': c11.DATASETS['hopper-medium']}))
    root = c11.discover_data(discovery_cfg(tmp_path/'input'), tmp_path/'out')
    assert (c11.directory(root, 'hopper-medium')/'main_data.hdf5').read_bytes() == b'flattened corpus'


def test_missing_data_error_reports_inputs_and_all_missing_datasets(tmp_path):
    (tmp_path/'input/source-only').mkdir(parents=True)
    conf = cfg(datasets=['hopper-simple', 'hopper-medium'], data_root=None, data_search=[str(tmp_path/'input')])
    with pytest.raises(FileNotFoundError) as err:
        c11.discover_data(conf, tmp_path/'out')
    message = str(err.value)
    assert 'hopper-simple' in message and 'hopper-medium' in message
    assert 'source-only' in message and 'Add Input' in message and str(tmp_path/'input') in message


def test_discovery_does_not_silently_reduce_full_dataset_selection(tmp_path):
    input_corpus(tmp_path/'input/partial', 'hopper-medium')
    conf = cfg(datasets=['hopper-simple', 'hopper-medium'], data_root=None, data_search=[str(tmp_path/'input')])
    with pytest.raises(FileNotFoundError, match='hopper-simple'):
        c11.discover_data(conf, tmp_path/'out')
    assert conf['datasets'] == ['hopper-simple', 'hopper-medium']


def test_discovery_rejects_different_archives_with_same_dataset_id(tmp_path):
    input_zip(tmp_path/'input/first.zip', content=b'first')
    input_zip(tmp_path/'input/second.zip', content=b'second')
    with pytest.raises(ValueError, match='Ambiguous corpus'):
        c11.discover_data(discovery_cfg(tmp_path/'input'), tmp_path/'out')


def test_zip_cache_reuse_and_corruption_recovery(tmp_path):
    input_zip(tmp_path/'input/dataset.zip')
    conf = discovery_cfg(tmp_path/'input')
    root = c11.discover_data(conf, tmp_path/'out')
    cached = next((tmp_path/'out/dataset_cache').rglob('main_data.hdf5'))
    timestamp = cached.stat().st_mtime_ns
    c11.discover_data(conf, tmp_path/'out')
    assert cached.stat().st_mtime_ns == timestamp
    cached.write_bytes(b'corrupt corpus')
    root = c11.discover_data(conf, tmp_path/'out')
    assert (c11.directory(root, 'hopper-medium')/'main_data.hdf5').read_bytes() == b'example corpus'


def test_startup_data_error_is_recorded_in_manifest(tmp_path, monkeypatch):
    c11._LOG_FILE = None
    with pytest.raises(FileNotFoundError):
        c11.main({'profile': 'smoke', 'data_search': [str(tmp_path/'missing-input')],
                  'data_root': None, 'out_dir': str(tmp_path/'out')})
    manifest = json.loads((tmp_path/'out/manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'failed' and manifest['stage'] == 'data_discovery'
    assert (tmp_path/'out/startup_error.json').is_file()
    c11._LOG_FILE = None


def tiny_data():
    d = c11.Data()
    g = torch.Generator().manual_seed(442)
    d.name, d.obs_dim, d.act_dim, d.t_max, d.n = 'hopper-medium', 2, 1, 10, 12
    d.obs = torch.randn(12, 2, generator=g)
    d.nxt = d.obs+.02
    d.act = torch.randn(12, 1, generator=g).tanh()
    d.rew = torch.tensor([1., 2., 3., 4., 5., 6., 7., 8., 900., 800., -999., 1000.])
    d.rtg = torch.linspace(8., 1., 12)
    d.done = torch.tensor([0., 0., 0., 1., 0., 0., 0., 1., 0., 1., 0., 1.])
    d.tau = torch.tensor([10., 9., 8., 7., 4., 3., 2., 1., 2., 1., 2., 1.])
    d.truncated = torch.zeros(12, dtype=torch.bool)
    d.indices = {'train': np.arange(8), 'validation': np.arange(8, 10), 'test': np.arange(10, 12)}
    d.rs, d.vs = 2., 20.
    d.provenance = {'data_sha256': 'synthetic', 'split_sha256': 'separate'}
    return d


def cfg(**kw):
    base = c11.settings({'profile': 'smoke', 'critic_variant': 'mc_init', 'hidden': 8, 'batch': 4, 'world_members': 2, 'task_heads': 2,
                         'steps': {'task': 3, 'world': 3, 'value_mc': 3, 'value': 3, 'proposal': 3},
                         'checkpoint_every': 2, 'log_every': 100, 'out_dir': 'unused'})
    return c11.deep_merge(base, kw)


def test_full_protocol_has_eight_training_seeds_and_100_paired_resets():
    conf = c11.settings({'profile': 'full'})
    assert conf['seeds'] == list(range(501, 509))
    assert conf['eval_episodes'] == 100
    assert conf['reserved_panel_size'] >= conf['eval_episodes']
    assert conf['max_episodes'] is None


@pytest.mark.parametrize('variant', c11.VALID_VARIANTS)
def test_training_seed_is_invariant_to_companion_seeds(tmp_path, variant):
    D = tiny_data()
    single = cfg(seeds=[501], critic_variant=variant, grad_clip=.001)
    batched = cfg(seeds=[900, 501, 777], critic_variant=variant, grad_clip=.001)
    c11._RUN_START, c11._LOG_FILE = time.monotonic(), None
    models = []
    for label, conf in [('single', single), ('batched', batched)]:
        out = tmp_path/label
        out.mkdir()
        model, _ = c11.train_c11(D, conf, torch.device('cpu'), out, c11.run_signature(conf, D))
        models.append(model)
    for name in ('task', 'world', 'qta', 'qtarget', 'wvta'):
        left = getattr(models[0], name).state_dict()
        right = getattr(models[1], name).state_dict()
        for key, value in left.items():
            per_seed = value.shape[0]
            companion = right[key][per_seed:2*per_seed]
            torch.testing.assert_close(value, companion, rtol=2e-6, atol=2e-7,
                                       msg=f'{variant}/{name}/{key}: companion seed changed training')


def test_collection_overlap_checks_entire_reserved_test_block(tmp_path, monkeypatch):
    conf = cfg()
    records = [{'length': 10, 'truncated': True, 'terminated': False,
                'seed': conf['test_seed0']+conf['reserved_panel_size']-1}]
    folder = c11.directory(tmp_path, 'hopper-medium')
    folder.mkdir(parents=True)
    (folder/'metadata.json').write_text(json.dumps({'env_spec': json.dumps({'max_episode_steps': 10})}))
    monkeypatch.setattr(c11, 'episode_records', lambda _: records)
    monkeypatch.setattr(c11, 'grouped_split', lambda *_args: (np.array(['train']), {}))
    with pytest.raises(ValueError, match='overlaps offline collection'):
        c11.load_data('hopper-medium', conf, tmp_path, torch.device('cpu'))


@pytest.mark.parametrize('gamma', [1., .9])
def test_duration_includes_current_transition_and_exact_last_step(gamma):
    D = tiny_data()
    m = c11.C11Model(D, cfg(critic_variant='duration', value_gamma=gamma))
    idx = torch.tensor([[0, 1, 2], [0, 1, 2]])
    tau = torch.tensor([[0., 1., 5.], [0., 1., 5.]])
    duration, _ = m.components(D.obs[idx], D.act[idx], tau)
    torch.testing.assert_close(duration[:, :, 1], torch.ones(m.S, 2))
    assert torch.count_nonzero(duration[:, :, 0]) == 0
    assert torch.all(duration[:, :, 2] >= 1.)
    assert torch.all(duration[:, :, 2] <= m.duration_bound(tau[:, 2]).unsqueeze(1))


def test_single_seed_summary_does_not_report_zero_width_confidence():
    assert c11.boot_ci(np.array([3.])) == (None, None)


@pytest.mark.parametrize('variant', c11.VALID_VARIANTS)
@pytest.mark.parametrize('gamma', [1., .9])
def test_horizon_zero_and_train_only_mean(variant, gamma):
    D = tiny_data()
    m = c11.C11Model(D, cfg(critic_variant=variant, value_gamma=gamma))
    idx = torch.tensor([[0, 1], [0, 1]])
    q = m.q_members(D.obs[idx], D.act[idx], torch.zeros_like(D.tau[idx]))
    assert torch.count_nonzero(q) == 0
    assert float(m.reward_mean) == 9.  # TRAIN only; huge held-out rewards cannot enter the potential
    assert float(m.duration_bound(torch.tensor([1.]))[0]) == pytest.approx(1.)


@pytest.mark.parametrize('gamma', [1., .97])
def test_duration_decomposition_preserves_episodic_bellman_objective(gamma):
    mu, vs = 9., 20.
    r = torch.tensor([4., -3., 7., 5.])
    alive = torch.tensor([1., 0., 1., 0.])
    ln, un = torch.tensor([8., 5., 0., 0.]), torch.tensor([.1, -.2, 0., 0.])
    ly = 1+gamma*alive*ln
    uy = (r-mu)/vs+gamma*alive*un
    reconstructed = mu*ly/vs+uy
    original = r/vs+gamma*alive*(mu*ln/vs+un)
    torch.testing.assert_close(reconstructed, original)
    # Centered reward by itself would change the episodic return and favor different durations.
    assert not torch.allclose(uy, original)


def test_potential_critic_is_full_q_including_termination():
    D = tiny_data()
    m = c11.C11Model(D, cfg(critic_variant='potential'))
    for p in m.parameters():
        p.data.zero_()
    idx = torch.tensor([[3, 7], [3, 7]])  # genuine termination: no continuation
    q = m.q_members(D.obs[idx], D.act[idx], D.tau[idx])
    expected = m.reward_mean*D.tau[idx]/D.vs
    torch.testing.assert_close(q[:, 0], expected)
    expected_loss = (expected-D.rew[idx]*D.rs/D.vs).square().mean(1).sum()
    torch.testing.assert_close(c11.critic_loss(m, D, idx, 'value'), expected_loss)


def test_head0_anchor_and_shared_prefix_budget():
    D, conf = tiny_data(), cfg()
    m = c11.C11Model(D, conf)
    o = D.obs[:3].unsqueeze(0).expand(m.S, -1, -1)
    torch.testing.assert_close(m.base(o), m.heads(o)[:, 0])
    for mode in conf['modes']:
        action, changed = c11.select_action(m, mode, o, 0, torch.ones(3, dtype=torch.bool),
                                            torch.ones(3, dtype=torch.long), torch.zeros(m.S, 3, dtype=torch.long), conf)
        if mode.endswith('_p10'):
            assert not changed.any()
            torch.testing.assert_close(action, m.base(o))


@pytest.mark.parametrize('stop_after', [2, 7, 10, 13])
def test_partial_resume_matches_uninterrupted_parameters(tmp_path, monkeypatch, stop_after):
    D, conf, dev = tiny_data(), cfg(), torch.device('cpu')
    whole, partial = tmp_path/'whole', tmp_path/'partial'
    whole.mkdir(); partial.mkdir()
    c11._RUN_START = time.monotonic()
    c11._LOG_FILE = None
    signature = c11.run_signature(conf, D)
    full, _ = c11.train_c11(D, conf, dev, whole, signature)
    calls = 0
    def budget(_cfg):
        nonlocal calls
        calls += 1
        return calls <= stop_after
    monkeypatch.setattr(c11, 'time_remaining', budget)
    with pytest.raises(c11.BudgetStop):
        c11.train_c11(D, conf, dev, partial, signature)
    cp = torch.load(partial/(D.name+'.pt'), weights_only=False)
    if cp['phase'] == 'value' and cp['iteration'] == 1:
        # MC completed before FQE, then exactly one EMA update: target cannot remain near initialization.
        assert cp['report']['steps']['value_mc'] == 3
    monkeypatch.setattr(c11, 'time_remaining', lambda _: True)
    resumed, report = c11.train_c11(D, conf, dev, partial, signature)
    for key, value in full.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)
    assert report['steps'] == {'task': 3, 'world': 3, 'value_mc': 3, 'value': 3, 'proposal': 3}
    cp = torch.load(partial/(D.name+'.pt'), weights_only=False)
    cp['signature']['code'] = 'wrong'
    torch.save(cp, partial/(D.name+'.pt'))
    with pytest.raises(ValueError, match='mismatched checkpoint'):
        c11.train_c11(D, conf, dev, partial, signature)


def test_notebook_execution_without_file_or_local_imports(monkeypatch):
    path = Path(c11.__file__)
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imports += [alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names]
    assert not any((name or '').startswith(('talp', 'argparse')) for name in imports)
    assert not any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'sys' and n.attr == 'argv'
                   for n in ast.walk(tree))
    monkeypatch.setenv('TALP_C11_AUTORUN', '0')
    monkeypatch.setenv('TALP_C11_CFG', json.dumps({'profile': 'smoke', 'auto_install': False}))
    monkeypatch.setattr(sys, 'argv', ['ipykernel_launcher.py', '-f', 'kernel.json', '--nonsense'])
    namespace = {'__name__': '__main__', 'In': [source]}
    exec(compile(source, '<kaggle-cell>', 'exec'), namespace)
    assert '__file__' not in namespace
    assert namespace['source_text']() == source
    assert namespace['code_fingerprint']() == c11.code_fingerprint()


def test_unknown_keys_and_nested_overrides(monkeypatch):
    monkeypatch.setenv('TALP_C11_CFG', '{"profile":"pilot","steps":{"value_mc":17}}')
    actual = c11.settings({'steps': {'value': 19}})
    assert actual['steps']['value_mc'] == 17 and actual['steps']['value'] == 19
    with pytest.raises(ValueError, match='Unknown setting'):
        c11.settings({'batch_size': 12})
    with pytest.raises(ValueError, match='reserved test'):
        c11.settings({'validation_seed0': 2810000})
    with pytest.raises(ValueError, match='phase steps'):
        c11.settings({'steps': {'value': -1}})


def test_source_fingerprint_catches_decorated_selector_change(monkeypatch):
    before = c11.code_fingerprint()
    original = c11.select_action
    @torch.no_grad()
    def replacement(*args):
        return original(*args)
    replacement.__module__ = c11.__name__
    monkeypatch.setattr(c11, 'select_action', replacement)
    assert c11.code_fingerprint() != before


def test_code_fingerprint_stable_across_process_hash_seeds():
    source = str(Path(c11.__file__).resolve())
    program = "import importlib.util; s=importlib.util.spec_from_file_location('isolated_c11',"+repr(source)+"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.code_fingerprint())"
    fingerprints = []
    for seed in ('23', '59'):
        env = dict(os.environ, PYTHONHASHSEED=seed, TALP_C11_CFG='{"profile":"smoke","windows_no_wmi":true,"auto_install":false}')
        fingerprints.append(subprocess.check_output([sys.executable, '-X', 'utf8', '-c', program], env=env, text=True).strip())
    assert fingerprints == [c11.code_fingerprint()]*2


@pytest.mark.parametrize('variant', c11.VALID_VARIANTS)
def test_heldout_mutations_cannot_change_trained_parameters(tmp_path, variant):
    D, conf = tiny_data(), cfg(critic_variant=variant)
    other = copy.deepcopy(D)
    heldout = np.r_[D.indices['validation'], D.indices['test']]
    other.obs[heldout] = 1000.
    other.nxt[heldout] = -1000.
    other.rew[heldout] = -1e6
    other.rtg[heldout] = 1e8
    other.done[heldout] = 1.
    other.tau[heldout] = 1.
    a, b = tmp_path/'a', tmp_path/'b'
    a.mkdir(); b.mkdir()
    c11._RUN_START, c11._LOG_FILE = time.monotonic(), None
    signature = c11.run_signature(conf, D)
    first, _ = c11.train_c11(D, conf, torch.device('cpu'), a, signature)
    second, _ = c11.train_c11(other, conf, torch.device('cpu'), b, signature)
    for key, value in first.state_dict().items():
        torch.testing.assert_close(second.state_dict()[key], value, rtol=0, atol=0)


def test_main_clears_notebook_dtype_and_default_device(tmp_path, monkeypatch):
    def stop(*_args):
        raise RuntimeError('stop before data')
    monkeypatch.setattr(c11, 'discover_data', stop)
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.set_default_device('meta')
        with pytest.raises(RuntimeError, match='stop before data'):
            c11.main({'profile': 'smoke', 'out_dir': str(tmp_path), 'preflight': False})
        assert torch.get_default_dtype() == torch.float32
        assert torch.get_default_device().type == 'cpu'
        assert torch.empty(0).device.type == 'cpu'
    finally:
        torch.set_default_device('cpu')
        torch.set_default_dtype(original_dtype)
        c11._LOG_FILE = None
