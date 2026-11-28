# -*- coding: utf-8 -*-
"""TALP-C11 standalone: dán toàn bộ vào một cell Kaggle hoặc chạy file này.

Chỉ cần corpus Minari; không cần talp10_core/pro/protocol.py hay source khác.
Không đọc sys.argv/argparse, kể cả `-f kernel.json` do notebook truyền vào.
Sửa CFG/PROFILES ngay dưới đây hoặc đặt TALP_C11_CFG là JSON override.
PyTorch, NumPy, h5py, Gymnasium và MuJoCo là thư viện runtime cần thiết.
Default duration: Q=mu*L+U; cả hai target giữ đúng return gốc và frozen task.
mc_init là control: MC chỉ khởi tạo, final target luôn task-FQE finite horizon.
Kết quả smoke/pilot là exploratory, không tự chứng nhận SOTA/novelty/safety.
"""
from __future__ import annotations

import copy
from collections import defaultdict
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import time
import traceback
import types
import zipfile

VERSION = "talp-c11-standalone-20261006-v6-data-discovery"
ON_KAGGLE = Path("/kaggle/working").is_dir()

# Toàn bộ setting người dùng nằm ở đây. Full = job GPU thực; pilot/smoke cho CPU.
CFG = {
    "profile": "full" if ON_KAGGLE else "smoke", "job": "train",
    "datasets": ["hopper-simple", "hopper-medium", "hopper-expert", "walker2d-simple",
                 "walker2d-medium", "walker2d-expert", "halfcheetah-simple", "halfcheetah-medium",
                 "halfcheetah-expert", "ant-medium"],
    "seeds": [501, 502, 503, 504, 505, 506, 507, 508],
    "split_seed": 20261005, "val_frac": .05, "test_frac": .05, "max_episodes": None,
    "batch": 1024, "hidden": 256, "depth": 3, "task_heads": 3, "world_members": 4,
    "lr": 3e-4, "world_lr": 1e-3, "target_rate": .005, "grad_clip": 10.,
    "steps": {"task": 150000, "world": 60000, "value_mc": 20000, "value": 40000, "proposal": 30000},
    "log_every": 10000, "checkpoint_every": 10000, "validation_transitions": 4096,
    "critic_variant": "duration", "anchor": "head0", "value_mode": "task_fqe",
    "value_gamma": 1., "termination_loss": "balanced_corrected", "proposal_time": True,
    "wv_radius": .3, "cand_radius": .15, "candidates": 16, "kappa": .5,
    "p_edit": .1, "edit_budget": .1, "gate_margin": 0.,
    "modes": ["task", "bc_ensemble", "random_p10", "proposal_p10", "planq_p10", "guard_p10"],
    "eval_episodes": 100, "eval_chunk": 10, "validation_seed0": 12_810_000,
    "test_seed0": 2_810_000, "reserved_panel_size": 100,
    "device": "auto", "threads": 2, "time_budget_h": 11.3, "preflight": True,
    "auto_install": ON_KAGGLE, "requirements": {"gymnasium": "1.2.3", "mujoco": "3.2.3", "h5py": "3.15.1"},
    "windows_no_wmi": sys.platform == "win32",
    "data_root": None,
    "data_search": ["/kaggle/input", "/kaggle/working/minari_mujoco10", "/kaggle/working/minari_mujoco10.zip",
                    "data_minari", "../data_minari", "talp_mujoco/data_minari", "minari_mujoco10", "minari_mujoco10.zip"],
    "auto_extract_zip": True,
    "resume_search": ["/kaggle/input"], "warmstart_dir": None,
    "out_dir": "/kaggle/working/talp_c11_v6" if ON_KAGGLE else "talp_c11_v6_out",
    "sampler_salt_offset": 0,
    "save_checkpoints": True,
}
PROFILES = {
    "full": {},
    "pilot": {"datasets": ["hopper-medium", "walker2d-medium", "halfcheetah-medium", "ant-medium"],
              "seeds": [501, 502, 503], "max_episodes": 128, "batch": 128, "hidden": 64, "depth": 2,
              "steps": {"task": 20000, "world": 8000, "value_mc": 2000, "value": 4000, "proposal": 1500},
              "log_every": 1000, "checkpoint_every": 2000, "eval_episodes": 6, "eval_chunk": 6,
              "time_budget_h": 1.5, "preflight": False},
    "smoke": {"datasets": ["hopper-medium"], "seeds": [501, 502], "max_episodes": 16,
              "batch": 8, "hidden": 16, "depth": 1,
              "steps": {"task": 4, "world": 4, "value_mc": 4, "value": 4, "proposal": 4},
              "log_every": 4, "checkpoint_every": 4, "eval_episodes": 2, "eval_chunk": 2,
              "time_budget_h": .2, "preflight": False},
}
VALID_VARIANTS = ("plain", "mc_init", "potential", "duration", "double_raw")
VALID_MODES = ("bc1", "task", "bc_ensemble", "random_p10", "proposal_p10", "planq_p10", "guard_p10")
_LOG_FILE = None
_RUN_START = None


def deep_merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if key not in result:
            raise ValueError(f"Unknown setting: {key}")
        if isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def settings(overrides=None):
    supplied = json.loads(os.environ.get("TALP_C11_CFG", "{}"))
    if not isinstance(supplied, dict) or (overrides is not None and not isinstance(overrides, dict)):
        raise ValueError("Overrides must be JSON objects")
    explicit = overrides or {}
    profile = explicit.get("profile", supplied.get("profile", CFG["profile"]))
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}")
    cfg = deep_merge(deep_merge(deep_merge(CFG, PROFILES[profile]), supplied), explicit)
    cfg["profile"] = profile
    if type(cfg['auto_extract_zip']) is not bool:
        raise ValueError('auto_extract_zip must be boolean')
    if cfg["critic_variant"] not in VALID_VARIANTS or cfg["anchor"] not in ("head0", "ensemble"):
        raise ValueError("Invalid critic variant/anchor")
    if cfg["job"] not in ("train", "foundation", "evaluate") or cfg["value_mode"] != "task_fqe":
        raise ValueError("Only task-policy FQE and declared jobs are supported")
    if not cfg["datasets"] or len(cfg["datasets"]) != len(set(cfg["datasets"])):
        raise ValueError("Require nonempty distinct datasets")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]) or any(type(s) is not int or s < 0 for s in cfg["seeds"]):
        raise ValueError("Require distinct training seeds")
    for key in ("batch", "hidden", "depth", "task_heads", "eval_episodes", "eval_chunk", "threads", "log_every", "checkpoint_every"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Require positive integer {key}")
    if type(cfg["world_members"]) is not int or cfg["world_members"] < 2 or type(cfg["candidates"]) is not int or cfg["candidates"] < 6:
        raise ValueError("Require >=2 world members and >=6 candidates")
    if cfg["max_episodes"] is not None and (type(cfg["max_episodes"]) is not int or cfg["max_episodes"] < 3):
        raise ValueError("Invalid episode cap")
    if not 0 < cfg["value_gamma"] <= 1 or not 0 < cfg["target_rate"] <= 1:
        raise ValueError("Invalid gamma/target rate")
    if not 0 < cfg["val_frac"] < 1 or not 0 < cfg["test_frac"] < 1 or cfg["val_frac"]+cfg["test_frac"] >= 1:
        raise ValueError("Invalid offline split fractions")
    if not 0 <= cfg["p_edit"] <= 1 or not 0 <= cfg["edit_budget"] <= 1:
        raise ValueError("Invalid edit budget")
    if cfg["termination_loss"] not in ("balanced_corrected", "unweighted"):
        raise ValueError("Invalid termination loss")
    if not cfg["modes"] or "task" not in cfg["modes"] or not set(cfg["modes"]) <= set(VALID_MODES) or len(set(cfg["modes"])) != len(cfg["modes"]):
        raise ValueError("Require distinct valid modes and task baseline")
    if set(cfg["steps"]) != {"task", "world", "value_mc", "value", "proposal"} or any(type(x) is not int or x < 0 for x in cfg["steps"].values()):
        raise ValueError("Invalid phase steps")
    if cfg["job"] == "train" and cfg["steps"]["value"] <= 0:
        raise ValueError("Final critic requires positive task-FQE updates")
    if any(cfg[k] < 0 for k in ("wv_radius", "cand_radius", "kappa", "gate_margin", "grad_clip")) or cfg["lr"] <= 0 or cfg["world_lr"] <= 0 or cfg["time_budget_h"] <= 0:
        raise ValueError("Invalid rates/radii/time budget")
    if any(not math.isfinite(float(cfg[k])) for k in ("lr", "world_lr", "value_gamma", "target_rate", "wv_radius", "cand_radius", "kappa", "gate_margin", "grad_clip", "time_budget_h")):
        raise ValueError("Nonfinite settings")
    for key in ('validation_seed0', 'test_seed0', 'reserved_panel_size', 'sampler_salt_offset', 'split_seed', 'validation_transitions'):
        if type(cfg[key]) is not int or cfg[key] < (1 if key in ('reserved_panel_size', 'validation_transitions') else 0):
            raise ValueError(f'Invalid integer {key}')
    dev = set(range(cfg["validation_seed0"], cfg["validation_seed0"]+cfg["eval_episodes"]))
    test = set(range(cfg["test_seed0"], cfg["test_seed0"]+cfg["reserved_panel_size"]))
    if dev & test:
        raise ValueError("Validation overlaps reserved test panel")
    return cfg


def log(message):
    elapsed = 0. if _RUN_START is None else time.monotonic()-_RUN_START
    line = f"[C11 {elapsed:.1f}s] {message}"
    print(line, flush=True)
    if _LOG_FILE:
        with Path(_LOG_FILE).open("a", encoding="utf-8") as stream:
            stream.write(line+"\n")


def install_dependencies(cfg):
    needed = []
    for pkg, required in cfg["requirements"].items():
        try:
            if required and package_version(pkg) != required:
                needed.append(f"{pkg}=={required}")
        except PackageNotFoundError:
            needed.append(f"{pkg}=={required}" if required else pkg)
    if needed and cfg["auto_install"]:
        # Giữ torch CUDA do Kaggle cung cấp; tuyệt đối không pip thay bằng torch CPU.
        log(f"Installing {needed}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)
    elif needed:
        raise RuntimeError(f"Missing/incompatible runtime libraries {needed}; install or enable auto_install")


def prepare_runtime(cfg):
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(cfg["threads"])
    if cfg["windows_no_wmi"] and sys.platform == "win32":
        def unavailable(*_args):
            raise OSError("Process-local WMI fallback requested by TALP-C11")
        platform._wmi_query = unavailable
    install_dependencies(cfg)


# Runtime trước imports để flags thread/WMI có hiệu lực khi dán notebook.
_IMPORT_CFG = settings()
prepare_runtime(_IMPORT_CFG)
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import h5py
import gymnasium as gym
import mujoco

# INLINE_PRO_V22_BEGIN: core/protocol/model functions được đóng gói trong file này.

INLINE_ORIGINS = {'talp10_core.py': 'a5f74ec61dfca83e068b5ae27ff2ce31fc5cdc3901dc90f1421bd5b872a30b49', 'talp10_protocol.py': '0a66bc2ab5bfb20e13e3007085cfaa7ebffb5cad4f801b72c4ad6d679b22b9d3', 'talp10_pro.py': '4d48feb4d6d010ab1ace51965cd8eadbaecf5d31198fd4a917abf807bb42dcfe'}
FIELDS = ('observations', 'actions', 'rewards', 'terminations', 'truncations')
SPLITS = ('train', 'validation', 'test')

DATASETS = {'hopper-simple': 'mujoco/hopper/simple-v0', 'hopper-medium': 'mujoco/hopper/medium-v0', 'hopper-expert': 'mujoco/hopper/expert-v0', 'walker2d-simple': 'mujoco/walker2d/simple-v0', 'walker2d-medium': 'mujoco/walker2d/medium-v0', 'walker2d-expert': 'mujoco/walker2d/expert-v0', 'halfcheetah-simple': 'mujoco/halfcheetah/simple-v0', 'halfcheetah-medium': 'mujoco/halfcheetah/medium-v0', 'halfcheetah-expert': 'mujoco/halfcheetah/expert-v0', 'ant-medium': 'mujoco/ant/medium-v0'}

REFS = {'hopper': (-20.272305, 3234.3), 'walker2d': (1.629008, 4592.3), 'halfcheetah': (-280.178953, 12135.0), 'ant': (-325.6, 3879.7)}

class Data:
    pass

class Sampler:
    """Mỗi seed một Generator riêng: minibatch của seed s không phụ thuộc seed khác."""

    def __init__(self, idx_lists: list[np.ndarray], seeds: list[int], dev: torch.device, salt: int) -> None:
        L = max((len(x) for x in idx_lists))
        pad = np.zeros((len(idx_lists), L), np.int64)
        for s, x in enumerate(idx_lists):
            pad[s, :len(x)] = x
        self.pad = torch.as_tensor(pad, device=dev)
        self.lens = [len(x) for x in idx_lists]
        self.gens = [torch.Generator(device=dev).manual_seed(int(sd) * 7919 + salt) for sd in seeds]
        self.dev = dev

    def __call__(self, n: int) -> torch.Tensor:
        rows = [self.pad[s, torch.randint(0, self.lens[s], (n,), generator=g, device=self.dev)] for s, g in enumerate(self.gens)]
        return torch.stack(rows)

class BLinear(nn.Module):
    """G lớp Linear độc lập chạy bằng một baddbmm. Khởi tạo riêng theo seed từng nhóm."""

    def __init__(self, G: int, i: int, o: int, gseeds: list[int], salt: int, scale: float=1.0) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(i)
        w, b = (torch.empty(G, i, o), torch.empty(G, 1, o))
        for g in range(G):
            gen = torch.Generator().manual_seed(int(gseeds[g]) * 100003 + salt)
            w[g] = (torch.rand(i, o, generator=gen) * 2 - 1) * bound * scale
            b[g] = (torch.rand(1, o, generator=gen) * 2 - 1) * bound * scale
        self.w, self.b = (nn.Parameter(w), nn.Parameter(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.b, x, self.w)

class BMLP(nn.Module):

    def __init__(self, G: int, i: int, o: int, hidden: int, depth: int, gseeds: list[int], salt: int, tanh_out: bool=False, out_scale: float=1.0) -> None:
        super().__init__()
        dims = [i] + [hidden] * depth
        self.layers = nn.ModuleList((BLinear(G, dims[k], dims[k + 1], gseeds, salt * 97 + k) for k in range(depth)))
        self.out = BLinear(G, hidden, o, gseeds, salt * 97 + 50, out_scale)
        self.tanh_out = tanh_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.silu(F.layer_norm(layer(x), (layer.w.shape[-1],)))
        x = self.out(x)
        return torch.tanh(x) if self.tanh_out else x

def grouped(x: torch.Tensor, per: int) -> torch.Tensor:
    """[S,M,f] -> [S*per,M,f] (nhóm g = s*per + p nhận input của seed s)."""
    S, M, f = x.shape
    return x.unsqueeze(1).expand(S, per, M, f).reshape(S * per, M, f)

def gather_seed(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [S,N,f] theo seed, idx [S,M] -> [S,M,f]."""
    return x[torch.arange(x.shape[0], device=x.device)[:, None], idx]

def boot_ci(x: np.ndarray, n: int=5000, seed: int=0) -> tuple[float | None, float | None]:
    if len(x) < 2:
        return (None, None)  # One training seed cannot estimate between-seed uncertainty.
    rng = np.random.default_rng(seed)
    mm = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return (float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5)))

def iqm(x: np.ndarray) -> float:
    x = np.sort(x)
    k = int(np.floor(len(x) * 0.25))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float(x.mean())

def array_hash(x: np.ndarray) -> str:
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(x.shape).encode())
    h.update(x.tobytes())
    return h.hexdigest()

def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def episode_records(data_dir: Path, keep_arrays: bool=False) -> list[dict]:
    records = []
    with h5py.File(data_dir / 'main_data.hdf5', 'r') as f:
        keys = sorted(f, key=lambda k: int(f[k].attrs['id']))
        for key in keys:
            g = f[key]
            a = {k: np.asarray(g[k]) for k in FIELDS}
            n = len(a['actions'])
            if n == 0 or len(a['observations']) != n + 1:
                raise ValueError(f'{data_dir}/{key}: invalid T+1 observations or empty episode')
            if any((len(a[k]) != n for k in FIELDS[2:])):
                raise ValueError(f'{data_dir}/{key}: transition lengths disagree')
            if any((not np.isfinite(a[k]).all() for k in FIELDS[:3])):
                raise ValueError(f'{data_dir}/{key}: nonfinite observations/actions/rewards')
            end = a['terminations'] | a['truncations']
            if end[:-1].any() or not end[-1]:
                raise ValueError(f'{data_dir}/{key}: invalid episode boundary')
            hashes = {k: array_hash(a[k]) for k in FIELDS}
            content = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            rec = {'id': int(g.attrs['id']), 'seed': int(g.attrs['seed']) if 'seed' in g.attrs else None, 'length': n, 'content_sha256': content, 'initial_sha256': array_hash(a['observations'][0]), 'return': float(a['rewards'].sum()), 'terminated': bool(a['terminations'][-1]), 'truncated': bool(a['truncations'][-1])}
            if keep_arrays:
                rec['arrays'] = a
            records.append(rec)
    return records

def grouped_split(records: list[dict], split_seed: int=20261005, val_frac: float=0.05, test_frac: float=0.05) -> tuple[np.ndarray, dict]:
    """Union duplicate trajectories, reset seeds and exact initial observations.

    Hash buckets are independent of model seed and of the dataset's episode count.
    The same initial observation across quality levels gets the same bucket when
    its reset-seed component is identical. Cross-dataset counts are audited below.
    """
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and (val_frac + test_frac < 1)):
        raise ValueError('Require positive validation/test fractions with sum < 1')
    parent = list(range(len(records)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, rec in enumerate(records):
        tokens = ['content:' + rec['content_sha256'], 'initial:' + rec['initial_sha256']]
        if rec['seed'] is not None:
            tokens.append('reset:' + str(rec['seed']))
        for token in tokens:
            if token in seen:
                parent[root(i)] = root(seen[token])
            else:
                seen[token] = i
    components = defaultdict(list)
    for i in range(len(records)):
        components[root(i)].append(i)
    labels = np.empty(len(records), dtype='U10')
    groups = {}
    for members in components.values():
        identity = min((records[i]['initial_sha256'] for i in members))
        h = hashlib.sha256(f'{split_seed}:{identity}'.encode()).hexdigest()
        u = int(h[:16], 16) / 2 ** 64
        label = 'test' if u < test_frac else 'validation' if u < test_frac + val_frac else 'train'
        for i in members:
            labels[i] = label
        groups[identity] = {'split': label, 'episode_ids': [records[i]['id'] for i in members]}
    if set(labels) != set(SPLITS):
        raise ValueError('At least one split is empty; use more independent episodes or another declared split_seed')
    manifest = {'split_seed': split_seed, 'val_frac': val_frac, 'test_frac': test_frac, 'unit': 'connected groups of trajectory/initial-state/reset-seed identity', 'episodes': {s: [r['id'] for r, label in zip(records, labels) if label == s] for s in SPLITS}, 'transitions': {s: sum((r['length'] for r, label in zip(records, labels) if label == s)) for s in SPLITS}, 'groups': groups}
    manifest['sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return (labels, manifest)

def fit_preprocessing(obs: np.ndarray, rewards: np.ndarray, rtg: np.ndarray, train: np.ndarray) -> dict:
    if not len(train):
        raise ValueError('Empty train set')

    def moments(array):
        count = 0
        mean = np.zeros(array.shape[1:], dtype=np.float64)
        m2 = np.zeros_like(mean)
        for start in range(0, len(train), 4096):
            block = np.asarray(array[train[start:start + 4096]], dtype=np.float64)
            block_mean = block.mean(0)
            block_m2 = ((block - block_mean) ** 2).sum(0)
            delta = block_mean - mean
            total = count + len(block)
            m2 += block_m2 + delta ** 2 * count * len(block) / total
            mean += delta * len(block) / total
            count = total
        return (mean, np.sqrt(np.maximum(m2 / count, 0.0)))
    mean, std = moments(obs)
    _, reward_std = moments(rewards)
    _, rtg_std = moments(rtg)
    return {'obs_mean': mean.astype(np.float32), 'obs_std': np.maximum(std, 0.0001).astype(np.float32), 'reward_scale': float(max(1.0, reward_std)), 'rtg_scale': float(max(1.0, rtg_std)), 'fit_split': 'train', 'fit_transitions': len(train)}

def stable_hash(x: dict) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()

def directory(root: Path, name: str) -> Path:
    return root / DATASETS[name] / 'data'

def load_data(name: str, cfg: dict, root: Path, dev: torch.device) -> Data:
    folder = directory(root, name)
    records = episode_records(folder)
    labels, manifest = grouped_split(records, cfg['split_seed'], cfg['val_frac'], cfg['test_frac'])
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    spec = json.loads(metadata['eval_env_spec'] if 'eval_env_spec' in metadata else metadata['env_spec'])
    t_max = int(spec['max_episode_steps'])
    if any((r['length'] > t_max for r in records)):
        raise ValueError('Episode longer than declared finite horizon')
    if any((r['truncated'] and (not r['terminated']) and (r['length'] < t_max) for r in records)):
        raise ValueError('Early truncation: explicitly define partial-episode targets before training')
    collection_seeds = {r['seed'] for r in records if r['seed'] is not None}
    for key, size in (('validation_seed0', cfg['eval_episodes']), ('test_seed0', cfg['reserved_panel_size'])):
        if collection_seeds & set(range(cfg[key], cfg[key] + size)):
            raise ValueError('Evaluation reset seed overlaps offline collection')
    cap = cfg['max_episodes']
    if cap is not None and len(records) > cap:
        nv, nt = (max(1, round(cap * cfg['val_frac'])), max(1, round(cap * cfg['test_frac'])))
        quotas = {'train': cap - nv - nt, 'validation': nv, 'test': nt}
        selected_ids = set()
        for label, quota in quotas.items():
            groups = [(key, g['episode_ids']) for key, g in manifest['groups'].items() if g['split'] == label]
            groups.sort(key=lambda g: hashlib.sha256(f"subset:{cfg['split_seed']}:{g[0]}".encode()).hexdigest())
            kept = 0
            for _, ids in groups:
                if kept + len(ids) <= quota:
                    selected_ids.update(ids)
                    kept += len(ids)
            if kept == 0:
                raise ValueError('Episode cap is too small for complete groups in every split')
        selected = [i for i, r in enumerate(records) if r['id'] in selected_ids]
        records, labels = ([records[i] for i in selected], labels[selected])
        manifest = {'parent_split_sha256': manifest['sha256'], 'split_seed': cfg['split_seed'], 'max_episodes': cap, 'selection': 'reward-independent hash; complete groups within original split', 'episodes': {s: [r['id'] for r, l in zip(records, labels) if l == s] for s in quotas}, 'transitions': {s: sum((r['length'] for r, l in zip(records, labels) if l == s)) for s in quotas}}
        manifest['sha256'] = stable_hash(manifest)
    n = sum((r['length'] for r in records))
    with h5py.File(folder / 'main_data.hdf5', 'r') as h5:
        first = h5[f"episode_{records[0]['id']}"]
        obs = np.empty((n, first['observations'].shape[1]), np.float32)
        nxt = np.empty_like(obs)
        actions = np.empty((n, first['actions'].shape[1]), np.float32)
        rewards, rtg, tau = (np.empty(n, np.float32) for _ in range(3))
        done = np.empty(n, np.float32)
        truncated = np.empty(n, bool)
        offset = 0
        for r in records:
            ep = h5[f"episode_{r['id']}"]
            length = r['length']
            sl = slice(offset, offset + length)
            observations = np.asarray(ep['observations'], np.float32)
            obs[sl], nxt[sl] = (observations[:-1], observations[1:])
            actions[sl] = ep['actions'][:]
            reward = np.asarray(ep['rewards'], np.float64)
            rewards[sl] = reward
            total = 0.0
            for t in range(length - 1, -1, -1):
                total = float(reward[t]) + cfg['value_gamma'] * total
                rtg[offset + t] = total
            tau[sl] = t_max - np.arange(length, dtype=np.float32)
            done[sl], truncated[sl] = (ep['terminations'][:], ep['truncations'][:])
            offset += length
    transition_labels = np.concatenate([np.full(r['length'], label) for r, label in zip(records, labels)])
    indices = {s: np.flatnonzero(transition_labels == s) for s in ('train', 'validation', 'test')}
    norm = fit_preprocessing(obs, rewards, rtg, indices['train'])
    space = json.loads(metadata['action_space'])
    low, high = (np.asarray(space['low'], np.float32), np.asarray(space['high'], np.float32))
    if not np.all(high > low) or np.any(actions < low - 1e-05) or np.any(actions > high + 1e-05):
        raise ValueError('Invalid action bounds/data')
    D = Data()
    D.name, D.dsid, D.spec, D.t_max = (name, DATASETS[name], spec, t_max)
    D.n, D.obs_dim, D.act_dim = (len(actions), obs.shape[1], actions.shape[1])
    D.obs_mean, D.obs_std = (norm['obs_mean'], norm['obs_std'])
    D.rs, D.vs, D.low, D.high = (norm['reward_scale'], norm['rtg_scale'], low, high)
    f = lambda x: torch.as_tensor(x, device=dev)
    for array in (obs, nxt):
        for start in range(0, n, 4096):
            block = array[start:start + 4096]
            block -= D.obs_mean
            block /= D.obs_std
            np.clip(block, -20, 20, out=block)
    D.obs, D.nxt = (f(obs), f(nxt))
    D.act = f((2 * (actions - low) / (high - low) - 1).clip(-1, 1))
    D.rew, D.rtg = (f(rewards / D.rs), f(rtg / D.vs))
    D.done, D.truncated, D.tau = (f(done), f(truncated), f(tau))
    D.indices, D.split, D.records = (indices, manifest, records)
    D.ref = REFS[name.split('-')[0]]
    D.provenance = {'dataset_id': D.dsid, 'data_sha256': file_hash(folder / 'main_data.hdf5'), 'metadata_sha256': file_hash(folder / 'metadata.json'), 'split_sha256': manifest['sha256']}
    return D

class TALPPro(nn.Module):

    def __init__(self, D: Data, cfg: dict):
        super().__init__()
        seeds = cfg['seeds']
        S, K, E, d, a = (len(seeds), cfg['task_heads'], cfg['world_members'], D.obs_dim, D.act_dim)
        self.S, self.K, self.E, self.d, self.a = (S, K, E, d, a)
        gs = lambda per: [sd * 64 + p for sd in seeds for p in range(per)]

        def net(per, i, o, salt, **kw):
            return BMLP(S * per, i, o, cfg['hidden'], cfg['depth'], gs(per), salt, **kw)
        self.task = net(K, d, a, 1, tanh_out=True)
        self.world = net(E, d + a, d + 2, 2)
        self.qta = net(2, d + a + 2, 1, 4)
        self.qtarget = copy.deepcopy(self.qta).requires_grad_(False)
        self.vta = net(2, d + 2, 1, 3) if cfg['value_mode'] == 'behavior_mc' else None
        self.wvta = net(1, d + 2 if cfg['proposal_time'] else d, a, 7, out_scale=0.1)
        self.R, self.kappa, self.t_max, self.rs, self.vs = (cfg['wv_radius'], cfg['kappa'], float(D.t_max), D.rs, D.vs)
        self.gamma, self.value_mode, self.proposal_time = (cfg['value_gamma'], cfg['value_mode'], cfg['proposal_time'])
        rate = float(D.done[D.indices['train']].mean())
        weight = min(200.0, (1 - rate) / max(rate, 1e-06)) if cfg['termination_loss'] == 'balanced_corrected' else 1.0
        self.register_buffer('termination_weight', torch.tensor(max(weight, 1e-06)))
        noise = torch.stack([torch.randn(cfg['candidates'] - 5, a, generator=torch.Generator().manual_seed(sd * 31 + 13)) for sd in seeds])
        self.register_buffer('noise', noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-08) * cfg['cand_radius'] * math.sqrt(a))
        self.register_buffer('betas', torch.tensor([0.25, 0.5, 0.75, 1.0]))

    def heads(self, o):
        S, M, _ = o.shape
        return self.task(grouped(o, self.K)).view(S, self.K, M, self.a)

    def tau_feat(self, tau):
        tau = tau.clamp(min=0)
        return torch.stack((tau / self.t_max, torch.log1p(tau) / math.log1p(self.t_max)), -1)

    def q_members(self, o, a, tau, target=False):
        S, M, _ = o.shape
        net = self.qtarget if target else self.qta
        q = net(grouped(torch.cat((o, a, self.tau_feat(tau)), -1), 2)).view(S, 2, M)
        return q * (tau > 0).unsqueeze(1)

    def q_ta(self, o, a, tau):
        return self.q_members(o, a, tau).mean(1)

    def value(self, o, tau):
        if self.value_mode == 'task_fqe':
            return self.q_ta(o, self.heads(o).mean(1), tau)
        S, M, _ = o.shape
        return self.vta(grouped(torch.cat((o, self.tau_feat(tau)), -1), 2)).view(S, 2, M).mean(1) * (tau > 0)

    def world_out(self, o, a):
        S, M, _ = o.shape
        out = self.world(grouped(torch.cat((o, a), -1), self.E)).view(S, self.E, M, self.d + 2)
        return ((o.unsqueeze(1) + out[..., :self.d]).clamp(-20, 20), out[..., self.d], out[..., self.d + 1] - self.termination_weight.log())

    def score_members(self, o, a, tau):
        S, M, _ = o.shape
        nx, r, lg = self.world_out(o, a)
        tn = (tau - 1).clamp(min=0).unsqueeze(1).expand(S, self.E, M)
        v = self.value(nx.reshape(S, self.E * M, self.d), tn.reshape(S, self.E * M)).view(S, self.E, M)
        return r * self.rs + self.gamma * (1 - torch.sigmoid(lg)) * v * self.vs

    def J(self, o, a, tau):
        j = self.score_members(o, a, tau)
        return j.mean(1) - self.kappa * j.std(1, unbiased=False)

    def proposal(self, o, base, tau):
        x = torch.cat((o, self.tau_feat(tau)), -1) if self.proposal_time else o
        return (base + self.R * torch.tanh(self.wvta(x))).clamp(-1, 1)

    def candidates(self, o, task, tau):
        wv = self.proposal(o, task, tau)
        path = task.unsqueeze(2) + self.betas.view(1, 1, -1, 1) * (wv - task).unsqueeze(2)
        rnd = (task.unsqueeze(2) + self.noise.unsqueeze(1)).clamp(-1, 1)
        return torch.cat((task.unsqueeze(2), path, rnd), 2)

def paired_gate(j: torch.Tensor, kappa: float, margin: float) -> tuple[torch.Tensor, torch.Tensor]:
    """j [S,E,N,C]; shared member error cancels before dispersion penalty."""
    delta = j - j[..., :1]
    proxy = delta.mean(1) - kappa * delta.std(1, unbiased=False) - margin
    proxy = proxy.clone()
    proxy[..., 0] = 0.0
    gain, k = proxy.max(-1)
    return (torch.where(gain > 0, k, torch.zeros_like(k)), gain)

def summarize(res: dict, ref: tuple) -> dict:
    out = {}
    for mode, v in res.items():
        R = np.asarray(v['returns'])
        norm = 100 * (R - ref[0]) / (ref[1] - ref[0])
        seedmean = norm.mean(1)
        row = {'norm_mean': float(seedmean.mean()), 'norm_sd_seed': float(seedmean.std(ddof=1)) if len(seedmean) > 1 else None, 'norm_ci_seed': boot_ci(seedmean), 'norm_iqm_seed': iqm(seedmean), 'terminal_rate': float(np.mean(v['terminated'])), 'edit_rate': float(np.asarray(v['edits']).sum() / np.asarray(v['lengths']).sum())}
        if mode != 'task':
            base = np.asarray(res['task']['returns'])
            delta = 100 * (R - base) / (ref[1] - ref[0])
            ds = delta.mean(1)
            row.update(paired_delta_norm=float(ds.mean()), paired_delta_ci_seed=boot_ci(ds), paired_delta_seed=ds.tolist(), seeds_improved=int((ds > 0).sum()), paired_episode_delta_p05=float(np.quantile(delta, 0.05)))
        out[mode] = row
    return out

# INLINE_PRO_V22_END


class C11Model(TALPPro):
    """Frozen-policy critic controls; every variant reconstructs the original return."""

    def __init__(self, D, cfg):
        super().__init__(D, cfg)
        self.variant, self.anchor = cfg['critic_variant'], cfg['anchor']
        mu = float(D.rew[D.indices['train']].mean()) * D.rs
        self.register_buffer('reward_mean', torch.tensor(mu))
        if self.variant in ('duration', 'double_raw'):
            seeds = [sd * 64 + p for sd in cfg['seeds'] for p in range(2)]
            self.qta = BMLP(self.S * 2, self.d+self.a+2, 2, cfg['hidden'], cfg['depth'], seeds, 4)
            self.qtarget = copy.deepcopy(self.qta).requires_grad_(False)

    def base(self, o):
        h = self.heads(o)
        return h[:, 0] if self.anchor == 'head0' else h.mean(1)

    def duration_bound(self, tau):
        tau = tau.clamp(min=0)
        if self.gamma == 1.:
            return tau
        return -torch.expm1(tau * math.log(self.gamma)) / (1-self.gamma)

    def components(self, o, a, tau, target=False):
        S, N, _ = o.shape
        net = self.qtarget if target else self.qta
        z = net(grouped(torch.cat((o, a, self.tau_feat(tau)), -1), 2)).view(S, 2, N, -1)
        mask = (tau > 0).unsqueeze(1)
        if self.variant == 'duration':
            bound = self.duration_bound(tau).unsqueeze(1)
            # A live state includes this transition: L>=1, with L(s,a,1)=1 exactly.
            L = (1 + (bound-1).clamp(min=0) * z[..., 0].sigmoid()) * mask
            U = z[..., 1] * mask  # centered return, normalized by TRAIN return scale
            return L, U
        if self.variant == 'double_raw':
            return z[..., 0] * mask, z[..., 1] * mask
        U = z[..., 0] * mask
        phi = self.reward_mean * self.duration_bound(tau).unsqueeze(1) / self.vs if self.variant == 'potential' else 0.
        return U + phi, U

    def q_members(self, o, a, tau, target=False):
        x, y = self.components(o, a, tau, target)
        if self.variant == 'duration':
            return self.reward_mean * x / self.vs + y
        if self.variant == 'double_raw':
            return (x+y)/2
        return x

    def value(self, o, tau):
        return self.q_ta(o, self.base(o), tau)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def source_text():
    """Also works in a pasted notebook cell with no __file__."""
    p = globals().get('__file__')
    if p and Path(p).is_file():
        text = Path(p).read_text(encoding='utf-8-sig')
        if VERSION in text and 'class C11Model' in text:
            return text
    for text in reversed(globals().get('In', globals().get('_ih', []))):
        if isinstance(text, str) and VERSION in text and 'class C11Model' in text:
            return text
    return None


def code_fingerprint():
    # Content-independent filename/line numbers: script and notebook execute same code.
    def constant(value):
        if isinstance(value, types.CodeType):
            return encode(value)
        if isinstance(value, frozenset):
            return {'frozenset': sorted((constant(c) for c in value), key=lambda c: json.dumps(c, sort_keys=True))}
        if isinstance(value, tuple):
            return {'tuple': [constant(c) for c in value]}
        if isinstance(value, bytes):
            return {'bytes': value.hex()}
        return {'type': type(value).__name__, 'repr': repr(value)}
    def encode(code):
        constants = [constant(c) for c in code.co_consts]
        return [code.co_code.hex(), constants, code.co_names, code.co_varnames,
                code.co_argcount, code.co_kwonlyargcount, code.co_flags]
    functions = {k: encode(inspect.unwrap(v).__code__) for k, v in globals().items()
                 if isinstance(v, types.FunctionType) and v.__module__ == __name__}
    classes = {k: {n: encode(v.__code__) for n, v in cls.__dict__.items() if isinstance(v, types.FunctionType)}
               for k, cls in globals().items() if isinstance(cls, type) and cls.__module__ == __name__}
    return stable_hash({'functions': functions, 'classes': classes, 'origins': INLINE_ORIGINS,
                        'datasets': DATASETS, 'refs': REFS, 'fields': FIELDS, 'splits': SPLITS,
                        'variants': VALID_VARIANTS, 'modes': VALID_MODES, 'version': VERSION})


def run_signature(cfg, D):
    operational = {'out_dir', 'data_root', 'data_search', 'auto_extract_zip', 'resume_search', 'warmstart_dir',
                   'auto_install', 'windows_no_wmi', 'threads', 'device', 'time_budget_h',
                   'log_every', 'checkpoint_every', 'save_checkpoints', 'preflight'}
    alg = {k: v for k, v in cfg.items() if k not in operational}
    packages = {k: package_version(k) for k in ('torch', 'numpy', 'h5py', 'gymnasium', 'mujoco')}
    foundation = None
    if cfg['warmstart_dir']:
        path = Path(cfg['warmstart_dir'])/(D.name+'.pt')
        foundation = file_hash(path) if path.is_file() else 'missing'
    evaluation_checkpoint = None
    if cfg['job'] == 'evaluate':
        path = Path(cfg['out_dir']).expanduser().resolve()/(D.name+'.pt')
        evaluation_checkpoint = file_hash(path) if path.is_file() else 'missing'
    return {'code': code_fingerprint(), 'config': alg, 'data': D.provenance, 'foundation_sha256': foundation,
            'evaluation_checkpoint_sha256': evaluation_checkpoint,
            'sampler_device_type': D.obs.device.type,
            'packages': packages, 'preprocessing_fit': 'train'}


def time_remaining(cfg):
    return _RUN_START is None or time.monotonic()-_RUN_START < cfg['time_budget_h']*3600


class BudgetStop(Exception):
    pass


def warmstart_foundation(m, D, cfg, dev):
    if not cfg['warmstart_dir']:
        return None
    path = Path(cfg['warmstart_dir']) / (D.name+'.pt')
    if not path.is_file():
        raise FileNotFoundError(f'Foundation checkpoint missing: {path}')
    cp = torch.load(path, map_location=dev, weights_only=False)
    old = cp.get('cfg', cp.get('config', {}))
    for key in ('seeds', 'hidden', 'depth', 'task_heads', 'world_members'):
        if old.get(key) != cfg[key]:
            raise ValueError(f'Foundation architecture/seed mismatch: {key}')
    old_prov = cp.get('data_provenance', cp.get('provenance'))
    if old_prov is None and isinstance(cp.get('signature'), dict):
        old_prov = cp['signature'].get('data')
    # Original PRO pilot stores preprocessing and split under data; see fallback below.
    if old_prov is None and isinstance(cp.get('data'), dict):
        old_prov = cp['data'].get('provenance', cp['data'])
    if old_prov != D.provenance:
        raise ValueError(f'Foundation dataset/split hash mismatch: {path}')
    state = cp.get('model', cp.get('state_dict'))
    if not isinstance(state, dict):
        raise ValueError('Foundation has no model state')
    for name in ('task', 'world'):
        subset = {k[len(name)+1:]: v for k, v in state.items() if k.startswith(name+'.')}
        getattr(m, name).load_state_dict(subset, strict=True)
    if 'termination_weight' in state and not torch.equal(state['termination_weight'].to(dev), m.termination_weight):
        raise ValueError('Foundation termination correction mismatch')
    return {'path': str(path.resolve()), 'sha256': file_hash(path),
            'source_cfg': old, 'transfer': ['task', 'world'], 'critic_reset': True}


def critic_loss(m, D, idx, phase):
    o, a, tau = D.obs[idx], D.act[idx], D.tau[idx]
    x, u = m.components(o, a, tau)
    if phase == 'value_mc':
        return seed_mse(m.q_members(o, a, tau), D.rtg[idx].unsqueeze(1).expand_as(x), m.S)
    with torch.no_grad():
        tn = (tau-1).clamp(min=0)
        an = m.base(D.nxt[idx])
        alive = 1-D.done[idx]
        if m.variant == 'duration':
            ln, un = m.components(D.nxt[idx], an, tn, target=True)
            ly = 1 + m.gamma*alive*ln.mean(1)
            uy = (D.rew[idx]*D.rs-m.reward_mean)/D.vs + m.gamma*alive*un.mean(1)
        else:
            qn = m.q_members(D.nxt[idx], an, tn, target=True).mean(1)
            y = D.rew[idx]*(D.rs/D.vs) + m.gamma*alive*qn
    if m.variant == 'duration':
        return seed_mse(x/m.t_max, ly.unsqueeze(1).expand_as(x)/m.t_max, m.S) + seed_mse(u, uy.unsqueeze(1).expand_as(u), m.S)
    if m.variant == 'double_raw':
        return seed_mse(x, y.unsqueeze(1).expand_as(x), m.S) + seed_mse(u, y.unsqueeze(1).expand_as(u), m.S)
    return seed_mse(x, y.unsqueeze(1).expand_as(x), m.S)


def seed_mse(prediction, target, seeds):
    """Mean within each training seed, then sum: gradients do not scale with S."""
    return (prediction-target).square().reshape(seeds, -1).mean(1).sum()


@torch.no_grad()
def clip_seed_grad_norm_(params, seeds, max_norm):
    """Clip each training seed separately, retaining coupling only within its heads."""
    params = [p for p in params if p.grad is not None]
    squared = torch.stack([p.grad.reshape(seeds, -1).square().sum(1) for p in params]).sum(0)
    norms = squared.sqrt()
    if not torch.isfinite(norms).all():
        raise FloatingPointError('Nonfinite gradient norm')
    scale = (max_norm/(norms+1e-6)).clamp(max=1.)
    for p in params:
        # Grouped BLinear weights/biases have consecutive groups for each seed.
        p.grad.reshape(seeds, -1).mul_(scale.unsqueeze(1))
    return norms


@torch.no_grad()
def diagnostics(m, D, cfg, dev):
    rng = np.random.default_rng(cfg['split_seed']+99)
    ii = rng.choice(D.indices['validation'], min(cfg['validation_transitions'], len(D.indices['validation'])), replace=False)
    idx = torch.as_tensor(np.tile(ii, (m.S, 1)), device=dev)
    o, a, tau = D.obs[idx], D.act[idx], D.tau[idx]
    h = m.heads(o)
    nx, r, lg = m.world_out(o, a)
    prob = lg.sigmoid().mean(1)
    q = m.q_ta(o, a, tau)
    y = D.rew[idx]*(D.rs/D.vs) + m.gamma*(1-D.done[idx])*m.q_ta(D.nxt[idx], m.base(D.nxt[idx]), tau-1)
    positive = D.done[idx] > .5
    def conditional(mask):
        return [float(prob[s][mask[s]].mean()) if mask[s].any() else None for s in range(m.S)]
    base = m.base(o)
    cand = m.proposal(o, base, tau)
    delta = m.score_members(o, cand, tau)-m.score_members(o, base, tau)
    return {'head0_action_rmse': (h[:, 0]-a).square().mean((1, 2)).sqrt().tolist(),
            'ensemble_action_rmse': (h.mean(1)-a).square().mean((1, 2)).sqrt().tolist(),
            'world_next_rmse': (nx.mean(1)-D.nxt[idx]).square().mean((1, 2)).sqrt().tolist(),
            'world_reward_rmse_raw': ((r.mean(1)-D.rew[idx]).square().mean(1).sqrt()*D.rs).tolist(),
            'termination_brier': (prob-D.done[idx]).square().mean(1).tolist(),
            'termination_brier_constant': ((D.done[idx]-float(D.done[D.indices['train']].mean())).square().mean(1)).tolist(),
            'termination_positive_count': positive.sum(1).tolist(),
            'termination_prob_positive': conditional(positive), 'termination_prob_negative': conditional(~positive),
            'fqe_bellman_rmse_raw': ((q-y).square().mean(1).sqrt()*D.vs).tolist(),
            'q_logged_action_raw_mean': (q.mean(1)*D.vs).tolist(),
            'behavior_return_raw_mean': (D.rtg[idx].mean(1)*D.vs).tolist(),
            'proposal_predicted_delta_mean': delta.mean((1, 2)).tolist(),
            'proposal_delta_std_members': delta.std(1, unbiased=False).mean(1).tolist(),
            'reward_mean_train': float(m.reward_mean), 'reward_scale_train': D.rs, 'return_scale_train': D.vs,
            'offline_split': 'validation', 'behavior_return_is_not_task_value': True}


def train_c11(D, cfg, dev, out, signature):
    out = Path(out)
    path = out/(D.name+'.pt')
    m = C11Model(D, cfg).to(dev)
    phases = [('task', cfg['steps']['task']), ('world', cfg['steps']['world'])]
    if cfg['job'] != 'foundation':
        if m.variant == 'mc_init':
            phases += [('value_mc', cfg['steps']['value_mc']), ('value', cfg['steps']['value'])]
        else:
            phases += [('value', cfg['steps']['value']+cfg['steps']['value_mc'])]
        phases += [('proposal', cfg['steps']['proposal'])]
    report = {'steps': {}, 'seconds': {}, 'validation': {}, 'critic_variant': m.variant,
              'anchor': m.anchor, 'preprocessing_fit_split': 'train', 'value_target': 'frozen_task_fqe',
              'train_transitions_per_seed': [len(D.indices['train'])]*m.S}
    resume = None
    candidates = [path]
    for root in cfg['resume_search']:
        if Path(root).is_dir():
            candidates += sorted(Path(root).rglob(D.name+'.pt'))
    for candidate in candidates:
        if candidate.is_file():
            cp = torch.load(candidate, map_location=dev, weights_only=False)
            if cp.get('signature') == signature:
                resume = cp
                m.load_state_dict(cp['model'], strict=True)
                report = cp['report']
                log(f'{D.name} resume {candidate}: {cp["phase"]} update {cp["iteration"]}')
                break
            if candidate == path:
                raise ValueError(f'Refusing mismatched checkpoint at {path}; choose a new output directory')
    if resume is None:
        report['warmstart'] = warmstart_foundation(m, D, cfg, dev)
    elif resume['phase'] == 'complete':
        m.requires_grad_(False).eval()
        return m, report
    start_phase = next((i for i, (p, _) in enumerate(phases) if resume and p == resume['phase']), 0)
    samplers = {'task': (m.K, 1), 'world': (m.E, 2), 'value_mc': (1, 5), 'value': (1, 3), 'proposal': (1, 6)}
    for pi, (phase, total) in enumerate(phases):
        if pi < start_phase:
            continue
        m.requires_grad_(False)
        net = {'task': m.task, 'world': m.world, 'value_mc': m.qta, 'value': m.qta, 'proposal': m.wvta}[phase]
        net.requires_grad_(True)
        params = list(net.parameters())
        opt = torch.optim.Adam(params, lr=cfg['world_lr'] if phase == 'world' else cfg['lr'])
        per, salt = samplers[phase]
        sampler = Sampler([D.indices['train']]*m.S, cfg['seeds'], dev, salt+cfg['sampler_salt_offset'])
        begin = 0
        if resume and resume['phase'] == phase:
            begin = resume['iteration']
            opt.load_state_dict(resume['optimizer'])
            for gen, state in zip(sampler.gens, resume['sampler_states']):
                gen.set_state(state.cpu())
        t0 = time.monotonic()
        def save(iteration, phase_name=phase):
            if cfg['save_checkpoints']:
                atomic_torch(path, {'model': m.state_dict(), 'cfg': cfg, 'data_provenance': D.provenance,
                                   'signature': signature, 'phase': phase_name, 'iteration': iteration,
                                   'optimizer': opt.state_dict(), 'sampler_states': [g.get_state() for g in sampler.gens],
                                   'report': report})
        for it in range(begin+1, total+1):
            if not time_remaining(cfg):
                report['seconds'][phase] = report['seconds'].get(phase, 0.)+time.monotonic()-t0
                save(it-1)
                raise BudgetStop(f'{D.name} {phase} paused at {it-1}/{total}')
            idx = sampler(per*cfg['batch'])
            opt.zero_grad(set_to_none=True)
            if phase == 'task':
                flat = idx.reshape(m.S*m.K, cfg['batch'])
                loss = seed_mse(m.task(D.obs[flat]), D.act[flat], m.S)
            elif phase == 'world':
                flat = idx.reshape(m.S*m.E, cfg['batch'])
                o = D.obs[flat]
                prediction = m.world(torch.cat((o, D.act[flat]), -1))
                loss = seed_mse(prediction[..., :m.d], D.nxt[flat]-o, m.S) + seed_mse(prediction[..., m.d], D.rew[flat], m.S)
                bce = F.binary_cross_entropy_with_logits(prediction[..., m.d+1], D.done[flat], pos_weight=m.termination_weight, reduction='none')
                loss = loss+.1*bce.reshape(m.S, -1).mean(1).sum()
            elif phase in ('value', 'value_mc'):
                loss = critic_loss(m, D, idx, phase)
            else:
                o, tau = D.obs[idx], D.tau[idx]
                a = m.proposal(o, m.base(o), tau)
                j = m.J(o, a, tau)
                scale = 2.5/j.abs().mean(1, keepdim=True).detach().clamp_min(1e-6)
                loss = (-(scale*j).mean(1)+(a-D.act[idx]).square().mean((1, 2))).sum()
            if not torch.isfinite(loss):
                save(it-1)
                raise FloatingPointError(f'{D.name} {phase} nonfinite loss')
            loss.backward()
            if cfg['grad_clip']:
                clip_seed_grad_norm_(params, m.S, cfg['grad_clip'])
            opt.step()
            if phase == 'value':
                with torch.no_grad():
                    for target, current in zip(m.qtarget.parameters(), m.qta.parameters()):
                        target.lerp_(current, cfg['target_rate'])
            report['steps'][phase] = it
            if it % cfg['log_every'] == 0 or it == total:
                log(f'{D.name} {m.variant} {phase} {it}/{total} loss={float(loss.detach()):.6g}')
                with (out/'progress.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'dataset': D.name, 'phase': phase, 'update': it, 'loss': float(loss.detach()),
                                             'elapsed_s': time.monotonic()-_RUN_START})+'\n')
            if it % cfg['checkpoint_every'] == 0:
                save(it)
        report['seconds'][phase] = report['seconds'].get(phase, 0.)+time.monotonic()-t0
        if phase == 'value_mc':
            m.qtarget.load_state_dict(m.qta.state_dict())
        save(total)
        resume = None
    m.requires_grad_(False).eval()
    report['validation'] = diagnostics(m, D, cfg, dev)
    report['parameters'] = sum(p.numel() for p in m.parameters())
    if cfg['save_checkpoints']:
        atomic_torch(path, {'model': m.state_dict(), 'cfg': cfg, 'data_provenance': D.provenance,
                           'signature': signature, 'phase': 'complete', 'iteration': 0, 'report': report})
    return m, report


@torch.no_grad()
def select_action(m, mode, o, t, sched, rchoice, edits, cfg):
    S, N, _ = o.shape
    base = m.base(o)
    none = torch.zeros(S, N, device=o.device, dtype=torch.bool)
    if mode == 'task':
        return base, none
    if mode == 'bc1':
        return m.heads(o)[:, 0], none
    if mode == 'bc_ensemble':
        return m.heads(o).mean(1), none
    mask = sched.unsqueeze(0).expand(S, N) & (edits < math.floor(cfg['edit_budget']*(t+1)+1e-9))
    if not mask.any():
        return base, none
    tau = torch.full((S, N), m.t_max-t, device=o.device)
    if mode == 'proposal_p10':
        candidate = m.proposal(o, base, tau)
    else:
        cand = m.candidates(o, base, tau)
        C = cand.shape[2]
        oc = o.unsqueeze(2).expand(S, N, C, m.d).reshape(S, N*C, m.d)
        ac, tc = cand.reshape(S, N*C, m.a), tau.unsqueeze(2).expand(S, N, C).reshape(S, N*C)
        if mode == 'random_p10':
            k = rchoice.unsqueeze(0).expand(S, N)
        elif mode == 'planq_p10':
            k = m.q_ta(oc, ac, tc).reshape(S, N, C).argmax(-1)
        else:
            scores = m.score_members(oc, ac, tc).reshape(S, m.E, N, C)
            k, _ = paired_gate(scores, cfg['kappa'], cfg['gate_margin'])
        candidate = cand.gather(2, k[..., None, None].expand(S, N, 1, m.a)).squeeze(2)
    changed = (candidate-base).abs().amax(-1) > 1e-7
    return torch.where(mask.unsqueeze(-1), candidate, base), mask & changed


def validate_eval(result, cfg, D):
    if result.get('reset_seeds') != list(range(cfg['validation_seed0'], cfg['validation_seed0']+cfg['eval_episodes'])):
        raise ValueError('Invalid validation reset panel')
    if set(result.get('modes', {})) != set(cfg['modes']):
        raise ValueError('Invalid evaluation mode set')
    shape = (len(cfg['seeds']), cfg['eval_episodes'])
    for mode, row in result['modes'].items():
        for field in ('returns', 'lengths', 'terminated', 'truncated', 'edits'):
            a = np.asarray(row[field])
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f'Invalid raw evaluation: {mode}/{field}')
        length, edits = np.asarray(row['lengths']), np.asarray(row['edits'])
        if np.any(length < 1) or np.any(length > D.t_max) or np.any(edits < 0):
            raise ValueError('Invalid length/edits')
        for field in ('lengths', 'edits', 'terminated', 'truncated'):
            v = np.asarray(row[field])
            if np.any(v != np.floor(v)):
                raise ValueError(f'Noninteger raw field: {field}')
        te, tr = np.asarray(row['terminated']), np.asarray(row['truncated'])
        if np.any((te != 0) & (te != 1)) or np.any((tr != 0) & (tr != 1)) or np.any((te+tr) < 1):
            raise ValueError('Incomplete or invalid episode boundary')
        if np.any((tr == 1) & (te == 0) & (length != D.t_max)):
            raise ValueError('Unexpected early truncation during evaluation')
        if mode in ('task', 'bc1', 'bc_ensemble') and np.any(edits):
            raise ValueError('Baseline has edit counts')
        if mode.endswith('_p10') and np.any(edits > np.floor(cfg['edit_budget']*length+1e-9)):
            raise ValueError('Evaluation violates edit budget')


@torch.no_grad()
def evaluate_c11(m, D, cfg, dev, out, signature):
    out = Path(out)
    partial_path = out/(D.name+'_eval_partial.json')
    S, N = m.S, cfg['eval_episodes']
    chunk = min(N, cfg['eval_chunk'])
    seed0 = cfg['validation_seed0']
    sched = np.stack([np.random.default_rng(seed0+500000+n).random(D.t_max) < cfg['p_edit'] for n in range(N)])
    random = np.stack([np.random.default_rng(seed0+700000+n).integers(1, cfg['candidates'], D.t_max) for n in range(N)])
    result = {'phase': 'development_validation', 'reset_seeds': list(range(seed0, seed0+N)), 'modes': {},
              'uncertainty_unit': 'training seed; conditional on paired reset panel', 'claim_status': 'exploratory; SOTA not tested'}
    offsets = {}
    if partial_path.is_file():
        partial = json.loads(partial_path.read_text(encoding='utf-8'))
        if partial['signature'] != signature:
            raise ValueError('Partial evaluation signature mismatch')
        result, offsets = partial['result'], partial['offsets']
    envs = [gym.make(D.spec['id'], max_episode_steps=D.t_max, **D.spec.get('kwargs', {})) for _ in range(S*chunk)]
    mean, std = torch.as_tensor(D.obs_mean, device=dev), torch.as_tensor(D.obs_std, device=dev)
    try:
        for mode in cfg['modes']:
            row = result['modes'].setdefault(mode, {k: np.zeros((S, N), dtype=float if k == 'returns' else int).tolist()
                                                  for k in ('returns', 'lengths', 'terminated', 'truncated', 'edits')})
            arrays = {k: np.asarray(row[k]) for k in ('returns', 'lengths', 'terminated', 'truncated', 'edits')}
            t0 = time.monotonic()
            for start in range(offsets.get(mode, 0), N, chunk):
                if not time_remaining(cfg):
                    raise BudgetStop(f'{D.name} evaluation {mode} paused at episode {start}/{N}')
                nc = min(chunk, N-start)
                obs = np.stack([envs[s*chunk+j].reset(seed=seed0+start+j)[0] for s in range(S) for j in range(nc)]).astype(np.float32)
                alive = np.ones((S, nc), bool)
                edits = torch.zeros((S, nc), device=dev, dtype=torch.long)
                for t in range(D.t_max):
                    if not alive.any():
                        break
                    o = ((torch.as_tensor(obs, device=dev)-mean)/std).clamp(-20, 20).view(S, nc, -1)
                    a, change = select_action(m, mode, o, t, torch.as_tensor(sched[start:start+nc, t], device=dev),
                                              torch.as_tensor(random[start:start+nc, t], device=dev), edits, cfg)
                    actions = (D.low+.5*(a.double().cpu().numpy()+1)*(D.high-D.low)).astype(np.float32)
                    ed = change.cpu().numpy() & alive
                    edits += torch.as_tensor(ed, device=dev)
                    for s, j in zip(*np.nonzero(alive)):
                        ob, r, te, tr, _ = envs[s*chunk+j].step(actions[s, j])
                        obs[s*nc+j] = ob
                        arrays['returns'][s, start+j] += r
                        arrays['lengths'][s, start+j] += 1
                        arrays['edits'][s, start+j] += int(ed[s, j])
                        if te or tr:
                            alive[s, j] = False
                            arrays['terminated'][s, start+j] = int(te)
                            arrays['truncated'][s, start+j] = int(tr)
                for k, v in arrays.items():
                    row[k] = v.tolist()
                offsets[mode] = start+nc
                row['seconds'] = row.get('seconds', 0.)+time.monotonic()-t0
                t0 = time.monotonic()
                atomic_json(partial_path, {'signature': signature, 'result': result, 'offsets': offsets})
            log(f'{D.name} {m.variant} {mode}: raw={arrays["returns"].mean():.3f} edits={arrays["edits"].sum()}')
    finally:
        for env in envs:
            env.close()
    validate_eval(result, cfg, D)
    result['summary'] = summarize(result['modes'], D.ref)
    return result


def extract_corpus_zip(path, names, cache):
    """Stream only requested HDF5/metadata pairs into canonical, content-bound paths."""
    outputs = {}
    with zipfile.ZipFile(path) as archive:
        members = {name: {f: [] for f in ('main_data.hdf5', 'metadata.json')} for name in names}
        for info in archive.infolist():
            filename = info.filename.replace('\\', '/')
            for name in names:
                for field in members[name]:
                    suffix = DATASETS[name]+'/data/'+field
                    if filename == suffix or filename.endswith('/'+suffix):
                        parts = PurePosixPath(filename)
                        if parts.is_absolute() or '..' in parts.parts or ':' in parts.parts[0]:
                            raise ValueError(f'Invalid corpus member path in {path}: {info.filename}')
                        if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                            raise ValueError(f'Corpus member must be a regular file: {info.filename}')
                        members[name][field].append(info)
        selected = {name: fields for name, fields in members.items() if any(fields.values())}
        if not selected:
            return outputs
        for name, fields in selected.items():
            if any(len(infos) > 1 for infos in fields.values()):
                raise ValueError(f'Ambiguous corpus for {name} inside {path}; attach one corpus copy')
            if any(not infos for infos in fields.values()):
                raise FileNotFoundError(f'Incomplete corpus ZIP {path}: {name} needs main_data.hdf5 and metadata.json')
            data_parent = PurePosixPath(fields['main_data.hdf5'][0].filename.replace('\\', '/')).parent
            meta_parent = PurePosixPath(fields['metadata.json'][0].filename.replace('\\', '/')).parent
            if data_parent != meta_parent:
                raise ValueError(f'Mismatched HDF5/metadata directories in {path}: {name}')
            metadata = json.loads(archive.read(fields['metadata.json'][0]).decode('utf-8-sig'))
            if metadata.get('dataset_id', DATASETS[name]) != DATASETS[name]:
                raise ValueError(f'ZIP metadata dataset_id mismatch: {path}/{name}')
        digest = file_hash(path)
        cache = Path(cache).resolve()
        for name, fields in selected.items():
            folder = directory(cache/digest, name)
            folder.mkdir(parents=True, exist_ok=True)
            if not folder.resolve().is_relative_to(cache):
                raise ValueError(f'Cache path escapes extraction directory: {folder}')
            marker = folder/'extraction.json'
            previous = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
            saved = previous.get('files', {}) if previous.get('archive_sha256') == digest else {}
            for field, infos in fields.items():
                info, dst = infos[0], folder/field
                known = saved.get(field, {})
                if dst.is_file() and dst.stat().st_size == info.file_size and known.get('sha256') == file_hash(dst):
                    continue
                if shutil.disk_usage(folder).free < info.file_size:
                    raise OSError(f'Not enough disk space to extract {name}/{field}: need {info.file_size/2**30:.2f} GiB')
                tmp = dst.with_suffix(dst.suffix+'.extracting')
                log(f'Extracting {name}/{field} from {path} ({info.file_size/2**20:.1f} MiB)')
                try:
                    checksum = hashlib.sha256()
                    with archive.open(info) as stream, tmp.open('wb') as output:
                        for block in iter(lambda: stream.read(4*1024*1024), b''):
                            output.write(block)
                            checksum.update(block)
                    if tmp.stat().st_size != info.file_size:
                        raise ValueError(f'Incomplete ZIP extraction: {path}/{info.filename}')
                    os.replace(tmp, dst)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
                saved[field] = {'bytes': info.file_size, 'sha256': checksum.hexdigest(), 'member': info.filename}
                atomic_json(marker, {'archive': str(Path(path).resolve()), 'archive_sha256': digest, 'files': saved})
            outputs[name] = folder
    return outputs


def discover_data(cfg, out):
    # Explicit data_root restricts discovery to that folder/archive; it never falls back silently.
    searches = [cfg['data_root']] if cfg['data_root'] else cfg['data_search']
    found = {name: [] for name in cfg['datasets']}
    by_id = {DATASETS[name]: name for name in cfg['datasets']}
    inputs, archives, available, incomplete = {}, set(), set(), []
    for search in searches:
        base = Path(search).expanduser().resolve()
        inputs[str(base)] = sorted(p.name for p in base.iterdir())[:24] if base.is_dir() else ('file' if base.is_file() else 'missing')
        if base.is_file() and base.suffix.lower() == '.zip':
            archives.add(base)
            continue
        if not base.is_dir():
            continue
        archives.update(p.resolve() for pattern in ('*.zip', '*.ZIP') for p in base.rglob(pattern))
        for data in base.rglob('main_data.hdf5'):
            folder = data.parent
            metadata_file = folder/'metadata.json'
            if not metadata_file.is_file():
                incomplete.append(str(folder))
                continue
            metadata = json.loads(metadata_file.read_text(encoding='utf-8-sig'))
            inferred = next((dsid for dsid in DATASETS.values() if folder.as_posix().endswith('/'+dsid+'/data')), None)
            dsid = metadata.get('dataset_id', inferred)
            if dsid:
                available.add(dsid)
            if inferred in by_id and dsid != inferred:
                raise ValueError(f'Metadata dataset_id does not match corpus path: {folder}')
            if dsid in by_id:
                found[by_id[dsid]].append(folder.resolve())
    # Prefer extracted input pairs. ZIP is a fallback for datasets with no extracted input.
    missing = [name for name, folders in found.items() if not folders]
    if missing and cfg['auto_extract_zip']:
        for archive in sorted(archives):
            try:
                extracted = extract_corpus_zip(archive, missing, Path(out)/'dataset_cache')
            except zipfile.BadZipFile as exc:
                raise ValueError(f'Unreadable/corrupt ZIP: {archive}') from exc
            for name, folder in extracted.items():
                found[name].append(folder)
                available.add(DATASETS[name])
    missing = [name for name, folders in found.items() if not folders]
    report = {'searched_inputs': inputs, 'archives': [str(p) for p in sorted(archives)],
              'available_dataset_ids': sorted(available), 'missing_datasets': missing,
              'incomplete_sources': incomplete, 'sources': {name: [str(p) for p in sorted(set(folders))] for name, folders in found.items()},
              'preference': 'extracted pairs first; ZIP fallback; no dataset selection changes'}
    atomic_json(Path(out)/'data_discovery.json', report)
    if missing:
        input_details = '\n'.join(f'  {path}: {listing}' for path, listing in inputs.items())
        raise FileNotFoundError(
            f'Missing Minari datasets: {missing}. No training started.\n'
            f'Searched inputs:\n{input_details}\n'
            f'Available dataset IDs: {sorted(available)}; ZIP files: {[str(p) for p in sorted(archives)]}.\n'
            'Kaggle: Add Input the Minari10 corpus (minari_mujoco10.zip or extracted data), then rerun. '
            'Source .py files do not include the corpus. Set CFG[data_root] to its folder/ZIP if needed. '
            'ZIP support requires CFG[auto_extract_zip]=True; inspect data_discovery.json for details.')
    root = Path(out)/'dataset_links'
    for name, folders in found.items():
        folders = sorted(set(folders))
        if len(folders) > 1 and len({(file_hash(p/'main_data.hdf5'), file_hash(p/'metadata.json')) for p in folders}) > 1:
            raise ValueError(f'Ambiguous corpus for {name}; set data_root explicitly')
        target = directory(root, name)
        target.mkdir(parents=True, exist_ok=True)
        for filename in ('main_data.hdf5', 'metadata.json'):
            src, dst = folders[0]/filename, target/filename
            if dst.exists():
                if file_hash(src) != file_hash(dst):
                    raise ValueError(f'Existing data link differs: {dst}')
            else:
                try:
                    dst.symlink_to(src)
                except OSError:
                    shutil.copy2(src, dst)
        log(f'Data {name}: {folders[0]}')
    return root.resolve()


@torch.no_grad()
def preflight_check(D, cfg, dev):
    m = C11Model(D, cfg).to(dev).eval()
    idx = torch.as_tensor(np.tile(D.indices['train'][:min(8, len(D.indices['train']))], (m.S, 1)), device=dev)
    o, a = D.obs[idx], D.act[idx]
    zero = torch.zeros_like(D.tau[idx])
    if torch.count_nonzero(m.q_members(o, a, zero)):
        raise AssertionError('Critic leaks across horizon=0')
    tau = D.tau[idx]
    candidates = m.candidates(o, m.base(o), tau)
    if not torch.isfinite(candidates).all() or candidates.abs().max() > 1+1e-6:
        raise AssertionError('Invalid candidate actions')
    if not torch.isfinite(critic_loss(m, D, idx, 'value')):
        raise AssertionError('Invalid Bellman loss')
    env = gym.make(D.spec['id'], max_episode_steps=D.t_max, **D.spec.get('kwargs', {}))
    try:
        obs, _ = env.reset(seed=cfg['validation_seed0'])
        if obs.shape != (D.obs_dim,) or env.action_space.shape != (D.act_dim,):
            raise AssertionError('Dataset/environment shape mismatch')
        if not np.allclose(env.action_space.low, D.low) or not np.allclose(env.action_space.high, D.high):
            raise AssertionError('Dataset/environment action bounds mismatch')
    finally:
        env.close()
    return {'status': 'passed', 'horizon_zero': True, 'finite_targets': True,
            'candidate_bounds': True, 'environment_shapes': True, 'reset_seed': cfg['validation_seed0']}


def main(overrides=None):
    global _LOG_FILE, _RUN_START
    cfg = settings(overrides)
    if not set(cfg['datasets']) <= set(DATASETS):
        raise ValueError(f'Unknown datasets: {set(cfg["datasets"])-set(DATASETS)}')
    torch.set_num_threads(cfg['threads'])
    # Notebook cells may have changed these defaults before the pasted runner.
    torch.set_default_dtype(torch.float32)
    torch.set_default_device('cpu')  # private CPU initialization; explicit model/data device below
    torch.set_float32_matmul_precision('highest')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dev = torch.device(device if cfg['device'] == 'auto' else cfg['device'])
    out = Path(cfg['out_dir']).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    _RUN_START, _LOG_FILE = time.monotonic(), out/'run.log'
    src = source_text()
    if src:
        snapshot = out/'talp_c11_source.py'
        if snapshot.is_file() and snapshot.read_text(encoding='utf-8') != src:
            raise ValueError('Output directory contains a different source snapshot; use new out_dir')
        snapshot.write_text(src, encoding='utf-8')
    manifest = {'version': VERSION, 'config': cfg, 'code_fingerprint': code_fingerprint(),
                'source_sha256': hashlib.sha256(src.encode()).hexdigest() if src else None,
                'device': str(dev), 'packages': {p: package_version(p) for p in ('torch', 'numpy', 'h5py', 'gymnasium', 'mujoco')},
                'python': sys.version, 'platform': sys.platform, 'dtype': 'float32',
                'matmul_precision': torch.get_float32_matmul_precision(),
                'status': 'running', 'claim_status': 'exploratory; SOTA not tested', 'datasets': {}}
    atomic_json(out/'manifest.json', manifest)
    log(f'{VERSION} {cfg["profile"]} {cfg["job"]} {cfg["critic_variant"]} device={dev}; argv ignored')
    try:
        root = discover_data(cfg, out)
    except Exception as exc:
        manifest.update(status='failed', stage='data_discovery', error=str(exc), seconds=time.monotonic()-_RUN_START)
        atomic_json(out/'manifest.json', manifest)
        atomic_json(out/'startup_error.json', {'stage': 'data_discovery', 'error': traceback.format_exc(), 'config': cfg})
        log(str(exc))
        raise
    failures = []
    for name in cfg['datasets']:
        if not time_remaining(cfg):
            manifest['status'] = 'budget_stopped'
            break
        try:
            D = load_data(name, cfg, root, dev)
            atomic_json(out/'splits'/(name+'.json'), {'manifest': D.split, 'data': D.provenance,
                        'preprocessing': {'fit_split': 'train', 'fit_transitions': len(D.indices['train']),
                                          'obs_mean': D.obs_mean.tolist(), 'obs_std': D.obs_std.tolist(),
                                          'reward_scale': D.rs, 'return_scale': D.vs},
                        'environment': D.spec, 'horizon': D.t_max,
                        'action_low': D.low.tolist(), 'action_high': D.high.tolist()})
            if cfg['preflight']:
                atomic_json(out/(name+'_preflight.json'), preflight_check(D, cfg, dev))
            signature = run_signature(cfg, D)
            result_path = out/(name+'.json')
            if result_path.is_file():
                existing = json.loads(result_path.read_text(encoding='utf-8'))
                if existing['signature'] != signature:
                    raise ValueError('Completed result signature mismatch; use new out_dir')
                validate_eval(existing['evaluation'], cfg, D)
                manifest['datasets'][name] = {'status': 'complete', 'path': str(result_path)}
                log(f'{name}: verified complete, skipped')
                del D
                continue
            if cfg['job'] == 'evaluate':
                cp_path = out/(name+'.pt')
                cp = torch.load(cp_path, map_location=dev, weights_only=False)
                # Evaluate can use a new development panel without retraining; original training provenance is retained.
                if cp.get('phase') != 'complete' or cp.get('data_provenance') != D.provenance:
                    raise ValueError('Evaluation needs a complete matching-data checkpoint')
                old_alg = cp['cfg']
                if old_alg['job'] == 'foundation' and not set(cfg['modes']) <= {'task', 'bc1', 'bc_ensemble'}:
                    raise ValueError('Foundation checkpoint has no trained critic/proposal; evaluate BC modes only')
                for key in ('seeds', 'hidden', 'depth', 'task_heads', 'world_members', 'anchor', 'critic_variant', 'value_gamma',
                            'value_mode', 'proposal_time', 'termination_loss', 'wv_radius', 'cand_radius', 'candidates', 'kappa'):
                    if old_alg[key] != cfg[key]:
                        raise ValueError(f'Evaluation model mismatch: {key}')
                if cp['signature']['code'] != signature['code'] or cp['signature']['packages'] != signature['packages']:
                    raise ValueError('Evaluation source/package mismatch')
                m = C11Model(D, cfg).to(dev)
                m.load_state_dict(cp['model'])
                m.requires_grad_(False).eval()
                report = cp['report']
            else:
                m, report = train_c11(D, cfg, dev, out, signature)
            result = evaluate_c11(m, D, cfg, dev, out, signature)
            atomic_json(result_path, {'signature': signature, 'config': cfg, 'data': D.provenance,
                                      'training_config': old_alg if cfg['job'] == 'evaluate' else cfg,
                                      'report': report, 'evaluation': result})
            manifest['datasets'][name] = {'status': 'complete', 'path': str(result_path)}
            del m, D
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
        except BudgetStop as exc:
            manifest['datasets'][name] = {'status': 'partial', 'reason': str(exc)}
            manifest['status'] = 'budget_stopped'
            log(str(exc))
            break
        except Exception as exc:
            failures.append(name)
            error = traceback.format_exc()
            atomic_json(out/(name+'_error.json'), {'error': error, 'config': cfg})
            manifest['datasets'][name] = {'status': 'error', 'error': str(exc)}
            log(error)
        atomic_json(out/'manifest.json', manifest)
    if manifest['status'] == 'running':
        manifest['status'] = 'failed' if failures else 'complete'
    manifest['seconds'] = time.monotonic()-_RUN_START
    atomic_json(out/'manifest.json', manifest)
    lines = [f'TALP-C11 {manifest["status"]}; {manifest["claim_status"]}',
             f'code={manifest["code_fingerprint"]}; config/seed/episode raw data in JSON files']
    for name, status in manifest['datasets'].items():
        if status['status'] == 'complete':
            result = json.loads(Path(status['path']).read_text(encoding='utf-8'))
            lines += [f'{name} {mode}: normalized={row["norm_mean"]:.3f}; edits={row["edit_rate"]:.4f}'
                      for mode, row in result['evaluation']['summary'].items()]
    (out/'PASTE.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    log(f'Finished {manifest["status"]}; outputs={out}')
    if failures:
        raise RuntimeError(f'Datasets failed: {failures}; inspect *_error.json')
    return manifest


if __name__ == '__main__' and os.environ.get('TALP_C11_AUTORUN', '1') != '0':
    main()
