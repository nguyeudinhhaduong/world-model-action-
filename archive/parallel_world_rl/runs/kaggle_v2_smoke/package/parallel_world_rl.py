"""Parallel Decision-Equivalent World--Policy Learning pilot.

One-file research pipeline for the Minari BabyAI KeyCorridor benchmark.
It downloads and normalizes real trajectories, trains a small recurrent
actor--critic with an independently queried world head, validates artifacts,
and builds a deterministic Kaggle ZIP.

This is a pilot implementation, not a novelty or SOTA claim.
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import os
import pickle
from pathlib import Path
import random
import shutil
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence
import unittest
import zipfile

import numpy as np

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit("PyTorch is required: python -m pip install torch") from exc


DATASET_ID = "minigrid/BabyAI-KeyCorridorS3R3/optimal-v0"
ENV_ID = "BabyAI-KeyCorridorS3R3-v0"
EXPECTED_EPISODES = 1000
EXPECTED_STEPS = 62651
ACTION_DIM = 7
PACKAGE_VERSION = "parallel-rl-kaggle-v2"
CHECKED_DATE = "2026-09-12"
FIXED_ZIP_TIME = (2020, 1, 1, 0, 0, 0)
DEFAULT_SEED = 20260912
DEFAULT_ONLINE_BC_WEIGHT = 0.5
DEFAULT_SDO_BETA = 1.0
DEFAULT_SDO_RHO = 0.1
DEFAULT_SDO_MARGIN = 0.0
DEFAULT_SDO_WEIGHT = 0.1
DEFAULT_GAP_QUERY_RATE = 0.05
DEFAULT_GAP_ROLLOUT_HORIZON = 64
DEFAULT_GAP_WEIGHT = 1.0
CHECKPOINT_SCHEMA_VERSION = 2
KNOWN_COMMANDS = {
    "prepare-data",
    "validate-data",
    "package-data",
    "validate-package",
    "selftest",
    "train",
    "evaluate",
    "evaluate-suite",
    "study",
    "kaggle-run",
}


# ---------------------------------------------------------------------------
# Utilities and deterministic files
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def progress_log(event: str, **fields: Any) -> None:
    """Emit one compact line immediately, including in buffered notebooks."""
    payload = {"event": event, **fields}
    print(
        "[parallel-rl] "
        + json.dumps(payload, ensure_ascii=False, sort_keys=True),
        flush=True,
    )


def should_report_progress(completed: int, total: int, reports: int = 10) -> bool:
    """Report the first item, the last item, and roughly `reports` milestones."""
    if total <= 0:
        return False
    interval = max(1, total // reports)
    return completed == 1 or completed == total or completed % interval == 0


def stable_episode_split(
    episode_ids: Sequence[int], seed: int = DEFAULT_SEED
) -> dict[str, list[int]]:
    """Hash-sort whole episodes, then make the exact 800/100/100 split."""
    if len(episode_ids) != EXPECTED_EPISODES:
        raise ValueError(
            f"Expected {EXPECTED_EPISODES} episodes, received {len(episode_ids)}"
        )

    def key(episode_id: int) -> str:
        raw = f"{DATASET_ID}|{int(episode_id)}|{seed}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    ordered = sorted((int(x) for x in episode_ids), key=key)
    return {
        "train": ordered[:800],
        "val": ordered[800:900],
        "test": ordered[900:1000],
    }


def _npy_bytes(array: np.ndarray) -> bytes:
    output = io.BytesIO()
    np.lib.format.write_array(output, np.asarray(array), allow_pickle=False)
    return output.getvalue()


def write_deterministic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write a valid NPZ with stable member order, metadata, and timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, _npy_bytes(np.asarray(arrays[name])))


def safe_extract_zip(zip_path: Path, destination: Path) -> list[Path]:
    """Extract a ZIP after rejecting absolute paths, traversal, and symlinks."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    written: list[Path] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            mode = (info.external_attr >> 16) & 0o170000
            if (
                not name
                or name.startswith("/")
                or (len(name) >= 2 and name[1] == ":")
                or ".." in Path(name).parts
                or mode == 0o120000
            ):
                raise ValueError(f"Unsafe ZIP member: {info.filename!r}")
            target = (root / Path(name)).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"ZIP path escapes destination: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            written.append(target)
    return written


def _distribution_license(package: str) -> str:
    distribution = importlib.metadata.distribution(package)
    for item in distribution.files or []:
        if Path(str(item)).name.upper().startswith("LICENSE"):
            candidate = Path(distribution.locate_file(item))
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8", errors="replace")
    return f"No installed license file found for {package}.\n"


# ---------------------------------------------------------------------------
# Real Minari data: download, normalize, validate
# ---------------------------------------------------------------------------


def load_minari_dataset(data_root: Path, download: bool) -> Any:
    os.environ["MINARI_DATASETS_PATH"] = str(data_root.resolve())
    try:
        import minari
        import minigrid  # noqa: F401 - registers environments
    except ImportError as exc:
        raise RuntimeError(
            "Install pinned data dependencies: pip install "
            "minari==0.5.3 minigrid==3.1.0 gymnasium==1.2.3 h5py==3.15.1"
        ) from exc
    try:
        return minari.load_dataset(DATASET_ID, download=download)
    except Exception as exc:
        if download:
            raise RuntimeError(
                f"Could not download {DATASET_ID}. Check network access and retry."
            ) from exc
        raise RuntimeError(
            f"Dataset is not available under {data_root}; rerun with --download."
        ) from exc


def _episode_arrays(
    episodes: Iterable[Any],
    source: str = "expert",
    env_id: str = ENV_ID,
    behavior_policy: str = "BabyAI expert bot",
) -> dict[str, np.ndarray]:
    images: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    missions: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[np.ndarray] = []
    terminated: list[np.ndarray] = []
    truncated: list[np.ndarray] = []
    step_episode_ids: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    episode_ids: list[int] = []
    obs_starts = [0]
    transition_starts = [0]

    for episode in episodes:
        episode_id = int(episode.id)
        act = np.asarray(episode.actions, dtype=np.int64)
        rew = np.asarray(episode.rewards, dtype=np.float32)
        term = np.asarray(episode.terminations, dtype=np.bool_)
        trunc = np.asarray(episode.truncations, dtype=np.bool_)
        image = np.asarray(episode.observations["image"], dtype=np.uint8)
        direction = np.asarray(episode.observations["direction"], dtype=np.int8)
        mission = np.asarray(
            [str(x) for x in episode.observations["mission"]], dtype="<U256"
        )
        steps = len(act)
        if not (
            len(rew) == len(term) == len(trunc) == steps
            and len(image) == len(direction) == len(mission) == steps + 1
        ):
            raise ValueError(f"Episode {episode_id} violates the T+1 schema")
        if np.any(term & trunc):
            raise ValueError(f"Episode {episode_id} marks terminal and truncated")
        images.append(image)
        directions.append(direction)
        missions.append(mission)
        actions.append(act)
        rewards.append(rew)
        terminated.append(term)
        truncated.append(trunc)
        step_episode_ids.append(np.full(steps, episode_id, dtype=np.int32))
        timesteps.append(np.arange(steps, dtype=np.int32))
        episode_ids.append(episode_id)
        obs_starts.append(obs_starts[-1] + steps + 1)
        transition_starts.append(transition_starts[-1] + steps)

    return {
        "obs_image": np.concatenate(images, axis=0),
        "obs_direction": np.concatenate(directions, axis=0),
        "obs_mission": np.concatenate(missions, axis=0),
        "actions": np.concatenate(actions, axis=0),
        "rewards": np.concatenate(rewards, axis=0),
        "terminated": np.concatenate(terminated, axis=0),
        "truncated": np.concatenate(truncated, axis=0),
        "episode_id": np.concatenate(step_episode_ids, axis=0),
        "t": np.concatenate(timesteps, axis=0),
        "episode_ids": np.asarray(episode_ids, dtype=np.int32),
        "obs_starts": np.asarray(obs_starts, dtype=np.int64),
        "transition_starts": np.asarray(transition_starts, dtype=np.int64),
        "source": np.asarray(source),
        "env_id": np.asarray(env_id),
        "behavior_policy": np.asarray(behavior_policy),
    }


def action_histogram(arrays: Mapping[str, np.ndarray]) -> list[int]:
    return np.bincount(
        np.asarray(arrays["actions"], dtype=np.int64), minlength=ACTION_DIM
    ).astype(int).tolist()


def prepare_data(
    data_root: Path,
    processed_root: Path,
    seed: int,
    download: bool,
) -> dict[str, Any]:
    dataset = load_minari_dataset(data_root, download=download)
    actual_episodes = int(dataset.total_episodes)
    actual_steps = int(dataset.total_steps)
    if actual_episodes != EXPECTED_EPISODES or actual_steps != EXPECTED_STEPS:
        raise RuntimeError(
            "Remote dataset metadata changed: "
            f"expected {EXPECTED_EPISODES}/{EXPECTED_STEPS}, "
            f"got {actual_episodes}/{actual_steps}."
        )

    episodes_by_id = {int(ep.id): ep for ep in dataset.iterate_episodes()}
    splits = stable_episode_split(sorted(episodes_by_id), seed=seed)
    split_meta: dict[str, Any] = {}
    total_steps = 0
    global_hist = np.zeros(ACTION_DIM, dtype=np.int64)
    for split_name in ("train", "val", "test"):
        ids = splits[split_name]
        arrays = _episode_arrays(episodes_by_id[i] for i in ids)
        path = processed_root / split_name / "keycorridor_expert.npz"
        write_deterministic_npz(path, arrays)
        steps = int(len(arrays["actions"]))
        histogram = action_histogram(arrays)
        total_steps += steps
        global_hist += np.asarray(histogram)
        split_meta[split_name] = {
            "episodes": len(ids),
            "transitions": steps,
            "episode_ids": ids,
            "action_histogram": histogram,
            "file": str(path.relative_to(processed_root)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    manifest = {
        "package_version": PACKAGE_VERSION,
        "checked_date": CHECKED_DATE,
        "seed": seed,
        "dataset": {
            "id": DATASET_ID,
            "env_id": ENV_ID,
            "source": "Minari/Farama official remote dataset",
            "url": (
                "https://minari.farama.org/datasets/minigrid/"
                "BabyAI-KeyCorridorS3R3/optimal-v0/"
            ),
            "download_command": f"minari download {DATASET_ID}",
            "generator": "BabyAI expert bot",
            "dataset_minari_version": "0.5.1",
            "episodes": actual_episodes,
            "transitions": actual_steps,
            "license_note": (
                "Downloaded metadata declares no dataset-specific license. "
                "Minari code is MIT/Apache-2.0 and MiniGrid is Apache-2.0; "
                "confirm dataset redistribution terms before public upload."
            ),
        },
        "installed_versions": {
            name: importlib.metadata.version(name)
            for name in ("minari", "minigrid", "gymnasium", "numpy", "torch")
        },
        "schema": {
            "observation_rule": "obs_* has T+1 entries per episode",
            "transition_fields": [
                "actions",
                "rewards",
                "terminated",
                "truncated",
                "episode_id",
                "t",
            ],
            "observation_fields": [
                "obs_image",
                "obs_direction",
                "obs_mission",
            ],
            "image_semantics": "symbolic tiles: OBJECT_IDX, COLOR_IDX, STATE",
            "action_space": "Discrete(7)",
            "source": "expert",
            "behavior_policy": "BabyAI expert bot",
        },
        "split_policy": (
            "SHA256 sort of (dataset_id, episode_id, seed); whole episodes; "
            "exact 800/100/100 train/val/test"
        ),
        "splits": split_meta,
        "action_histogram": global_hist.astype(int).tolist(),
        "total_transitions": total_steps,
    }
    json_dump(processed_root / "manifest.json", manifest)
    validate_data(processed_root, strict_counts=True)
    return manifest


def _episode_namespace(
    episode_id: int,
    observations: list[Mapping[str, Any]],
    actions: list[int],
    rewards: list[float],
    terminated: list[bool],
    truncated: list[bool],
) -> SimpleNamespace:
    return SimpleNamespace(
        id=episode_id,
        observations={
            "image": np.stack([np.asarray(x["image"], dtype=np.uint8) for x in observations]),
            "direction": np.asarray([int(x["direction"]) for x in observations]),
            "mission": np.asarray([str(x["mission"]) for x in observations]),
        },
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminations=np.asarray(terminated, dtype=np.bool_),
        truncations=np.asarray(truncated, dtype=np.bool_),
    )


def collect_memory_exploration(
    env_id: str,
    target_transitions: int,
    seed_start: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import gymnasium as gym
    import minigrid  # noqa: F401

    environment = gym.make(env_id)
    rng = np.random.default_rng(seed_start)
    episodes: list[SimpleNamespace] = []
    transitions = 0
    episode_index = 0
    while transitions < target_transitions:
        seed = seed_start + episode_index
        observation, _ = environment.reset(seed=seed)
        observations = [observation]
        actions: list[int] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        while True:
            action = int(rng.choice(np.asarray([0, 1, 2]), p=[0.2, 0.2, 0.6]))
            observation, reward, term, trunc, _ = environment.step(action)
            observations.append(observation)
            actions.append(action)
            rewards.append(float(reward))
            terminated.append(bool(term))
            truncated.append(bool(trunc))
            if term or trunc:
                break
        episodes.append(
            _episode_namespace(
                seed, observations, actions, rewards, terminated, truncated
            )
        )
        transitions += len(actions)
        episode_index += 1
    environment.close()
    arrays = _episode_arrays(
        episodes,
        source="simulator_exploration",
        env_id=env_id,
        behavior_policy="biased random: left=.2,right=.2,forward=.6",
    )
    report = {
        "env_id": env_id,
        "episodes": len(episodes),
        "transitions": len(arrays["actions"]),
        "seed_start": seed_start,
        "seed_end": seed_start + len(episodes) - 1,
        "success_rate": float(
            np.mean(
                [
                    np.any(arrays["rewards"][arrays["episode_id"] == episode.id] > 0)
                    for episode in episodes
                ]
            )
        ),
        "action_histogram": action_histogram(arrays),
        "source": "simulator_exploration",
        "offline_rl_benchmark": False,
    }
    return arrays, report


def collect_cartpole_context(
    target_transitions: int,
    seed_start: int,
    contexts: Sequence[tuple[float, float]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import gymnasium as gym

    environment = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed_start)
    observations_all: list[np.ndarray] = []
    actions_all: list[np.ndarray] = []
    rewards_all: list[np.ndarray] = []
    terminated_all: list[np.ndarray] = []
    truncated_all: list[np.ndarray] = []
    episode_id_all: list[np.ndarray] = []
    time_all: list[np.ndarray] = []
    context_step_all: list[np.ndarray] = []
    episode_ids: list[int] = []
    episode_contexts: list[tuple[float, float]] = []
    obs_starts = [0]
    transition_starts = [0]
    transitions = 0
    episode_index = 0
    while transitions < target_transitions:
        gravity, length = contexts[episode_index % len(contexts)]
        base = environment.unwrapped
        base.gravity = float(gravity)
        base.length = float(length)
        base.polemass_length = base.masspole * base.length
        episode_id = seed_start + episode_index
        observation, _ = environment.reset(seed=episode_id)
        observations = [np.asarray(observation, dtype=np.float32)]
        actions: list[int] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        while True:
            if rng.random() < 0.2:
                action = int(rng.integers(0, 2))
            else:
                state = observations[-1]
                score = float(state[2] + 0.15 * state[3] + 0.02 * state[0])
                action = int(score > 0.0)
            observation, reward, term, trunc, _ = environment.step(action)
            observations.append(np.asarray(observation, dtype=np.float32))
            actions.append(action)
            rewards.append(float(reward))
            terminated.append(bool(term))
            truncated.append(bool(trunc))
            if term or trunc:
                break
        steps = len(actions)
        observations_all.append(np.stack(observations))
        actions_all.append(np.asarray(actions, dtype=np.int64))
        rewards_all.append(np.asarray(rewards, dtype=np.float32))
        terminated_all.append(np.asarray(terminated, dtype=np.bool_))
        truncated_all.append(np.asarray(truncated, dtype=np.bool_))
        episode_id_all.append(np.full(steps, episode_id, dtype=np.int32))
        time_all.append(np.arange(steps, dtype=np.int32))
        context_step_all.append(
            np.tile(np.asarray([[gravity, length]], dtype=np.float32), (steps, 1))
        )
        episode_ids.append(episode_id)
        episode_contexts.append((gravity, length))
        obs_starts.append(obs_starts[-1] + steps + 1)
        transition_starts.append(transition_starts[-1] + steps)
        transitions += steps
        episode_index += 1
    environment.close()
    arrays = {
        "obs_vector": np.concatenate(observations_all),
        "actions": np.concatenate(actions_all),
        "rewards": np.concatenate(rewards_all),
        "terminated": np.concatenate(terminated_all),
        "truncated": np.concatenate(truncated_all),
        "episode_id": np.concatenate(episode_id_all),
        "t": np.concatenate(time_all),
        "context_gravity_length": np.concatenate(context_step_all),
        "episode_ids": np.asarray(episode_ids, dtype=np.int32),
        "episode_contexts": np.asarray(episode_contexts, dtype=np.float32),
        "obs_starts": np.asarray(obs_starts, dtype=np.int64),
        "transition_starts": np.asarray(transition_starts, dtype=np.int64),
        "source": np.asarray("simulator_mixed_behavior"),
        "env_id": np.asarray("CartPole-v1"),
        "behavior_policy": np.asarray("epsilon=.2 angle/angular-velocity heuristic"),
        "true_context_for_model_input": np.asarray(False),
    }
    report = {
        "env_id": "CartPole-v1",
        "episodes": len(episode_ids),
        "transitions": len(arrays["actions"]),
        "seed_start": seed_start,
        "seed_end": seed_start + len(episode_ids) - 1,
        "contexts": [list(x) for x in contexts],
        "mean_episode_return": float(
            np.mean(
                [
                    transition_starts[i + 1] - transition_starts[i]
                    for i in range(len(episode_ids))
                ]
            )
        ),
        "action_histogram": np.bincount(
            arrays["actions"], minlength=2
        ).astype(int).tolist(),
        "source": "simulator_mixed_behavior",
        "offline_rl_benchmark": False,
        "context_usage": "stored for oracle analysis only; predictor input excludes it",
    }
    return arrays, report


def _auxiliary_budgets(total: int) -> dict[str, int]:
    if total < 1000:
        raise ValueError("Auxiliary transition budget must be at least 1000")
    train = int(total * 0.60)
    val = int(total * 0.15)
    test_interp = int(total * 0.10)
    test_extra_1 = int(total * 0.075)
    return {
        "train": train,
        "val": val,
        "test_interp": test_interp,
        "test_extra_1": test_extra_1,
        "test_extra_2": total - train - val - test_interp - test_extra_1,
    }


def prepare_auxiliary_data(
    processed_root: Path,
    seed: int,
    transitions_per_family: int,
) -> dict[str, Any]:
    budgets = _auxiliary_budgets(transitions_per_family)
    auxiliary: dict[str, Any] = {"requested_transitions_per_family": transitions_per_family}
    memory_specs = {
        "train": ("MiniGrid-MemoryS11-v0", budgets["train"], seed + 100000),
        "val": ("MiniGrid-MemoryS11-v0", budgets["val"], seed + 200000),
        "test_interp": (
            "MiniGrid-MemoryS11-v0",
            budgets["test_interp"],
            seed + 300000,
        ),
        "test_extrap_s13": (
            "MiniGrid-MemoryS13Random-v0",
            budgets["test_extra_1"],
            seed + 400000,
        ),
        "test_extrap_s17": (
            "MiniGrid-MemoryS17Random-v0",
            budgets["test_extra_2"],
            seed + 500000,
        ),
    }
    memory_reports: dict[str, Any] = {}
    for name, (env_id, budget, seed_start) in memory_specs.items():
        arrays, report = collect_memory_exploration(env_id, budget, seed_start)
        path = processed_root / "auxiliary" / "memory" / name / "rollouts.npz"
        write_deterministic_npz(path, arrays)
        validate_split(path)
        report.update(
            {
                "file": str(path.relative_to(processed_root)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
        memory_reports[name] = report
    auxiliary["memory"] = {
        "purpose": "POMDP memory extrapolation; exploration data only",
        "splits": memory_reports,
    }

    cart_specs = {
        "train": (
            budgets["train"],
            seed + 600000,
            [(8.0, 0.4), (9.8, 0.5), (11.0, 0.6)],
        ),
        "val": (
            budgets["val"],
            seed + 700000,
            [(9.0, 0.45), (10.5, 0.55)],
        ),
        "test_interp": (
            budgets["test_interp"],
            seed + 800000,
            [(9.4, 0.48), (10.2, 0.52)],
        ),
        "test_extrap_low": (
            budgets["test_extra_1"],
            seed + 900000,
            [(6.0, 0.30)],
        ),
        "test_extrap_high": (
            budgets["test_extra_2"],
            seed + 1000000,
            [(13.0, 0.80)],
        ),
    }
    cart_reports: dict[str, Any] = {}
    for name, (budget, seed_start, contexts) in cart_specs.items():
        arrays, report = collect_cartpole_context(budget, seed_start, contexts)
        path = processed_root / "auxiliary" / "cartpole" / name / "rollouts.npz"
        write_deterministic_npz(path, arrays)
        validate_auxiliary_vector(path)
        report.update(
            {
                "file": str(path.relative_to(processed_root)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
        cart_reports[name] = report
    auxiliary["cartpole"] = {
        "purpose": "latent physics-context adaptation; not given to predictor",
        "splits": cart_reports,
    }
    return auxiliary


REQUIRED_ARRAYS = {
    "obs_image",
    "obs_direction",
    "obs_mission",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "episode_id",
    "t",
    "episode_ids",
    "obs_starts",
    "transition_starts",
    "source",
    "env_id",
    "behavior_policy",
}


def load_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        missing = REQUIRED_ARRAYS.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        return {name: archive[name] for name in archive.files}


def validate_split(path: Path) -> dict[str, Any]:
    data = load_split(path)
    episode_ids = np.asarray(data["episode_ids"], dtype=np.int64)
    obs_starts = np.asarray(data["obs_starts"], dtype=np.int64)
    trans_starts = np.asarray(data["transition_starts"], dtype=np.int64)
    transitions = len(data["actions"])
    if (
        len(obs_starts) != len(episode_ids) + 1
        or len(trans_starts) != len(episode_ids) + 1
    ):
        raise ValueError(f"Invalid pointer length in {path}")
    if not (obs_starts[0] == trans_starts[0] == 0):
        raise ValueError(f"Pointers must start at zero in {path}")
    if np.any(np.diff(obs_starts) != np.diff(trans_starts) + 1):
        raise ValueError(f"Observation count is not T+1 per episode in {path}")
    if obs_starts[-1] != len(data["obs_image"]):
        raise ValueError(f"Observation pointer mismatch in {path}")
    if trans_starts[-1] != transitions:
        raise ValueError(f"Transition pointer mismatch in {path}")
    for key in ("rewards", "terminated", "truncated", "episode_id", "t"):
        if len(data[key]) != transitions:
            raise ValueError(f"Transition field {key} has wrong length in {path}")
    if np.any(data["terminated"] & data["truncated"]):
        raise ValueError(f"terminated and truncated overlap in {path}")
    for index, episode_id in enumerate(episode_ids):
        lo, hi = trans_starts[index : index + 2]
        if not np.all(data["episode_id"][lo:hi] == episode_id):
            raise ValueError(f"episode_id mismatch in {path}, episode {episode_id}")
        if not np.array_equal(data["t"][lo:hi], np.arange(hi - lo)):
            raise ValueError(f"non-contiguous t in {path}, episode {episode_id}")
    if data["obs_image"].shape[1:] != (7, 7, 3):
        raise ValueError(f"Expected symbolic 7x7x3 observations in {path}")
    if np.any((data["actions"] < 0) | (data["actions"] >= ACTION_DIM)):
        raise ValueError(f"Action outside Discrete(7) in {path}")
    return {
        "episodes": int(len(episode_ids)),
        "transitions": int(transitions),
        "episode_ids": episode_ids.astype(int).tolist(),
        "action_histogram": action_histogram(data),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def validate_auxiliary_vector(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "obs_vector",
            "actions",
            "rewards",
            "terminated",
            "truncated",
            "episode_id",
            "t",
            "context_gravity_length",
            "episode_ids",
            "episode_contexts",
            "obs_starts",
            "transition_starts",
            "true_context_for_model_input",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        data = {name: archive[name] for name in archive.files}
    obs_ptr = data["obs_starts"]
    trans_ptr = data["transition_starts"]
    episode_ids = data["episode_ids"]
    transitions = len(data["actions"])
    if len(obs_ptr) != len(episode_ids) + 1 or len(trans_ptr) != len(episode_ids) + 1:
        raise ValueError(f"Invalid auxiliary pointer length in {path}")
    if np.any(np.diff(obs_ptr) != np.diff(trans_ptr) + 1):
        raise ValueError(f"Auxiliary observations are not T+1 in {path}")
    if obs_ptr[-1] != len(data["obs_vector"]) or trans_ptr[-1] != transitions:
        raise ValueError(f"Auxiliary pointer mismatch in {path}")
    if data["obs_vector"].shape[1:] != (4,):
        raise ValueError(f"CartPole observation must have shape (4,) in {path}")
    for key in (
        "rewards",
        "terminated",
        "truncated",
        "episode_id",
        "t",
        "context_gravity_length",
    ):
        if len(data[key]) != transitions:
            raise ValueError(f"Auxiliary field {key} has wrong length in {path}")
    if np.any(data["terminated"] & data["truncated"]):
        raise ValueError(f"Auxiliary terminal flags overlap in {path}")
    if bool(data["true_context_for_model_input"]):
        raise ValueError("True physics context must not be a predictor input")
    return {
        "episodes": int(len(episode_ids)),
        "transitions": int(transitions),
        "episode_ids": episode_ids.astype(int).tolist(),
        "contexts": np.unique(data["episode_contexts"], axis=0).tolist(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def validate_auxiliary_data(processed_root: Path) -> dict[str, Any]:
    auxiliary_root = processed_root / "auxiliary"
    if not auxiliary_root.is_dir():
        return {}
    reports: dict[str, Any] = {"memory": {}, "cartpole": {}}
    for family in ("memory", "cartpole"):
        seen_ids: set[int] = set()
        for path in sorted((auxiliary_root / family).glob("*/rollouts.npz")):
            report = (
                validate_split(path)
                if family == "memory"
                else validate_auxiliary_vector(path)
            )
            ids = set(report["episode_ids"])
            if seen_ids & ids:
                raise ValueError(f"Seed/episode leakage in auxiliary {family}")
            seen_ids.update(ids)
            reports[family][path.parent.name] = report
    cart = reports["cartpole"]
    if cart:
        train_context = {tuple(x) for x in cart["train"]["contexts"]}
        for name, report in cart.items():
            if name.startswith("test") and train_context & {
                tuple(x) for x in report["contexts"]
            }:
                raise ValueError(f"Physics context leakage into {name}")
    return reports


def validate_data(processed_root: Path, strict_counts: bool = True) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    id_sets: dict[str, set[int]] = {}
    for split_name in ("train", "val", "test"):
        path = processed_root / split_name / "keycorridor_expert.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing split: {path}")
        reports[split_name] = validate_split(path)
        id_sets[split_name] = set(reports[split_name]["episode_ids"])
    if (
        id_sets["train"] & id_sets["val"]
        or id_sets["train"] & id_sets["test"]
        or id_sets["val"] & id_sets["test"]
    ):
        raise ValueError("Episode leakage detected across train/val/test")
    expected = {"train": 800, "val": 100, "test": 100}
    if strict_counts:
        for name, count in expected.items():
            if reports[name]["episodes"] != count:
                raise ValueError(
                    f"{name} must contain {count} episodes, "
                    f"found {reports[name]['episodes']}"
                )
        total = sum(x["transitions"] for x in reports.values())
        if total != EXPECTED_STEPS:
            raise ValueError(f"Expected {EXPECTED_STEPS} transitions, found {total}")
    auxiliary = validate_auxiliary_data(processed_root)
    if auxiliary:
        reports["auxiliary"] = auxiliary
    return reports


# ---------------------------------------------------------------------------
# Batching complete episodes (no hidden-state leakage across boundaries)
# ---------------------------------------------------------------------------


def mission_bytes(strings: Sequence[str], width: int = 96) -> np.ndarray:
    result = np.zeros((len(strings), width), dtype=np.uint8)
    for index, value in enumerate(strings):
        encoded = str(value).encode("utf-8")[:width]
        if encoded:
            result[index, : len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
    return result


def episode_batch(
    data: Mapping[str, np.ndarray],
    episode_indices: Sequence[int],
    device: torch.device,
) -> dict[str, Tensor]:
    chosen = np.asarray(episode_indices, dtype=np.int64)
    batch_size = len(chosen)
    if batch_size == 0:
        raise ValueError("Episode batch cannot be empty")
    obs_ptr = data["obs_starts"]
    trans_ptr = data["transition_starts"]
    lengths = [int(trans_ptr[i + 1] - trans_ptr[i]) for i in chosen]
    max_steps = max(lengths)
    image = np.zeros((batch_size, max_steps + 1, 7, 7, 3), dtype=np.uint8)
    direction = np.zeros((batch_size, max_steps + 1), dtype=np.int64)
    mission = np.zeros((batch_size, max_steps + 1, 96), dtype=np.uint8)
    actions = np.zeros((batch_size, max_steps), dtype=np.int64)
    rewards = np.zeros((batch_size, max_steps), dtype=np.float32)
    terminated = np.zeros((batch_size, max_steps), dtype=np.float32)
    truncated = np.zeros((batch_size, max_steps), dtype=np.float32)
    mask = np.zeros((batch_size, max_steps), dtype=np.float32)
    prev_actions = np.full(
        (batch_size, max_steps + 1), ACTION_DIM, dtype=np.int64
    )
    prev_rewards = np.zeros((batch_size, max_steps + 1), dtype=np.float32)
    for row, episode_index in enumerate(chosen):
        steps = lengths[row]
        olo, ohi = obs_ptr[episode_index : episode_index + 2]
        tlo, thi = trans_ptr[episode_index : episode_index + 2]
        image[row, : steps + 1] = data["obs_image"][olo:ohi]
        direction[row, : steps + 1] = data["obs_direction"][olo:ohi]
        mission[row, : steps + 1] = mission_bytes(data["obs_mission"][olo:ohi])
        actions[row, :steps] = data["actions"][tlo:thi]
        rewards[row, :steps] = data["rewards"][tlo:thi]
        terminated[row, :steps] = data["terminated"][tlo:thi]
        truncated[row, :steps] = data["truncated"][tlo:thi]
        mask[row, :steps] = 1.0
        prev_actions[row, 1 : steps + 1] = data["actions"][tlo:thi]
        prev_rewards[row, 1 : steps + 1] = data["rewards"][tlo:thi]
    convert = {
        "image": torch.as_tensor(image, device=device),
        "direction": torch.as_tensor(direction, device=device),
        "mission": torch.as_tensor(mission, device=device),
        "actions": torch.as_tensor(actions, device=device),
        "rewards": torch.as_tensor(rewards, device=device),
        "terminated": torch.as_tensor(terminated, device=device),
        "truncated": torch.as_tensor(truncated, device=device),
        "mask": torch.as_tensor(mask, device=device),
        "prev_actions": torch.as_tensor(prev_actions, device=device),
        "prev_rewards": torch.as_tensor(prev_rewards, device=device),
    }
    return convert


def sample_episode_batch(
    data: Mapping[str, np.ndarray],
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> dict[str, Tensor]:
    count = len(data["episode_ids"])
    chosen = rng.integers(0, count, size=batch_size)
    return episode_batch(data, chosen, device)


def attach_episode_bootstrap_weights(
    batch: Mapping[str, Tensor],
    ensemble_size: int,
    rng: np.random.Generator,
) -> dict[str, Tensor]:
    """Attach independent Poisson bootstrap weights at whole-episode level.

    Padding steps from an episode inherit one weight, so an ensemble member
    either sees an episode or does not. This preserves recurrent boundaries
    and prevents all members from receiving exactly the same empirical sample.
    """
    if ensemble_size < 1:
        raise ValueError("ensemble_size must be positive")
    batch_size = int(batch["mask"].shape[0])
    weights = rng.poisson(1.0, size=(ensemble_size, batch_size)).astype(np.float32)
    for member in range(ensemble_size):
        if not np.any(weights[member]):
            weights[member, int(rng.integers(0, batch_size))] = 1.0
    result = dict(batch)
    result["ensemble_episode_weights"] = torch.as_tensor(
        weights, device=batch["mask"].device
    )
    return result


# ---------------------------------------------------------------------------
# Small recurrent parallel world--policy model
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RecurrentMemory:
    hidden: Tensor
    prev_action: Tensor
    prev_reward: Tensor


class SymbolicObservationEncoder(nn.Module):
    """Encode MiniGrid symbolic tiles without pretending that they are RGB."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.object_embedding = nn.Embedding(256, 8)
        self.color_embedding = nn.Embedding(256, 4)
        self.state_embedding = nn.Embedding(256, 4)
        self.direction_embedding = nn.Embedding(4, 8)
        self.mission_embedding = nn.Embedding(256, 8, padding_idx=0)
        self.image_projection = nn.Sequential(
            nn.Linear(7 * 7 * 16, 128),
            nn.ReLU(),
        )
        self.output = nn.Sequential(
            nn.Linear(128 + 8 + 8, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )

    def forward(self, image: Tensor, direction: Tensor, mission: Tensor) -> Tensor:
        prefix = image.shape[:-3]
        flat_image = image.reshape(-1, 7, 7, 3).long()
        cells = torch.cat(
            [
                self.object_embedding(flat_image[..., 0]),
                self.color_embedding(flat_image[..., 1]),
                self.state_embedding(flat_image[..., 2]),
            ],
            dim=-1,
        )
        image_features = self.image_projection(cells.reshape(len(cells), -1))
        direction_features = self.direction_embedding(direction.reshape(-1).long())
        flat_mission = mission.reshape(-1, mission.shape[-1]).long()
        mission_mask = (flat_mission != 0).float().unsqueeze(-1)
        mission_sum = (self.mission_embedding(flat_mission) * mission_mask).sum(dim=1)
        mission_count = mission_mask.sum(dim=1).clamp_min(1.0)
        mission_features = mission_sum / mission_count
        encoded = self.output(
            torch.cat([image_features, direction_features, mission_features], dim=-1)
        )
        return encoded.reshape(*prefix, -1)


class VectorObservationEncoder(nn.Module):
    """Separate adapter for CartPole-style vector observations."""

    def __init__(self, input_dim: int = 4, latent_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )

    def forward(self, observation: Tensor) -> Tensor:
        return self.network(observation.float())


class ParallelWorldPolicy(nn.Module):
    """GRU belief with actor and action-query world branches.

    forward_actor never executes the world branch. forward_world receives
    explicit action queries and never reads sampled or argmax actor actions.
    """

    def __init__(
        self,
        action_dim: int = ACTION_DIM,
        latent_dim: int = 64,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.obs_encoder = SymbolicObservationEncoder(latent_dim)
        self.vector_encoder = VectorObservationEncoder(4, latent_dim)
        self.action_embedding = nn.Embedding(action_dim + 1, 12)
        self.reward_embedding = nn.Sequential(nn.Linear(1, 8), nn.Tanh())
        self.gru = nn.GRU(latent_dim + 20, hidden_dim, batch_first=True)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)
        self.target_critic = copy.deepcopy(self.critic)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.world_core = nn.Sequential(
            nn.Linear(hidden_dim + 12, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.world_next_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.world_reward = nn.Linear(hidden_dim, 1)
        self.world_done = nn.Linear(hidden_dim, 1)
        self.world_log_variance = nn.Linear(hidden_dim, 1)
        self.world_forward_calls = 0

    def initial_memory(self, batch_size: int, device: torch.device) -> RecurrentMemory:
        return RecurrentMemory(
            hidden=torch.zeros(1, batch_size, self.hidden_dim, device=device),
            prev_action=torch.full(
                (batch_size,), self.action_dim, dtype=torch.long, device=device
            ),
            prev_reward=torch.zeros(batch_size, device=device),
        )

    def encode_history(
        self,
        history: Mapping[str, Tensor],
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        image = history["image"]
        direction = history["direction"]
        mission = history["mission"]
        if image.ndim == 4:
            image = image.unsqueeze(1)
            direction = direction.unsqueeze(1)
            mission = mission.unsqueeze(1)
        observation = self.obs_encoder(image, direction, mission)
        batch_size, time_steps = observation.shape[:2]
        previous_actions = history.get("prev_actions")
        previous_rewards = history.get("prev_rewards")
        if previous_actions is None:
            previous_actions = torch.full(
                (batch_size, time_steps),
                self.action_dim,
                dtype=torch.long,
                device=observation.device,
            )
        if previous_rewards is None:
            previous_rewards = torch.zeros(
                batch_size, time_steps, device=observation.device
            )
        recurrent_input = torch.cat(
            [
                observation,
                self.action_embedding(previous_actions.long()),
                self.reward_embedding(previous_rewards.float().unsqueeze(-1)),
            ],
            dim=-1,
        )
        return self.gru(recurrent_input, hidden)

    def forward_actor(
        self,
        history: Mapping[str, Tensor] | Tensor,
        hidden: Tensor | None = None,
    ) -> Tensor:
        if isinstance(history, Tensor):
            belief = history
        else:
            belief, _ = self.encode_history(history, hidden)
        return self.actor(belief)

    def actor_value(self, belief: Tensor) -> tuple[Tensor, Tensor]:
        return self.actor(belief), self.critic(belief).squeeze(-1)

    def forward_world(
        self,
        history: Mapping[str, Tensor] | Tensor,
        action_queries: Tensor,
        hidden: Tensor | None = None,
    ) -> dict[str, Tensor]:
        self.world_forward_calls += 1
        if isinstance(history, Tensor):
            belief = history
        else:
            belief, _ = self.encode_history(history, hidden)
        queries = action_queries.long()
        if queries.ndim == 1:
            query_shape = (1,) * (belief.ndim - 1) + (len(queries),)
            queries = queries.reshape(query_shape).expand(*belief.shape[:-1], -1)
        elif queries.shape == belief.shape[:-1]:
            queries = queries.unsqueeze(-1)
        if queries.shape[:-1] != belief.shape[:-1]:
            raise ValueError(
                f"Action-query prefix {queries.shape[:-1]} does not match "
                f"belief prefix {belief.shape[:-1]}"
            )
        count = queries.shape[-1]
        expanded_belief = belief.unsqueeze(-2).expand(*belief.shape[:-1], count, -1)
        features = self.world_core(
            torch.cat([expanded_belief, self.action_embedding(queries)], dim=-1)
        )
        return {
            "next_hidden": self.world_next_hidden(features),
            "reward": self.world_reward(features).squeeze(-1),
            "done_logit": self.world_done(features).squeeze(-1),
            "uncertainty": F.softplus(
                self.world_log_variance(features).squeeze(-1)
            ),
        }

    @torch.no_grad()
    def ema_update(self, rate: float = 0.99) -> None:
        for target, source in zip(
            self.target_critic.parameters(), self.critic.parameters()
        ):
            target.mul_(rate).add_(source, alpha=1.0 - rate)

    @torch.no_grad()
    def act(
        self,
        observation: Mapping[str, Any],
        memory: RecurrentMemory | None,
        deterministic: bool = False,
        device: torch.device | None = None,
        action_support: Tensor | None = None,
    ) -> tuple[int, RecurrentMemory]:
        device = device or next(self.parameters()).device
        if memory is None:
            memory = self.initial_memory(1, device)
        tensors = observation_to_tensors(observation, device)
        history = {
            **tensors,
            "prev_actions": memory.prev_action[:, None],
            "prev_rewards": memory.prev_reward[:, None],
        }
        belief, new_hidden = self.encode_history(history, memory.hidden)
        logits = self.forward_actor(belief)[:, -1]
        if action_support is not None:
            support = action_support.to(device=device, dtype=torch.bool).reshape(-1)
            if support.numel() != self.action_dim:
                raise ValueError(
                    f"Expected {self.action_dim} action-support entries, "
                    f"received {support.numel()}"
                )
            if not bool(support.any()):
                raise ValueError("At least one action must be supported")
            logits = logits.masked_fill(~support.unsqueeze(0), -torch.inf)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = torch.distributions.Categorical(logits=logits).sample()
        updated = RecurrentMemory(
            hidden=new_hidden,
            prev_action=action,
            prev_reward=torch.zeros_like(memory.prev_reward),
        )
        return int(action.item()), updated


class DecisionOrderWorldHead(nn.Module):
    """One independently initialized action-query world member."""

    def __init__(self, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.action_embedding = nn.Embedding(action_dim, 12)
        self.core = nn.Sequential(
            nn.Linear(hidden_dim + 12, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.next_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.reward = nn.Linear(hidden_dim, 1)
        self.done = nn.Linear(hidden_dim, 1)

    def forward(self, belief: Tensor, action_queries: Tensor) -> dict[str, Tensor]:
        queries = action_queries.long()
        if queries.ndim == 1:
            query_shape = (1,) * (belief.ndim - 1) + (len(queries),)
            queries = queries.reshape(query_shape).expand(*belief.shape[:-1], -1)
        elif queries.shape == belief.shape[:-1]:
            queries = queries.unsqueeze(-1)
        if queries.shape[:-1] != belief.shape[:-1]:
            raise ValueError(
                f"Action-query prefix {queries.shape[:-1]} does not match "
                f"belief prefix {belief.shape[:-1]}"
            )
        count = queries.shape[-1]
        expanded = belief.unsqueeze(-2).expand(*belief.shape[:-1], count, -1)
        features = self.core(
            torch.cat([expanded, self.action_embedding(queries)], dim=-1)
        )
        return {
            "next_hidden": self.next_hidden(features),
            "reward": self.reward(features).squeeze(-1),
            "done_logit": self.done(features).squeeze(-1),
        }


class DecisionOrderWorldPolicy(ParallelWorldPolicy):
    """Actor plus an ensemble that estimates policy-relevant action gaps.

    The ensemble intervals in this pilot are empirical disagreement bounds,
    not calibrated confidence certificates. Counterfactual branch supervision
    is deliberately left for the forkable-simulator extension.
    """

    def __init__(
        self,
        action_dim: int = ACTION_DIM,
        latent_dim: int = 64,
        hidden_dim: int = 96,
        ensemble_size: int = 3,
    ) -> None:
        super().__init__(action_dim, latent_dim, hidden_dim)
        if ensemble_size < 2:
            raise ValueError("Decision-order world needs at least two members")
        self.world_members = nn.ModuleList(
            DecisionOrderWorldHead(action_dim, hidden_dim)
            for _ in range(ensemble_size)
        )

    def forward_world_members(
        self, belief: Tensor, action_queries: Tensor
    ) -> dict[str, Tensor]:
        self.world_forward_calls += 1
        outputs = [member(belief, action_queries) for member in self.world_members]
        return {
            name: torch.stack([output[name] for output in outputs], dim=0)
            for name in outputs[0]
        }

    def forward_world(
        self,
        history: Mapping[str, Tensor] | Tensor,
        action_queries: Tensor,
        hidden: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if isinstance(history, Tensor):
            belief = history
        else:
            belief, _ = self.encode_history(history, hidden)
        members = self.forward_world_members(belief, action_queries)
        reward_std = members["reward"].std(dim=0, unbiased=False)
        latent_std = members["next_hidden"].std(dim=0, unbiased=False).mean(-1)
        return {
            "next_hidden": members["next_hidden"].mean(dim=0),
            "reward": members["reward"].mean(dim=0),
            "done_logit": members["done_logit"].mean(dim=0),
            "uncertainty": reward_std + latent_std,
        }


def observation_to_tensors(
    observation: Mapping[str, Any], device: torch.device
) -> dict[str, Tensor]:
    mission = mission_bytes([str(observation["mission"])])
    return {
        "image": torch.as_tensor(
            np.asarray(observation["image"])[None, None], device=device
        ),
        "direction": torch.as_tensor(
            [[int(observation["direction"])]], device=device
        ),
        "mission": torch.as_tensor(mission[:, None], device=device),
    }


def masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def bootstrap_target(
    rewards: Tensor, terminated: Tensor, next_values: Tensor, gamma: float
) -> Tensor:
    """Bootstrap through time-limit truncation, but never true termination."""
    return rewards + gamma * (1.0 - terminated) * next_values


def demonstration_replay_loss(
    model: ParallelWorldPolicy,
    batch: Mapping[str, Tensor],
    action_support: Tensor | None = None,
) -> Tensor:
    """Keep the online policy anchored to expert actions."""
    history = {
        "image": batch["image"],
        "direction": batch["direction"],
        "mission": batch["mission"],
        "prev_actions": batch["prev_actions"],
        "prev_rewards": batch["prev_rewards"],
    }
    beliefs, _ = model.encode_history(history)
    logits = model.forward_actor(beliefs[:, :-1])
    if action_support is not None:
        support = action_support.to(logits.device).bool()
        support_shape = (1,) * (logits.ndim - 1) + (-1,)
        logits = logits.masked_fill(~support.reshape(support_shape), -torch.inf)
    per_step = F.cross_entropy(
        logits.reshape(-1, model.action_dim),
        batch["actions"].reshape(-1),
        reduction="none",
    ).reshape_as(batch["mask"])
    return masked_mean(per_step, batch["mask"])


def decision_loss(
    model: ParallelWorldPolicy,
    belief: Tensor,
    actor_logits: Tensor,
    mask: Tensor,
    action_support: Tensor,
    gamma: float = 0.99,
    uncertainty_threshold: float = 1.0,
    temperature: float = 0.5,
    use_gate: bool = True,
    respect_support: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Bidirectional consistency, anchored by separate real-transition losses."""
    queries = torch.arange(model.action_dim, device=belief.device)
    world = model.forward_world(belief, queries)
    next_value = model.target_critic(world["next_hidden"]).squeeze(-1)
    q_world = world["reward"] + gamma * (
        1.0 - torch.sigmoid(world["done_logit"])
    ) * next_value
    support = action_support.to(belief.device).bool()
    if not respect_support:
        support = torch.ones_like(support)
    shape = (1,) * (q_world.ndim - 1) + (model.action_dim,)
    supported = support.reshape(shape)
    masked_q = q_world.masked_fill(~supported, -1e9)
    masked_logits = actor_logits.masked_fill(~supported, -1e9)
    world_log_prob = F.log_softmax(masked_q / temperature, dim=-1)
    actor_log_prob = F.log_softmax(masked_logits, dim=-1)
    world_prob = world_log_prob.exp()
    actor_prob = actor_log_prob.exp()
    actor_term = (
        world_prob.detach() * (world_log_prob.detach() - actor_log_prob)
    ).sum(dim=-1)
    world_term = (
        actor_prob.detach() * (actor_log_prob.detach() - world_log_prob)
    ).sum(dim=-1)
    confidence = torch.sigmoid(
        (uncertainty_threshold - world["uncertainty"]) / 0.1
    )
    confidence = (
        confidence.masked_fill(~supported, 0.0).sum(dim=-1)
        / supported.float().sum(dim=-1).clamp_min(1.0)
    ).detach()
    gate = confidence if use_gate else torch.ones_like(confidence)
    loss = masked_mean(gate * (actor_term + world_term), mask)
    metrics = {
        "decision_actor": masked_mean(gate * actor_term, mask).detach(),
        "decision_world": masked_mean(gate * world_term, mask).detach(),
        "gate_rate": masked_mean(gate, mask).detach(),
        "world_q_mean": masked_mean(q_world.mean(dim=-1), mask).detach(),
    }
    return loss, metrics


METHODS = (
    "policy_only",
    "two_heads_uncoupled",
    "two_heads_naive_KL",
    "ours_full",
    "ours_no_gate",
    "sdo_pilot",
    "pairwise_query_control",
    "pairwise_sdo",
)


def method_uses_world(method: str) -> bool:
    return method != "policy_only"


def method_uses_decision(method: str) -> bool:
    return method in {"two_heads_naive_KL", "ours_full", "ours_no_gate"}


def method_uses_gate(method: str) -> bool:
    return method == "ours_full"


def method_uses_sdo(method: str) -> bool:
    return method in {"sdo_pilot", "pairwise_query_control", "pairwise_sdo"}


def method_collects_paired_gaps(method: str) -> bool:
    return method in {"pairwise_query_control", "pairwise_sdo"}


def method_uses_paired_gap_loss(method: str) -> bool:
    return method == "pairwise_sdo"


def make_model(method: str) -> ParallelWorldPolicy:
    if method_uses_sdo(method):
        return DecisionOrderWorldPolicy()
    return ParallelWorldPolicy()


def prediction_loss(
    prediction: Mapping[str, Tensor],
    next_hidden_target: Tensor,
    rewards: Tensor,
    terminated: Tensor,
    mask: Tensor,
) -> tuple[Tensor, dict[str, Tensor]]:
    predicted_hidden = prediction["next_hidden"].squeeze(-2)
    predicted_reward = prediction["reward"].squeeze(-1)
    predicted_done = prediction["done_logit"].squeeze(-1)
    predicted_uncertainty = prediction["uncertainty"].squeeze(-1)
    latent_error = (predicted_hidden - next_hidden_target.detach()).pow(2).mean(-1)
    latent = masked_mean(latent_error, mask)
    reward = masked_mean((predicted_reward - rewards).pow(2), mask)
    done = masked_mean(
        F.binary_cross_entropy_with_logits(
            predicted_done, terminated, reduction="none"
        ),
        mask,
    )
    uncertainty = masked_mean(
        (predicted_uncertainty - latent_error.detach()).abs(), mask
    )
    total = latent + reward + 0.2 * done + 0.05 * uncertainty
    return total, {
        "world_latent": latent.detach(),
        "world_reward": reward.detach(),
        "world_done": done.detach(),
        "uncertainty_proxy_error": uncertainty.detach(),
    }


def ensemble_prediction_loss(
    predictions: Mapping[str, Tensor],
    next_hidden_target: Tensor,
    rewards: Tensor,
    terminated: Tensor,
    mask: Tensor,
    episode_weights: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Train members with optional whole-episode bootstrap resampling."""
    predicted_hidden = predictions["next_hidden"].squeeze(-2)
    predicted_reward = predictions["reward"].squeeze(-1)
    predicted_done = predictions["done_logit"].squeeze(-1)
    target_hidden = next_hidden_target.detach().unsqueeze(0)
    target_reward = rewards.unsqueeze(0)
    target_done = terminated.unsqueeze(0)
    member_mask = mask.unsqueeze(0).expand_as(predicted_reward)
    if episode_weights is not None:
        expected = (predicted_reward.shape[0], predicted_reward.shape[1])
        if tuple(episode_weights.shape) != expected:
            raise ValueError(
                "Expected ensemble episode weights with shape "
                f"{expected}, received {tuple(episode_weights.shape)}"
            )
        member_mask = member_mask * episode_weights.to(mask.device).unsqueeze(-1)
    latent = masked_mean(
        (predicted_hidden - target_hidden).pow(2).mean(-1), member_mask
    )
    reward = masked_mean(
        (predicted_reward - target_reward).pow(2), member_mask
    )
    done = masked_mean(
        F.binary_cross_entropy_with_logits(
            predicted_done, target_done.expand_as(predicted_done), reduction="none"
        ),
        member_mask,
    )
    disagreement = predictions["reward"].std(
        dim=0, unbiased=False
    ).squeeze(-1) + predictions["next_hidden"].std(
        dim=0, unbiased=False
    ).mean(-1).squeeze(-1)
    total = latent + reward + 0.2 * done
    return total, {
        "world_latent": latent.detach(),
        "world_reward": reward.detach(),
        "world_done": done.detach(),
        "world_ensemble_disagreement": masked_mean(
            disagreement, mask
        ).detach(),
    }


def evidence_transport(
    reference_logits: Tensor,
    q_members: Tensor,
    action_support: Tensor,
    beta: float = DEFAULT_SDO_BETA,
    rho: float = DEFAULT_SDO_RHO,
    margin: float = DEFAULT_SDO_MARGIN,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Move limited mass only along ensemble-supported action improvements.

    `q_members` has shape [ensemble, ..., action]. Its disagreement lower
    bound is an empirical pilot signal, not a finite-sample confidence bound.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError("sdo_rho must be between zero and one")
    support = action_support.to(reference_logits.device).bool()
    support_shape = (1,) * (reference_logits.ndim - 1) + (-1,)
    supported = support.reshape(support_shape)
    masked_reference = reference_logits.masked_fill(~supported, -torch.inf)
    reference_probability = F.softmax(masked_reference, dim=-1)

    detached_q = q_members.detach()
    # [member, ..., destination, source] = Q(destination) - Q(source)
    gaps = detached_q.unsqueeze(-1) - detached_q.unsqueeze(-2)
    lower = gaps.mean(dim=0) - beta * gaps.std(dim=0, unbiased=False)
    pair_support = support[:, None] & support[None, :]
    diagonal = torch.eye(
        len(support), dtype=torch.bool, device=reference_logits.device
    )
    pair_shape = (1,) * (lower.ndim - 2) + pair_support.shape
    valid_pairs = (pair_support & ~diagonal).reshape(pair_shape)
    lower = lower.masked_fill(~valid_pairs, -torch.inf)
    best_lower, destinations = lower.max(dim=-2)
    eligible = best_lower > margin

    # The transport LP has one capacity p_b per source and a single mass
    # budget rho. Once the best destination for each source is known, sorting
    # sources by their certified gain solves it exactly. Do not spread mass
    # proportionally: that can spend budget on a weaker edge first.
    action_count = reference_probability.shape[-1]
    flat_probability = reference_probability.reshape(-1, action_count)
    flat_gain = best_lower.reshape(-1, action_count)
    flat_eligible = eligible.reshape(-1, action_count)
    flat_moved = torch.zeros_like(flat_probability)
    for row in range(flat_probability.shape[0]):
        remaining = float(rho)
        order = torch.argsort(flat_gain[row], descending=True)
        for source_tensor in order:
            source = int(source_tensor.item())
            if remaining <= 0.0 or not bool(flat_eligible[row, source]):
                continue
            amount = min(float(flat_probability[row, source]), remaining)
            flat_moved[row, source] = amount
            remaining -= amount
    moved = flat_moved.reshape_as(reference_probability)
    teacher = reference_probability - moved
    teacher = teacher.scatter_add(-1, destinations, moved).detach()
    lower_gain = (moved * best_lower.masked_fill(~eligible, 0.0)).sum(dim=-1)
    metrics = {
        "sdo_transport_mass": moved.sum(dim=-1).detach(),
        "sdo_evidence_source_rate": eligible.float().mean(dim=-1).detach(),
        "sdo_best_lower_gap": best_lower.masked_fill(~eligible, 0.0).max(dim=-1).values.detach(),
        "sdo_lower_bound_surrogate_gain": lower_gain.detach(),
    }
    return teacher, metrics


def decision_order_loss(
    model: DecisionOrderWorldPolicy,
    reference_model: ParallelWorldPolicy,
    actor_logits: Tensor,
    reference_belief: Tensor,
    mask: Tensor,
    action_support: Tensor,
    gamma: float = 0.99,
    beta: float = DEFAULT_SDO_BETA,
    rho: float = DEFAULT_SDO_RHO,
    margin: float = DEFAULT_SDO_MARGIN,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Fit the actor to a conservative one-way edit of a frozen policy."""
    with torch.no_grad():
        reference_logits = reference_model.forward_actor(reference_belief)
        queries = torch.arange(model.action_dim, device=actor_logits.device)
        world = model.forward_world_members(reference_belief, queries)
        next_values = reference_model.target_critic(
            world["next_hidden"]
        ).squeeze(-1)
        q_members = world["reward"] + gamma * (
            1.0 - torch.sigmoid(world["done_logit"])
        ) * next_values
        teacher, transport_metrics = evidence_transport(
            reference_logits, q_members, action_support, beta, rho, margin
        )
    support = action_support.to(actor_logits.device).bool()
    support_shape = (1,) * (actor_logits.ndim - 1) + (-1,)
    actor_log_probability = F.log_softmax(
        actor_logits.masked_fill(~support.reshape(support_shape), -torch.inf),
        dim=-1,
    )
    actor_log_probability = actor_log_probability.masked_fill(
        ~support.reshape(support_shape), 0.0
    )
    per_step = -(teacher * actor_log_probability).sum(dim=-1)
    loss = masked_mean(per_step, mask)
    return loss, {
        name: masked_mean(value, mask).detach()
        for name, value in transport_metrics.items()
    }


def paired_gap_supervision_loss(
    model: DecisionOrderWorldPolicy,
    reference_model: ParallelWorldPolicy,
    batch: Mapping[str, Tensor],
    gamma: float = 0.99,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Fit same-member action gaps to paired simulator-return differences."""
    belief = batch["gap_reference_beliefs"].detach()
    queries = torch.stack(
        [batch["gap_actions_a"], batch["gap_actions_b"]], dim=-1
    )
    members = model.forward_world_members(belief, queries)
    with torch.no_grad():
        continuation = reference_model.target_critic(
            members["next_hidden"]
        ).squeeze(-1)
    q_members = members["reward"] + gamma * (
        1.0 - torch.sigmoid(members["done_logit"])
    ) * continuation
    predicted_gap = q_members[..., 0] - q_members[..., 1]
    target_gap = batch["gap_targets"].unsqueeze(0).expand_as(predicted_gap)
    weights = batch.get("gap_member_weights")
    if weights is None:
        weights = torch.ones_like(predicted_gap)
    per_query = F.smooth_l1_loss(
        predicted_gap, target_gap, reduction="none"
    )
    loss = masked_mean(per_query, weights)
    mean_gap = predicted_gap.mean(dim=0)
    target = batch["gap_targets"]
    sign_correct = ((mean_gap > 0) == (target > 0)).float()
    nonzero = (target != 0).float()
    sign_accuracy = masked_mean(sign_correct, nonzero)
    return loss, {
        "paired_gap_loss": loss.detach(),
        "paired_gap_rmse": torch.sqrt(
            (mean_gap.detach() - target).pow(2).mean()
        ),
        "paired_gap_sign_accuracy": sign_accuracy.detach(),
        "paired_gap_disagreement": predicted_gap.std(
            dim=0, unbiased=False
        ).mean().detach(),
        "paired_gap_queries": torch.as_tensor(
            float(len(target)), device=target.device
        ),
    }


def offline_loss(
    model: ParallelWorldPolicy,
    batch: Mapping[str, Tensor],
    method: str,
    action_support: Tensor,
    gamma: float = 0.99,
    uncertainty_threshold: float = 1.0,
    reference_model: ParallelWorldPolicy | None = None,
    sdo_beta: float = DEFAULT_SDO_BETA,
    sdo_rho: float = DEFAULT_SDO_RHO,
    sdo_margin: float = DEFAULT_SDO_MARGIN,
    sdo_weight: float = DEFAULT_SDO_WEIGHT,
) -> tuple[Tensor, dict[str, float]]:
    history = {
        "image": batch["image"],
        "direction": batch["direction"],
        "mission": batch["mission"],
        "prev_actions": batch["prev_actions"],
        "prev_rewards": batch["prev_rewards"],
    }
    beliefs, _ = model.encode_history(history)
    current, following = beliefs[:, :-1], beliefs[:, 1:]
    logits, values = model.actor_value(current)
    mask = batch["mask"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    terminated = batch["terminated"]
    with torch.no_grad():
        next_values = model.target_critic(following).squeeze(-1)
        value_target = bootstrap_target(rewards, terminated, next_values, gamma)
    behavior_cloning = masked_mean(
        F.cross_entropy(
            logits.masked_fill(
                ~action_support.to(logits.device).bool().reshape(
                    (1,) * (logits.ndim - 1) + (-1,)
                ),
                -torch.inf,
            ).reshape(-1, model.action_dim),
            actions.reshape(-1),
            reduction="none",
        ).reshape_as(mask),
        mask,
    )
    value_loss = masked_mean((values - value_target).pow(2), mask)
    total = behavior_cloning + 0.5 * value_loss
    tensor_metrics: dict[str, Tensor] = {
        "bc": behavior_cloning.detach(),
        "value": value_loss.detach(),
    }
    if method_uses_world(method):
        world_current, world_following = current, following
        if reference_model is not None:
            with torch.no_grad():
                reference_beliefs, _ = reference_model.encode_history(history)
                world_current = reference_beliefs[:, :-1]
                world_following = reference_beliefs[:, 1:]
        if isinstance(model, DecisionOrderWorldPolicy):
            actual_members = model.forward_world_members(
                world_current, actions.unsqueeze(-1)
            )
            world_loss, world_metrics = ensemble_prediction_loss(
                actual_members,
                world_following,
                rewards,
                terminated,
                mask,
                batch.get("ensemble_episode_weights"),
            )
        else:
            actual_world = model.forward_world(current, actions.unsqueeze(-1))
            world_loss, world_metrics = prediction_loss(
                actual_world, following, rewards, terminated, mask
            )
        total = total + world_loss
        tensor_metrics.update(world_metrics)
    if method_uses_decision(method):
        consistency, consistency_metrics = decision_loss(
            model,
            current,
            logits,
            mask,
            action_support,
            gamma=gamma,
            uncertainty_threshold=uncertainty_threshold,
            use_gate=method_uses_gate(method),
            respect_support=method != "two_heads_naive_KL",
        )
        total = total + 0.1 * consistency
        tensor_metrics.update(consistency_metrics)
    if method_uses_sdo(method):
        if not isinstance(model, DecisionOrderWorldPolicy):
            raise TypeError("sdo_pilot requires DecisionOrderWorldPolicy")
        if reference_model is None:
            raise ValueError("sdo_pilot requires a frozen reference model")
        with torch.no_grad():
            reference_beliefs, _ = reference_model.encode_history(history)
        order_loss, order_metrics = decision_order_loss(
            model,
            reference_model,
            logits,
            reference_beliefs[:, :-1],
            mask,
            action_support,
            gamma=gamma,
            beta=sdo_beta,
            rho=sdo_rho,
            margin=sdo_margin,
        )
        total = total + sdo_weight * order_loss
        tensor_metrics["sdo_loss"] = order_loss.detach()
        tensor_metrics.update(order_metrics)
        if method_uses_paired_gap_loss(method) and "gap_targets" in batch:
            gap_loss, gap_metrics = paired_gap_supervision_loss(
                model, reference_model, batch, gamma=gamma
            )
            total = total + gap_loss * batch.get(
                "gap_loss_weight", torch.tensor(1.0, device=mask.device)
            )
            tensor_metrics.update(gap_metrics)
    tensor_metrics["loss"] = total.detach()
    return total, {name: float(value.cpu()) for name, value in tensor_metrics.items()}


def rollout_to_batch(
    observations: Sequence[Mapping[str, Any]],
    actions: Sequence[int],
    rewards: Sequence[float],
    terminated: Sequence[bool],
    truncated: Sequence[bool],
    device: torch.device,
) -> dict[str, Tensor]:
    steps = len(actions)
    if len(observations) != steps + 1:
        raise ValueError("Online rollout must retain T+1 observations")
    images = np.stack([np.asarray(x["image"], dtype=np.uint8) for x in observations])
    directions = np.asarray([int(x["direction"]) for x in observations])
    missions = mission_bytes([str(x["mission"]) for x in observations])
    previous_actions = np.full(steps + 1, ACTION_DIM, dtype=np.int64)
    previous_rewards = np.zeros(steps + 1, dtype=np.float32)
    if steps:
        previous_actions[1:] = np.asarray(actions)
        previous_rewards[1:] = np.asarray(rewards)
    arrays = {
        "image": images[None],
        "direction": directions[None],
        "mission": missions[None],
        "actions": np.asarray(actions, dtype=np.int64)[None],
        "rewards": np.asarray(rewards, dtype=np.float32)[None],
        "terminated": np.asarray(terminated, dtype=np.float32)[None],
        "truncated": np.asarray(truncated, dtype=np.float32)[None],
        "mask": np.ones((1, steps), dtype=np.float32),
        "prev_actions": previous_actions[None],
        "prev_rewards": previous_rewards[None],
    }
    return {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}


def online_a2c_loss(
    model: ParallelWorldPolicy,
    batch: Mapping[str, Tensor],
    method: str,
    action_support: Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    uncertainty_threshold: float = 1.0,
    reference_model: ParallelWorldPolicy | None = None,
    sdo_beta: float = DEFAULT_SDO_BETA,
    sdo_rho: float = DEFAULT_SDO_RHO,
    sdo_margin: float = DEFAULT_SDO_MARGIN,
    sdo_weight: float = DEFAULT_SDO_WEIGHT,
) -> tuple[Tensor, dict[str, float]]:
    history = {
        "image": batch["image"],
        "direction": batch["direction"],
        "mission": batch["mission"],
        "prev_actions": batch["prev_actions"],
        "prev_rewards": batch["prev_rewards"],
    }
    beliefs, _ = model.encode_history(history)
    current, following = beliefs[:, :-1], beliefs[:, 1:]
    logits, values = model.actor_value(current)
    actions = batch["actions"]
    rewards = batch["rewards"]
    terminated = batch["terminated"]
    truncated = batch["truncated"]
    mask = batch["mask"]
    with torch.no_grad():
        next_values = model.target_critic(following).squeeze(-1)
        deltas = bootstrap_target(rewards, terminated, next_values, gamma) - values
        advantages = torch.zeros_like(deltas)
        accumulator = torch.zeros(deltas.shape[0], device=deltas.device)
        for index in range(deltas.shape[1] - 1, -1, -1):
            boundary = torch.maximum(
                terminated[:, index], truncated[:, index]
            )
            accumulator = deltas[:, index] + (
                gamma * gae_lambda * (1.0 - boundary) * accumulator
            )
            advantages[:, index] = accumulator
        returns = advantages + values
    support = action_support.to(logits.device).bool()
    support_shape = (1,) * (logits.ndim - 1) + (-1,)
    policy_logits = logits.masked_fill(~support.reshape(support_shape), -torch.inf)
    distribution = torch.distributions.Categorical(logits=policy_logits)
    actor = -masked_mean(distribution.log_prob(actions) * advantages, mask)
    critic = masked_mean((values - returns).pow(2), mask)
    entropy = masked_mean(distribution.entropy(), mask)
    total = actor + 0.5 * critic - 0.01 * entropy
    tensor_metrics: dict[str, Tensor] = {
        "a2c_actor": actor.detach(),
        "a2c_value": critic.detach(),
        "entropy": entropy.detach(),
    }
    if method_uses_world(method):
        world_current, world_following = current, following
        if reference_model is not None:
            with torch.no_grad():
                reference_beliefs, _ = reference_model.encode_history(history)
                world_current = reference_beliefs[:, :-1]
                world_following = reference_beliefs[:, 1:]
        if isinstance(model, DecisionOrderWorldPolicy):
            actual_members = model.forward_world_members(
                world_current, actions.unsqueeze(-1)
            )
            world_loss, world_metrics = ensemble_prediction_loss(
                actual_members,
                world_following,
                rewards,
                terminated,
                mask,
                batch.get("ensemble_episode_weights"),
            )
        else:
            actual_world = model.forward_world(current, actions.unsqueeze(-1))
            world_loss, world_metrics = prediction_loss(
                actual_world, following, rewards, terminated, mask
            )
        total = total + world_loss
        tensor_metrics.update(world_metrics)
    if method_uses_decision(method):
        consistency, consistency_metrics = decision_loss(
            model,
            current,
            logits,
            mask,
            action_support,
            gamma=gamma,
            uncertainty_threshold=uncertainty_threshold,
            use_gate=method_uses_gate(method),
            respect_support=method != "two_heads_naive_KL",
        )
        total = total + 0.1 * consistency
        tensor_metrics.update(consistency_metrics)
    if method_uses_sdo(method):
        if not isinstance(model, DecisionOrderWorldPolicy):
            raise TypeError("sdo_pilot requires DecisionOrderWorldPolicy")
        if reference_model is None:
            raise ValueError("sdo_pilot requires a frozen reference model")
        with torch.no_grad():
            reference_beliefs, _ = reference_model.encode_history(history)
        order_loss, order_metrics = decision_order_loss(
            model,
            reference_model,
            logits,
            reference_beliefs[:, :-1],
            mask,
            action_support,
            gamma=gamma,
            beta=sdo_beta,
            rho=sdo_rho,
            margin=sdo_margin,
        )
        total = total + sdo_weight * order_loss
        tensor_metrics["sdo_loss"] = order_loss.detach()
        tensor_metrics.update(order_metrics)
        if method_uses_paired_gap_loss(method) and "gap_targets" in batch:
            gap_loss, gap_metrics = paired_gap_supervision_loss(
                model, reference_model, batch, gamma=gamma
            )
            total = total + gap_loss * batch.get(
                "gap_loss_weight", torch.tensor(1.0, device=mask.device)
            )
            tensor_metrics.update(gap_metrics)
    tensor_metrics["loss"] = total.detach()
    return total, {name: float(value.cpu()) for name, value in tensor_metrics.items()}


@torch.no_grad()
def rollout_reference_branch(
    environment: Any,
    reference_model: ParallelWorldPolicy,
    observation: Mapping[str, Any],
    hidden_after_observation: Tensor,
    first_action: int,
    horizon: int,
    gamma: float,
    device: torch.device,
    action_support: Tensor | None,
) -> tuple[float, int]:
    """Force one action, then continue a frozen policy in a cloned simulator."""
    if horizon < 1:
        raise ValueError("Gap rollout horizon must be positive")
    next_observation, reward, terminated, truncated, _ = environment.step(
        int(first_action)
    )
    total = float(reward)
    steps = 1
    memory = RecurrentMemory(
        hidden=hidden_after_observation.detach().clone(),
        prev_action=torch.as_tensor([first_action], device=device),
        prev_reward=torch.as_tensor([float(reward)], device=device),
    )
    while not (terminated or truncated) and steps < horizon:
        action, memory = reference_model.act(
            next_observation,
            memory,
            deterministic=True,
            device=device,
            action_support=action_support,
        )
        next_observation, reward, terminated, truncated, _ = environment.step(action)
        memory.prev_reward.fill_(float(reward))
        total += (gamma**steps) * float(reward)
        steps += 1
    if not terminated:
        final_history = {
            **observation_to_tensors(next_observation, device),
            "prev_actions": memory.prev_action[:, None],
            "prev_rewards": memory.prev_reward[:, None],
        }
        final_belief, _ = reference_model.encode_history(
            final_history, memory.hidden
        )
        continuation = reference_model.target_critic(
            final_belief[:, -1]
        ).squeeze(-1)
        total += (gamma**steps) * float(continuation.item())
    environment.close()
    return total, steps


def collect_online_episode(
    model: ParallelWorldPolicy,
    environment: Any,
    device: torch.device,
    seed: int,
    max_steps: int | None = None,
    action_support: Tensor | None = None,
    reference_model: ParallelWorldPolicy | None = None,
    gap_query_rate: float = 0.0,
    gap_rollout_horizon: int = DEFAULT_GAP_ROLLOUT_HORIZON,
    gap_loss_weight: float = DEFAULT_GAP_WEIGHT,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, Tensor], float, bool]:
    if not 0.0 <= gap_query_rate <= 1.0:
        raise ValueError("gap_query_rate must be between zero and one")
    if gap_query_rate and reference_model is None:
        raise ValueError("Paired gap queries require a frozen reference model")
    rng = rng or np.random.default_rng(seed + 991)
    observation, _ = environment.reset(seed=seed)
    observations = [observation]
    actions: list[int] = []
    rewards: list[float] = []
    terminations: list[bool] = []
    truncations: list[bool] = []
    memory: RecurrentMemory | None = None
    reference_memory: RecurrentMemory | None = None
    gap_beliefs: list[Tensor] = []
    gap_actions_a: list[int] = []
    gap_actions_b: list[int] = []
    gap_targets: list[float] = []
    gap_branch_steps = 0
    while True:
        reference_belief: Tensor | None = None
        reference_hidden: Tensor | None = None
        if reference_model is not None:
            if reference_memory is None:
                reference_memory = reference_model.initial_memory(1, device)
            reference_history = {
                **observation_to_tensors(observation, device),
                "prev_actions": reference_memory.prev_action[:, None],
                "prev_rewards": reference_memory.prev_reward[:, None],
            }
            with torch.no_grad():
                encoded, reference_hidden = reference_model.encode_history(
                    reference_history, reference_memory.hidden
                )
                reference_belief = encoded[:, -1]
        action, memory = model.act(
            observation,
            memory,
            deterministic=False,
            device=device,
            action_support=action_support,
        )
        if (
            gap_query_rate
            and reference_belief is not None
            and reference_hidden is not None
            and rng.random() < gap_query_rate
        ):
            support = (
                torch.ones(model.action_dim, dtype=torch.bool)
                if action_support is None
                else action_support.detach().cpu().bool()
            )
            alternatives = [
                int(candidate)
                for candidate in torch.nonzero(support, as_tuple=False).flatten()
                if int(candidate) != action
            ]
            if alternatives:
                alternative = int(rng.choice(alternatives))
                branch_a = copy.deepcopy(environment)
                branch_b = copy.deepcopy(environment)
                return_a, steps_a = rollout_reference_branch(
                    branch_a,
                    reference_model,
                    observation,
                    reference_hidden,
                    alternative,
                    gap_rollout_horizon,
                    0.99,
                    device,
                    action_support,
                )
                return_b, steps_b = rollout_reference_branch(
                    branch_b,
                    reference_model,
                    observation,
                    reference_hidden,
                    action,
                    gap_rollout_horizon,
                    0.99,
                    device,
                    action_support,
                )
                gap_beliefs.append(reference_belief.squeeze(0).detach())
                gap_actions_a.append(alternative)
                gap_actions_b.append(action)
                gap_targets.append(return_a - return_b)
                gap_branch_steps += steps_a + steps_b
        observation, reward, terminated, truncated, _ = environment.step(action)
        memory.prev_reward.fill_(float(reward))
        if reference_model is not None and reference_hidden is not None:
            reference_memory = RecurrentMemory(
                hidden=reference_hidden,
                prev_action=torch.as_tensor([action], device=device),
                prev_reward=torch.as_tensor([float(reward)], device=device),
            )
        observations.append(observation)
        actions.append(action)
        rewards.append(float(reward))
        terminations.append(bool(terminated))
        budget_truncated = (
            max_steps is not None
            and len(actions) >= max_steps
            and not terminated
            and not truncated
        )
        truncations.append(bool(truncated or budget_truncated))
        if terminated or truncated or budget_truncated:
            break
    batch = rollout_to_batch(
        observations, actions, rewards, terminations, truncations, device
    )
    batch["gap_branch_steps"] = torch.as_tensor(
        float(gap_branch_steps), device=device
    )
    if gap_targets:
        batch["gap_reference_beliefs"] = torch.stack(gap_beliefs)
        batch["gap_actions_a"] = torch.as_tensor(
            gap_actions_a, dtype=torch.long, device=device
        )
        batch["gap_actions_b"] = torch.as_tensor(
            gap_actions_b, dtype=torch.long, device=device
        )
        batch["gap_targets"] = torch.as_tensor(
            gap_targets, dtype=torch.float32, device=device
        )
        batch["gap_loss_weight"] = torch.as_tensor(
            gap_loss_weight, dtype=torch.float32, device=device
        )
        if isinstance(model, DecisionOrderWorldPolicy):
            query_weights = rng.poisson(
                1.0, size=(len(model.world_members), len(gap_targets))
            ).astype(np.float32)
            for member in range(len(model.world_members)):
                if not np.any(query_weights[member]):
                    query_weights[member, int(rng.integers(0, len(gap_targets)))] = 1.0
            batch["gap_member_weights"] = torch.as_tensor(
                query_weights, device=device
            )
    return batch, float(sum(rewards)), bool(sum(rewards) > 0.0)


def make_keycorridor_environment() -> Any:
    try:
        import gymnasium as gym
        import minigrid  # noqa: F401 - registers ENV_ID
    except ImportError as exc:
        raise RuntimeError(
            "Online RL requires gymnasium==1.2.3 and minigrid==3.1.0"
        ) from exc
    return gym.make(ENV_ID)


@torch.no_grad()
def calibrate_uncertainty_threshold(
    model: ParallelWorldPolicy,
    validation_data: Mapping[str, np.ndarray],
    device: torch.device,
    batch_size: int = 16,
    quantile: float = 0.8,
) -> float:
    """Set the gate from held-out factual transitions, never test data."""
    was_training = model.training
    model.eval()
    values: list[np.ndarray] = []
    indices = list(range(len(validation_data["episode_ids"])))
    for start in range(0, len(indices), batch_size):
        batch = episode_batch(validation_data, indices[start : start + batch_size], device)
        history = {
            "image": batch["image"],
            "direction": batch["direction"],
            "mission": batch["mission"],
            "prev_actions": batch["prev_actions"],
            "prev_rewards": batch["prev_rewards"],
        }
        belief, _ = model.encode_history(history)
        prediction = model.forward_world(
            belief[:, :-1], batch["actions"].unsqueeze(-1)
        )
        uncertainty = prediction["uncertainty"].squeeze(-1)
        valid = batch["mask"].bool()
        values.append(uncertainty[valid].cpu().numpy())
    model.train(was_training)
    if not values:
        raise ValueError("Validation split has no transitions for gate calibration")
    return float(np.quantile(np.concatenate(values), quantile))


def train_model(
    processed_root: Path,
    output_dir: Path,
    method: str,
    seed: int,
    offline_steps: int,
    online_steps: int,
    batch_size: int,
    learning_rate: float,
    device_name: str,
    online_bc_weight: float = DEFAULT_ONLINE_BC_WEIGHT,
    sdo_beta: float = DEFAULT_SDO_BETA,
    sdo_rho: float = DEFAULT_SDO_RHO,
    sdo_margin: float = DEFAULT_SDO_MARGIN,
    sdo_weight: float = DEFAULT_SDO_WEIGHT,
    gap_query_rate: float = DEFAULT_GAP_QUERY_RATE,
    gap_rollout_horizon: int = DEFAULT_GAP_ROLLOUT_HORIZON,
    gap_weight: float = DEFAULT_GAP_WEIGHT,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if offline_steps < 0 or online_steps < 0:
        raise ValueError("Training budgets must be non-negative")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if online_bc_weight < 0.0:
        raise ValueError("online_bc_weight must be non-negative")
    if sdo_beta < 0.0 or sdo_weight < 0.0:
        raise ValueError("SDO beta and weight must be non-negative")
    if not 0.0 <= sdo_rho <= 1.0:
        raise ValueError("SDO rho must be between zero and one")
    if not 0.0 <= gap_query_rate <= 1.0:
        raise ValueError("gap_query_rate must be between zero and one")
    if gap_rollout_horizon < 1 or gap_weight < 0.0:
        raise ValueError("Gap horizon must be positive and gap weight non-negative")
    progress_log(
        "train_start",
        method=method,
        seed=seed,
        device=device_name,
        offline_steps=offline_steps,
        online_steps=online_steps,
        batch_size=batch_size,
        online_bc_weight=online_bc_weight,
        sdo_beta=sdo_beta,
        sdo_rho=sdo_rho,
        sdo_margin=sdo_margin,
        sdo_weight=sdo_weight,
        gap_query_rate=(gap_query_rate if method_collects_paired_gaps(method) else 0.0),
        gap_rollout_horizon=gap_rollout_horizon,
        gap_weight=gap_weight,
    )
    seed_everything(seed)
    device = torch.device(device_name)
    train_data = load_split(
        processed_root / "train" / "keycorridor_expert.npz"
    )
    validation_data = load_split(
        processed_root / "val" / "keycorridor_expert.npz"
    )
    histogram = np.asarray(action_histogram(train_data))
    action_support = torch.as_tensor(histogram > 0, device=device)
    model = make_model(method).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    logs: list[dict[str, Any]] = []
    uncertainty_threshold = 1.0
    warmup_steps = (
        offline_steps // 2
        if method_uses_decision(method) or method_uses_sdo(method)
        else 0
    )
    reference_model: ParallelWorldPolicy | None = None
    model.train()
    for step in range(offline_steps):
        batch = sample_episode_batch(train_data, batch_size, rng, device)
        if isinstance(model, DecisionOrderWorldPolicy):
            batch = attach_episode_bootstrap_weights(
                batch, len(model.world_members), rng
            )
        active_method = (
            "two_heads_uncoupled"
            if (method_uses_decision(method) or method_uses_sdo(method))
            and step < warmup_steps
            else method
        )
        loss, metrics = offline_loss(
            model,
            batch,
            active_method,
            action_support,
            uncertainty_threshold=uncertainty_threshold,
            reference_model=reference_model,
            sdo_beta=sdo_beta,
            sdo_rho=sdo_rho,
            sdo_margin=sdo_margin,
            sdo_weight=sdo_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.ema_update()
        logs.append(
            {
                "phase": (
                    "offline_common_pretrain"
                    if active_method == "two_heads_uncoupled"
                    and active_method != method
                    else "offline_method_train"
                ),
                "step": step + 1,
                "active_method": active_method,
                "uncertainty_threshold": uncertainty_threshold,
                **metrics,
            }
        )
        if should_report_progress(step + 1, offline_steps):
            progress_log(
                "offline_progress",
                method=method,
                seed=seed,
                step=step + 1,
                total_steps=offline_steps,
                percent=round(100.0 * (step + 1) / offline_steps, 1),
                active_method=active_method,
                loss=round(metrics["loss"], 6),
                bc=round(metrics["bc"], 6),
            )
        if (
            method_uses_gate(method)
            and warmup_steps > 0
            and step + 1 == warmup_steps
        ):
            uncertainty_threshold = calibrate_uncertainty_threshold(
                model, validation_data, device
            )
            logs.append(
                {
                    "phase": "validation_gate_calibration",
                    "step": step + 1,
                    "quantile": 0.8,
                    "uncertainty_threshold": uncertainty_threshold,
                }
            )
            progress_log(
                "gate_calibrated",
                method=method,
                seed=seed,
                step=step + 1,
                uncertainty_threshold=uncertainty_threshold,
            )
        if (
            method_uses_sdo(method)
            and warmup_steps > 0
            and step + 1 == warmup_steps
        ):
            reference_model = copy.deepcopy(model).eval()
            for parameter in reference_model.parameters():
                parameter.requires_grad_(False)
            logs.append(
                {
                    "phase": "sdo_reference_snapshot",
                    "step": step + 1,
                    "reference_frozen": True,
                }
            )
            progress_log(
                "sdo_reference_snapshot",
                method=method,
                seed=seed,
                step=step + 1,
            )

    if method_uses_sdo(method) and reference_model is None:
        reference_model = copy.deepcopy(model).eval()
        for parameter in reference_model.parameters():
            parameter.requires_grad_(False)

    returns: list[float] = []
    successes: list[bool] = []
    environment = None
    environment_steps = 0
    online_episode_count = 0
    demonstration_transitions = 0
    counterfactual_branch_steps = 0
    paired_gap_queries = 0
    if online_steps:
        progress_log(
            "online_start",
            method=method,
            seed=seed,
            total_environment_steps=online_steps,
        )
        environment = make_keycorridor_environment()
        online_report_interval = max(1, online_steps // 10)
        next_online_report = online_report_interval
        while environment_steps < online_steps:
            remaining_steps = online_steps - environment_steps
            batch, episode_return, success = collect_online_episode(
                model,
                environment,
                device,
                seed + 10000 + online_episode_count,
                max_steps=remaining_steps,
                action_support=action_support,
                reference_model=(
                    reference_model if method_collects_paired_gaps(method) else None
                ),
                gap_query_rate=(
                    gap_query_rate if method_collects_paired_gaps(method) else 0.0
                ),
                gap_rollout_horizon=gap_rollout_horizon,
                gap_loss_weight=gap_weight,
                rng=rng,
            )
            counterfactual_branch_steps += int(batch["gap_branch_steps"].item())
            paired_gap_queries += int(len(batch.get("gap_targets", [])))
            if isinstance(model, DecisionOrderWorldPolicy):
                batch = attach_episode_bootstrap_weights(
                    batch, len(model.world_members), rng
                )
            loss, metrics = online_a2c_loss(
                model,
                batch,
                method,
                action_support,
                uncertainty_threshold=uncertainty_threshold,
                reference_model=reference_model,
                sdo_beta=sdo_beta,
                sdo_rho=sdo_rho,
                sdo_margin=sdo_margin,
                sdo_weight=sdo_weight,
            )
            online_objective = loss
            if online_bc_weight:
                demonstration_batch = sample_episode_batch(
                    train_data, batch_size, rng, device
                )
                demonstration_bc = demonstration_replay_loss(
                    model, demonstration_batch, action_support
                )
                demonstration_transitions += int(
                    demonstration_batch["mask"].sum().item()
                )
                loss = online_objective + online_bc_weight * demonstration_bc
                metrics["online_objective"] = float(
                    online_objective.detach().cpu()
                )
                metrics["demonstration_bc"] = float(
                    demonstration_bc.detach().cpu()
                )
                metrics["online_bc_weight"] = online_bc_weight
                metrics["loss"] = float(loss.detach().cpu())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.ema_update()
            returns.append(episode_return)
            successes.append(success)
            episode_steps = int(batch["actions"].shape[1])
            environment_steps += episode_steps
            online_episode_count += 1
            logs.append(
                {
                    "phase": "online_recurrent_a2c",
                    "episode": online_episode_count,
                    "episode_steps": episode_steps,
                    "environment_steps_cumulative": environment_steps,
                    "return": episode_return,
                    "success": success,
                    **metrics,
                }
            )
            if (
                online_episode_count == 1
                or environment_steps >= next_online_report
                or environment_steps == online_steps
            ):
                progress_log(
                    "online_progress",
                    method=method,
                    seed=seed,
                    episode=online_episode_count,
                    environment_steps=environment_steps,
                    total_environment_steps=online_steps,
                    percent=round(100.0 * environment_steps / online_steps, 1),
                    episode_return=episode_return,
                    rolling_mean_return=round(float(np.mean(returns[-20:])), 6),
                    rolling_success_rate=round(
                        float(np.mean(successes[-20:])), 6
                    ),
                    demonstration_bc=(
                        round(metrics["demonstration_bc"], 6)
                        if "demonstration_bc" in metrics
                        else None
                    ),
                    loss=round(metrics["loss"], 6),
                )
                while next_online_report <= environment_steps:
                    next_online_report += online_report_interval
    if environment is not None:
        environment.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"{method}_seed{seed}.pt"
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model": model.state_dict(),
            "reference_model": (
                reference_model.state_dict()
                if reference_model is not None
                else None
            ),
            "method": method,
            "seed": seed,
            "action_support": action_support.cpu(),
            "uncertainty_threshold": uncertainty_threshold,
            "training_budget": {
                "offline_steps": offline_steps,
                "offline_optimizer_updates": offline_steps,
                "online_steps_requested": online_steps,
                "environment_steps": environment_steps,
                "online_optimizer_updates": online_episode_count,
                "demonstration_transitions": demonstration_transitions,
                "counterfactual_branch_steps": counterfactual_branch_steps,
                "paired_gap_queries": paired_gap_queries,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "online_bc_weight": online_bc_weight,
                "gap_query_rate": (
                    gap_query_rate if method_collects_paired_gaps(method) else 0.0
                ),
                "gap_rollout_horizon": gap_rollout_horizon,
            },
            "method_config": {
                "sdo_beta": sdo_beta,
                "sdo_rho": sdo_rho,
                "sdo_margin": sdo_margin,
                "sdo_weight": sdo_weight,
                "sdo_evidence": (
                    "episode_bootstrap_gap_ensemble_empirical"
                    if method_uses_sdo(method)
                    else None
                ),
                "transport_solver": (
                    "exact_greedy_for_single_mass_budget"
                    if method_uses_sdo(method)
                    else None
                ),
                "gap_query_rate": (
                    gap_query_rate if method_collects_paired_gaps(method) else 0.0
                ),
                "gap_rollout_horizon": gap_rollout_horizon,
                "gap_weight": gap_weight,
                "counterfactual_evidence": (
                    "cloned_simulator_paired_reference_continuations"
                    if method_collects_paired_gaps(method)
                    else None
                ),
                "paired_gap_loss_enabled": method_uses_paired_gap_loss(method),
            },
            "versions": {
                "torch": str(torch.__version__),
                "numpy": str(np.__version__),
            },
        },
        checkpoint,
    )
    log_path = output_dir / f"{method}_seed{seed}.json"
    summary = {
        "method": method,
        "seed": seed,
        "offline_steps": offline_steps,
        "online_steps_requested": online_steps,
        "online_episodes": online_episode_count,
        "environment_steps": environment_steps,
        "counterfactual_branch_steps": counterfactual_branch_steps,
        "paired_gap_queries": paired_gap_queries,
        "mean_online_return": float(np.mean(returns)) if returns else None,
        "online_success_rate": float(np.mean(successes)) if successes else None,
        "uncertainty_threshold": uncertainty_threshold,
        "checkpoint": str(checkpoint),
        "logs": logs,
    }
    json_dump(log_path, summary)
    progress_log(
        "train_complete",
        method=method,
        seed=seed,
        checkpoint=str(checkpoint),
        environment_steps=environment_steps,
        online_episodes=online_episode_count,
        mean_online_return=summary["mean_online_return"],
        online_success_rate=summary["online_success_rate"],
    )
    return summary


def interquartile_mean(values: Sequence[float]) -> float:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if not len(ordered):
        return float("nan")
    lo = int(np.floor(0.25 * len(ordered)))
    hi = int(np.ceil(0.75 * len(ordered)))
    return float(np.mean(ordered[lo:hi]))


def bootstrap_ci(
    values: Sequence[float],
    seed: int,
    samples: int = 2000,
) -> list[float] | None:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2:
        return None
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        estimates[index] = np.mean(rng.choice(array, size=len(array), replace=True))
    return [
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    ]


@torch.no_grad()
def evaluate_offline_model(
    model: ParallelWorldPolicy,
    data: Mapping[str, np.ndarray],
    method: str,
    action_support: Tensor,
    uncertainty_threshold: float,
    device: torch.device,
    batch_size: int = 16,
    gamma: float = 0.99,
) -> dict[str, Any]:
    model.eval()
    totals = {
        "count": 0.0,
        "bc_nll": 0.0,
        "bc_correct": 0.0,
        "entropy": 0.0,
        "value_squared_error": 0.0,
        "actor_unsupported": 0.0,
    }
    world_totals = {
        "latent_squared_error": 0.0,
        "reward_squared_error": 0.0,
        "done_bce": 0.0,
        "done_brier": 0.0,
        "done_correct": 0.0,
        "done_positive": 0.0,
        "decision_agreement": 0.0,
        "gate_acceptance": 0.0,
    }
    uncertainty_values: list[np.ndarray] = []
    latent_error_values: list[np.ndarray] = []
    indices = list(range(len(data["episode_ids"])))
    support = action_support.to(device).bool()
    for start in range(0, len(indices), batch_size):
        batch = episode_batch(data, indices[start : start + batch_size], device)
        history = {
            "image": batch["image"],
            "direction": batch["direction"],
            "mission": batch["mission"],
            "prev_actions": batch["prev_actions"],
            "prev_rewards": batch["prev_rewards"],
        }
        belief, _ = model.encode_history(history)
        current, following = belief[:, :-1], belief[:, 1:]
        logits, values = model.actor_value(current)
        mask = batch["mask"].bool()
        count = float(mask.sum())
        actions = batch["actions"]
        rewards = batch["rewards"]
        terminated = batch["terminated"]
        next_values = model.target_critic(following).squeeze(-1)
        targets = bootstrap_target(rewards, terminated, next_values, gamma)
        query_mask = support.reshape((1,) * (logits.ndim - 1) + (-1,))
        deployed_logits = logits.masked_fill(~query_mask, -torch.inf)
        nll = F.cross_entropy(
            deployed_logits.reshape(-1, model.action_dim),
            actions.reshape(-1),
            reduction="none",
        ).reshape_as(batch["mask"])
        raw_actor_actions = logits.argmax(dim=-1)
        actor_actions = deployed_logits.argmax(dim=-1)
        totals["count"] += count
        totals["bc_nll"] += float(nll[mask].sum())
        totals["bc_correct"] += float((actor_actions[mask] == actions[mask]).sum())
        totals["entropy"] += float(
            torch.distributions.Categorical(logits=deployed_logits).entropy()[mask].sum()
        )
        totals["value_squared_error"] += float(
            ((values - targets).pow(2)[mask]).sum()
        )
        totals["actor_unsupported"] += float(
            (~support[raw_actor_actions[mask]]).sum()
        )
        if not method_uses_world(method):
            continue
        factual = model.forward_world(current, actions.unsqueeze(-1))
        predicted_hidden = factual["next_hidden"].squeeze(-2)
        predicted_reward = factual["reward"].squeeze(-1)
        predicted_done = factual["done_logit"].squeeze(-1)
        uncertainty = factual["uncertainty"].squeeze(-1)
        latent_error = (predicted_hidden - following).pow(2).mean(dim=-1)
        done_probability = torch.sigmoid(predicted_done)
        world_totals["latent_squared_error"] += float(latent_error[mask].sum())
        world_totals["reward_squared_error"] += float(
            ((predicted_reward - rewards).pow(2)[mask]).sum()
        )
        world_totals["done_bce"] += float(
            F.binary_cross_entropy_with_logits(
                predicted_done[mask], terminated[mask], reduction="sum"
            )
        )
        world_totals["done_brier"] += float(
            ((done_probability - terminated).pow(2)[mask]).sum()
        )
        world_totals["done_correct"] += float(
            ((done_probability[mask] >= 0.5) == terminated[mask].bool()).sum()
        )
        world_totals["done_positive"] += float(terminated[mask].sum())
        world_totals["gate_acceptance"] += float(
            (uncertainty[mask] <= uncertainty_threshold).sum()
        )
        uncertainty_values.append(uncertainty[mask].cpu().numpy())
        latent_error_values.append(latent_error[mask].cpu().numpy())

        queries = torch.arange(model.action_dim, device=device)
        queried = model.forward_world(current, queries)
        q_world = queried["reward"] + gamma * (
            1.0 - torch.sigmoid(queried["done_logit"])
        ) * model.target_critic(queried["next_hidden"]).squeeze(-1)
        world_support = support.reshape((1,) * (q_world.ndim - 1) + (-1,))
        world_action = q_world.masked_fill(~world_support, -1e9).argmax(dim=-1)
        actor_supported = logits.masked_fill(~world_support, -1e9).argmax(dim=-1)
        world_totals["decision_agreement"] += float(
            (world_action[mask] == actor_supported[mask]).sum()
        )

    count = totals.pop("count")
    metrics: dict[str, Any] = {
        "transitions": int(count),
        "episodes": int(len(data["episode_ids"])),
        "bc_nll": totals["bc_nll"] / count,
        "bc_top1_accuracy": totals["bc_correct"] / count,
        "policy_entropy": totals["entropy"] / count,
        "value_rmse": float(np.sqrt(totals["value_squared_error"] / count)),
        "actor_unsupported_rate": totals["actor_unsupported"] / count,
    }
    if method_uses_world(method):
        uncertainty_array = np.concatenate(uncertainty_values)
        latent_array = np.concatenate(latent_error_values)
        correlation = (
            float(np.corrcoef(uncertainty_array, latent_array)[0, 1])
            if np.std(uncertainty_array) > 0 and np.std(latent_array) > 0
            else None
        )
        metrics.update(
            {
                "world_latent_mse": world_totals["latent_squared_error"] / count,
                "world_reward_rmse": float(
                    np.sqrt(world_totals["reward_squared_error"] / count)
                ),
                "world_done_bce": world_totals["done_bce"] / count,
                "world_done_brier": world_totals["done_brier"] / count,
                "world_done_accuracy": world_totals["done_correct"] / count,
                "world_done_prevalence": world_totals["done_positive"] / count,
                "uncertainty_error_correlation": correlation,
                "gate_acceptance_rate": world_totals["gate_acceptance"] / count,
                "decision_agreement_supported": (
                    world_totals["decision_agreement"] / count
                ),
                "counterfactual_accuracy": None,
                "counterfactual_note": (
                    "Not identifiable from expert-only factual transitions."
                ),
            }
        )
    return metrics


@torch.no_grad()
def evaluate_online_model(
    model: ParallelWorldPolicy,
    episodes: int,
    seed: int,
    device: torch.device,
    action_support: Tensor | None = None,
) -> dict[str, Any]:
    if episodes < 1:
        raise ValueError("Evaluation requires at least one online episode")
    model.eval()
    environment = make_keycorridor_environment()
    returns: list[float] = []
    successes: list[bool] = []
    lengths: list[int] = []
    for episode in range(episodes):
        observation, _ = environment.reset(seed=seed + episode)
        memory: RecurrentMemory | None = None
        total = 0.0
        steps = 0
        while True:
            action, memory = model.act(
                observation,
                memory,
                deterministic=True,
                device=device,
                action_support=action_support,
            )
            observation, reward, terminated, truncated, _ = environment.step(action)
            memory.prev_reward.fill_(float(reward))
            total += float(reward)
            steps += 1
            if terminated or truncated:
                break
        returns.append(total)
        successes.append(total > 0.0)
        lengths.append(steps)
        completed = episode + 1
        if should_report_progress(completed, episodes):
            progress_log(
                "online_eval_progress",
                completed_episodes=completed,
                total_episodes=episodes,
                percent=round(100.0 * completed / episodes, 1),
                mean_return=round(float(np.mean(returns)), 6),
                success_rate=round(float(np.mean(successes)), 6),
                mean_length=round(float(np.mean(lengths)), 2),
            )
    environment.close()
    return {
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "return_ci95": bootstrap_ci(returns, seed + 71),
        "return_iqm": interquartile_mean(returns),
        "success_rate": float(np.mean(successes)),
        "success_ci95": bootstrap_ci(
            [float(x) for x in successes], seed + 72
        ),
        "mean_length": float(np.mean(lengths)),
        "returns": returns,
        "successes": successes,
        "lengths": lengths,
    }


def evaluate_model(
    checkpoint: Path,
    processed_root: Path,
    episodes: int,
    seed: int,
    device_name: str,
) -> dict[str, Any]:
    device = torch.device(device_name)
    try:
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
    except pickle.UnpicklingError as exc:
        # Checkpoints produced by an earlier revision stored torch.__version__
        # as TorchVersion. Keep the restricted loader and allowlist only that
        # harmless metadata class; never fall back to arbitrary pickle code.
        if "torch.torch_version.TorchVersion" not in str(exc):
            raise
        from torch.torch_version import TorchVersion

        with torch.serialization.safe_globals([TorchVersion]):
            payload = torch.load(
                checkpoint, map_location=device, weights_only=True
            )
    method = str(payload["method"])
    model = make_model(method).to(device)
    model.load_state_dict(payload["model"])
    support = payload.get(
        "action_support", torch.ones(ACTION_DIM, dtype=torch.bool)
    ).to(device)
    threshold = float(payload.get("uncertainty_threshold", 1.0))
    progress_log(
        "checkpoint_eval_start",
        checkpoint=str(checkpoint),
        method=method,
        training_seed=int(payload["seed"]),
        online_episodes=episodes,
    )
    validation_data = load_split(
        processed_root / "val" / "keycorridor_expert.npz"
    )
    test_data = load_split(
        processed_root / "test" / "keycorridor_expert.npz"
    )
    offline_validation = evaluate_offline_model(
        model, validation_data, method, support, threshold, device
    )
    progress_log(
        "offline_eval_complete",
        method=method,
        training_seed=int(payload["seed"]),
        split="validation",
        bc_top1_accuracy=round(offline_validation["bc_top1_accuracy"], 6),
        bc_nll=round(offline_validation["bc_nll"], 6),
    )
    offline_test = evaluate_offline_model(
        model, test_data, method, support, threshold, device
    )
    progress_log(
        "offline_eval_complete",
        method=method,
        training_seed=int(payload["seed"]),
        split="test",
        bc_top1_accuracy=round(offline_test["bc_top1_accuracy"], 6),
        bc_nll=round(offline_test["bc_nll"], 6),
    )
    online_test = evaluate_online_model(
        model, episodes, seed, device, action_support=support
    )
    progress_log(
        "checkpoint_eval_complete",
        checkpoint=str(checkpoint),
        method=method,
        training_seed=int(payload["seed"]),
        mean_return=online_test["mean_return"],
        success_rate=online_test["success_rate"],
    )
    return {
        "checkpoint": str(checkpoint.resolve()),
        "method": method,
        "training_seed": int(payload["seed"]),
        "training_budget": payload.get("training_budget"),
        "method_config": payload.get("method_config"),
        "uncertainty_threshold": threshold,
        "offline_validation": offline_validation,
        "offline_test": offline_test,
        "online_test": online_test,
        "claims_checked": {
            "core_decision_coupling": (
                method_uses_decision(method) or method_uses_sdo(method)
            ),
            "observation_shift": False,
            "physics_shift": False,
            "note": (
                "This evaluator tests the core KeyCorridor coupling only. "
                "Auxiliary H_obs/H_dyn model training is not yet implemented."
            ),
        },
    }


def _metric_mean(runs: Sequence[Mapping[str, Any]], path: Sequence[str]) -> float:
    values: list[float] = []
    for run in runs:
        value: Any = run
        for key in path:
            value = value[key]
        if value is not None:
            values.append(float(value))
    return float(np.mean(values)) if values else float("nan")


CONFIGURED_BUDGET_FIELDS = (
    "offline_steps",
    "offline_optimizer_updates",
    "online_steps_requested",
    "environment_steps",
    "batch_size",
    "learning_rate",
    "online_bc_weight",
    "gap_query_rate",
    "gap_rollout_horizon",
)


def configured_budget_signature(run: Mapping[str, Any]) -> str:
    """Compare resources fixed before a run, excluding policy-dependent counts."""
    budget = run.get("training_budget") or {}
    configured = {name: budget.get(name) for name in CONFIGURED_BUDGET_FIELDS}
    return json.dumps(configured, sort_keys=True)


def realized_update_signature(run: Mapping[str, Any]) -> str:
    budget = run.get("training_budget") or {}
    realized = {
        "online_optimizer_updates": budget.get("online_optimizer_updates"),
        "demonstration_transitions": budget.get("demonstration_transitions"),
        "counterfactual_branch_steps": budget.get("counterfactual_branch_steps"),
        "paired_gap_queries": budget.get("paired_gap_queries"),
    }
    return json.dumps(realized, sort_keys=True)


def save_evaluation_plot(summary: Mapping[str, Any], path: Path) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib is not installed; JSON/CSV evaluation is complete"
    methods = sorted(summary["methods"])
    returns = [summary["methods"][name]["mean_return"] for name in methods]
    success = [summary["methods"][name]["mean_success_rate"] for name in methods]
    accuracy = [
        summary["methods"][name]["mean_bc_top1_accuracy"] for name in methods
    ]
    figure, axes = plt.subplots(1, 3, figsize=(max(10, len(methods) * 2), 3.8))
    for axis, values, title in zip(
        axes,
        (returns, success, accuracy),
        ("Online return", "Online success", "Offline BC top-1"),
    ):
        axis.bar(range(len(methods)), values)
        axis.set_title(title)
        axis.set_xticks(range(len(methods)), methods, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Matched-budget KeyCorridor evaluation")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return None


def evaluate_suite(
    checkpoints: Sequence[Path],
    processed_root: Path,
    output_dir: Path,
    episodes: int,
    eval_seed: int,
    device_name: str,
) -> dict[str, Any]:
    if not checkpoints:
        raise ValueError("No checkpoints supplied to evaluation suite")
    progress_log(
        "evaluation_suite_start",
        checkpoints=len(checkpoints),
        episodes_per_checkpoint=episodes,
        device=device_name,
    )
    runs: list[dict[str, Any]] = []
    for index, path in enumerate(checkpoints, start=1):
        progress_log(
            "evaluation_checkpoint_start",
            checkpoint_index=index,
            total_checkpoints=len(checkpoints),
            checkpoint=str(path),
        )
        runs.append(
            evaluate_model(path, processed_root, episodes, eval_seed, device_name)
        )
    run_keys = [(run["method"], run["training_seed"]) for run in runs]
    if len(run_keys) != len(set(run_keys)):
        raise ValueError(
            "Each (method, training_seed) pair must have exactly one checkpoint"
        )
    by_method: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_method.setdefault(run["method"], []).append(run)
    method_summary: dict[str, Any] = {}
    for method, method_runs in sorted(by_method.items()):
        seed_returns = [x["online_test"]["mean_return"] for x in method_runs]
        seed_success = [x["online_test"]["success_rate"] for x in method_runs]
        budgets = {configured_budget_signature(x) for x in method_runs}
        realized_updates = {realized_update_signature(x) for x in method_runs}
        method_summary[method] = {
            "runs": len(method_runs),
            "training_seeds": sorted(x["training_seed"] for x in method_runs),
            "matched_budget_within_method": len(budgets) == 1,
            "matched_realized_updates_within_method": len(realized_updates) == 1,
            "training_budget": method_runs[0].get("training_budget"),
            "mean_return": float(np.mean(seed_returns)),
            "return_ci95_across_seeds": bootstrap_ci(
                seed_returns, eval_seed + 501
            ),
            "return_iqm_across_seeds": interquartile_mean(seed_returns),
            "mean_success_rate": float(np.mean(seed_success)),
            "success_ci95_across_seeds": bootstrap_ci(
                seed_success, eval_seed + 502
            ),
            "mean_bc_top1_accuracy": _metric_mean(
                method_runs, ("offline_test", "bc_top1_accuracy")
            ),
            "mean_bc_nll": _metric_mean(
                method_runs, ("offline_test", "bc_nll")
            ),
            "mean_actor_unsupported_rate": _metric_mean(
                method_runs, ("offline_test", "actor_unsupported_rate")
            ),
            "mean_world_reward_rmse": (
                _metric_mean(method_runs, ("offline_test", "world_reward_rmse"))
                if method_uses_world(method)
                else None
            ),
            "mean_world_latent_mse": (
                _metric_mean(method_runs, ("offline_test", "world_latent_mse"))
                if method_uses_world(method)
                else None
            ),
            "mean_decision_agreement_supported": (
                _metric_mean(
                    method_runs,
                    ("offline_test", "decision_agreement_supported"),
                )
                if method_uses_world(method)
                else None
            ),
        }

    budget_signatures = {configured_budget_signature(run) for run in runs}
    realized_update_signatures = {realized_update_signature(run) for run in runs}
    comparisons: dict[str, Any] = {}
    comparison_anchor = next(
        (
            candidate
            for candidate in ("pairwise_sdo", "sdo_pilot", "ours_full")
            if candidate in by_method
        ),
        "ours_full",
    )
    if comparison_anchor in by_method:
        ours = {
            x["training_seed"]: x for x in by_method[comparison_anchor]
        }
        for baseline, baseline_runs in sorted(by_method.items()):
            if baseline == comparison_anchor:
                continue
            other = {x["training_seed"]: x for x in baseline_runs}
            common = sorted(set(ours) & set(other))
            deltas = [
                ours[s]["online_test"]["mean_return"]
                - other[s]["online_test"]["mean_return"]
                for s in common
            ]
            matched_pair_budget = all(
                configured_budget_signature(ours[s])
                == configured_budget_signature(other[s])
                for s in common
            )
            matched_pair_updates = all(
                realized_update_signature(ours[s])
                == realized_update_signature(other[s])
                for s in common
            )
            interval = bootstrap_ci(deltas, eval_seed + 700) if deltas else None
            if not matched_pair_budget:
                verdict = "invalid comparison: training budgets do not match"
            elif len(common) < 3:
                verdict = "inconclusive: fewer than 3 paired training seeds"
            elif interval is not None and interval[0] > 0:
                verdict = f"supports {comparison_anchor} on mean return"
            elif interval is not None and interval[1] < 0:
                verdict = f"negative for {comparison_anchor} on mean return"
            else:
                verdict = "inconclusive: confidence interval crosses zero"
            comparisons[f"{comparison_anchor}_minus_{baseline}"] = {
                "paired_training_seeds": common,
                "matched_training_budget": matched_pair_budget,
                "matched_realized_updates": matched_pair_updates,
                "mean_return_delta": float(np.mean(deltas)) if deltas else None,
                "delta_ci95_across_seeds": interval,
                "verdict": verdict,
            }

    summary: dict[str, Any] = {
        "protocol": {
            "environment": ENV_ID,
            "online_eval_episodes_per_checkpoint": episodes,
            "online_eval_seed_start": eval_seed,
            "deterministic_actor": True,
            "paired_environment_seeds": True,
            "offline_splits": ["val", "test"],
            "confidence_interval": "2,000-sample percentile bootstrap",
            "primary_metric": "online mean return",
            "secondary_metrics": [
                "success rate",
                "return IQM",
                "BC top-1 accuracy",
                "world factual prediction errors",
            ],
            "counterfactual_warning": (
                "Expert data contains factual transitions only; no "
                "counterfactual action-ranking accuracy is claimed."
            ),
        },
        "matched_budget_across_all_runs": len(budget_signatures) == 1,
        "matched_realized_updates_across_all_runs": (
            len(realized_update_signatures) == 1
        ),
        "methods": method_summary,
        "paired_comparisons": comparisons,
        "claim_scope": {
            "core_decision_coupling": (
                "evaluated only for decision-coupled methods"
            ),
            "observation_shift": "not evaluated by this suite",
            "physics_shift": "not evaluated by this suite",
        },
        "runs": runs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_dump(output_dir / "evaluation_runs.json", runs)
    json_dump(output_dir / "evaluation_summary.json", summary)
    with (output_dir / "evaluation_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "method",
            "training_seed",
            "environment_steps",
            "mean_return",
            "success_rate",
            "return_iqm",
            "bc_top1_accuracy",
            "bc_nll",
            "actor_unsupported_rate",
            "world_reward_rmse",
            "world_latent_mse",
            "decision_agreement_supported",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            offline = run["offline_test"]
            online = run["online_test"]
            budget = run.get("training_budget") or {}
            writer.writerow(
                {
                    "method": run["method"],
                    "training_seed": run["training_seed"],
                    "environment_steps": budget.get("environment_steps"),
                    "mean_return": online["mean_return"],
                    "success_rate": online["success_rate"],
                    "return_iqm": online["return_iqm"],
                    "bc_top1_accuracy": offline["bc_top1_accuracy"],
                    "bc_nll": offline["bc_nll"],
                    "actor_unsupported_rate": offline["actor_unsupported_rate"],
                    "world_reward_rmse": offline.get("world_reward_rmse"),
                    "world_latent_mse": offline.get("world_latent_mse"),
                    "decision_agreement_supported": offline.get(
                        "decision_agreement_supported"
                    ),
                }
            )
    plot_warning = save_evaluation_plot(
        summary, output_dir / "evaluation_summary.png"
    )
    if plot_warning:
        summary["plot_warning"] = plot_warning
        json_dump(output_dir / "evaluation_summary.json", summary)
    progress_log(
        "evaluation_suite_complete",
        checkpoints=len(checkpoints),
        output_dir=str(output_dir),
    )
    return summary


def run_study(
    processed_root: Path,
    output_dir: Path,
    methods: Sequence[str],
    seeds: Sequence[int],
    offline_steps: int,
    online_steps: int,
    batch_size: int,
    learning_rate: float,
    eval_episodes: int,
    eval_seed: int,
    device_name: str,
    online_bc_weight: float = DEFAULT_ONLINE_BC_WEIGHT,
    sdo_beta: float = DEFAULT_SDO_BETA,
    sdo_rho: float = DEFAULT_SDO_RHO,
    sdo_margin: float = DEFAULT_SDO_MARGIN,
    sdo_weight: float = DEFAULT_SDO_WEIGHT,
    gap_query_rate: float = DEFAULT_GAP_QUERY_RATE,
    gap_rollout_horizon: int = DEFAULT_GAP_ROLLOUT_HORIZON,
    gap_weight: float = DEFAULT_GAP_WEIGHT,
) -> dict[str, Any]:
    if len(methods) != len(set(methods)):
        raise ValueError("Study methods must be unique")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Study seeds must be unique")
    if not methods or not seeds:
        raise ValueError("Study requires at least one method and one seed")
    total_runs = len(methods) * len(seeds)
    progress_log(
        "study_start",
        methods=list(methods),
        seeds=[int(seed) for seed in seeds],
        total_training_runs=total_runs,
        offline_steps_per_run=offline_steps,
        online_steps_per_run=online_steps,
        eval_episodes_per_checkpoint=eval_episodes,
        online_bc_weight=online_bc_weight,
        sdo_beta=sdo_beta,
        sdo_rho=sdo_rho,
        sdo_margin=sdo_margin,
        sdo_weight=sdo_weight,
        gap_query_rate=gap_query_rate,
        gap_rollout_horizon=gap_rollout_horizon,
        gap_weight=gap_weight,
        device=device_name,
    )
    checkpoints: list[Path] = []
    run_index = 0
    for method in methods:
        for seed in seeds:
            run_index += 1
            progress_log(
                "study_run_start",
                run_index=run_index,
                total_runs=total_runs,
                method=method,
                seed=int(seed),
            )
            result = train_model(
                processed_root,
                output_dir / "checkpoints",
                method,
                int(seed),
                offline_steps,
                online_steps,
                batch_size,
                learning_rate,
                device_name,
                online_bc_weight=online_bc_weight,
                sdo_beta=sdo_beta,
                sdo_rho=sdo_rho,
                sdo_margin=sdo_margin,
                sdo_weight=sdo_weight,
                gap_query_rate=gap_query_rate,
                gap_rollout_horizon=gap_rollout_horizon,
                gap_weight=gap_weight,
            )
            checkpoints.append(Path(result["checkpoint"]))
            progress_log(
                "study_run_complete",
                run_index=run_index,
                total_runs=total_runs,
                method=method,
                seed=int(seed),
                checkpoint=result["checkpoint"],
            )
    progress_log(
        "study_training_complete",
        completed_runs=total_runs,
        evaluation_checkpoints=len(checkpoints),
    )
    return evaluate_suite(
        checkpoints,
        processed_root,
        output_dir / "evaluation",
        eval_episodes,
        eval_seed,
        device_name,
    )


# ---------------------------------------------------------------------------
# Deterministic Kaggle package
# ---------------------------------------------------------------------------


def data_readme() -> str:
    return """# Parallel RL Kaggle data

Primary benchmark

- Dataset: minigrid/BabyAI-KeyCorridorS3R3/optimal-v0
- Source: official Minari/Farama remote dataset
- Content: 1,000 expert episodes and 62,651 transitions
- Split: whole-episode SHA256 ordering, exactly 800/100/100
- Observation: 7 x 7 x 3 symbolic MiniGrid tiles, not RGB pixels
- Action space: Discrete(7)

Schema

Each NPZ stores concatenated episodes. obs_starts and transition_starts locate
episode boundaries. Every episode has T actions/rewards/flags and T+1
observations. terminated and truncated are separate because only termination
blocks value bootstrap.

Auxiliary simulator data

- MiniGrid Memory S11 uses distinct train/val/test seeds; S13Random and
  S17Random are extrapolation-only.
- CartPole uses disjoint gravity/pole-length context sets.
- These files are explicitly exploration or heuristic behavior data, not
  expert offline-RL benchmarks. Stored true physics context is oracle metadata
  and is excluded from predictor inputs.

Research scope

These demonstrations support offline behavior cloning and world-model
pretraining. Policy return must be measured online in the recovered simulator.
The package does not claim that expert-only actions provide reliable labels for
unobserved counterfactual actions.

Notebook usage

Prefer: !python parallel_world_rl.py kaggle-run --input-root README_DATA.md
If this source was pasted into a notebook cell, call main(["selftest"]) or
main(["kaggle-run", "--input-root", "README_DATA.md", "--out", "run", "--smoke"])
explicitly. Jupyter kernel-*.json arguments are ignored safely.

License warning

The downloaded Minari metadata does not declare a dataset-specific license.
The included license files cover the Minari and MiniGrid software. Confirm the
dataset redistribution terms with Farama before making a Kaggle Dataset public.
Local research use and this local ZIP are not a public upload.
"""


def dataset_license_notice() -> str:
    return f"""Dataset notice

Dataset ID: {DATASET_ID}
Source page: https://minari.farama.org/datasets/minigrid/BabyAI-KeyCorridorS3R3/optimal-v0/
Generator: BabyAI expert bot
Author in metadata: Omar G. Younis
Downloaded and checked: {CHECKED_DATE}

The upstream metadata.json contains no explicit dataset-specific license field.
MINARI.txt and MINIGRID.txt are software licenses and must not be interpreted as
legal confirmation of the trajectory dataset's redistribution terms. Before a
public Kaggle upload, obtain or verify the applicable permission from Farama.
"""


def _zip_write_bytes(archive: zipfile.ZipFile, name: str, content: bytes) -> None:
    info = zipfile.ZipInfo(name.replace("\\", "/"), FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content)


def validate_package(zip_path: Path, verify_checksums: bool = True) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP member: {bad}")
        names = set(archive.namelist())
        required = {
            "parallel_world_rl.py",
            "manifest.json",
            "README_DATA.md",
            "data/train/keycorridor_expert.npz",
            "data/val/keycorridor_expert.npz",
            "data/test/keycorridor_expert.npz",
            "LICENSES/MINARI.txt",
            "LICENSES/MINIGRID.txt",
            "LICENSES/DATASET_NOTICE.txt",
        }
        missing = required - names
        if missing:
            raise ValueError(f"Package is missing members: {sorted(missing)}")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("package_version") != PACKAGE_VERSION:
            raise ValueError("Unsupported package version")
        if verify_checksums:
            for name, expected in manifest["package_members"].items():
                actual = hashlib.sha256(archive.read(name)).hexdigest()
                if actual != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        sizes = {
            info.filename: {
                "compressed": int(info.compress_size),
                "uncompressed": int(info.file_size),
            }
            for info in archive.infolist()
        }
    with tempfile.TemporaryDirectory(prefix="parallel_rl_zip_") as temporary:
        extracted = Path(temporary)
        safe_extract_zip(zip_path, extracted)
        batch = load_split(
            extracted / "data" / "train" / "keycorridor_expert.npz"
        )
        if len(batch["episode_ids"]) != 800:
            raise ValueError("Extracted train split does not contain 800 episodes")
        first_lo, first_hi = batch["transition_starts"][:2]
        if int(first_hi - first_lo) <= 0:
            raise ValueError("Could not load a non-empty batch after extraction")
    return {
        "path": str(zip_path.resolve()),
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "members": sizes,
    }


def validate_extracted_package(input_path: Path) -> dict[str, Any]:
    """Validate a Kaggle dataset that has already been expanded by Kaggle."""
    root = input_path.parent if input_path.is_file() else input_path
    root = root.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json under {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("package_version") != PACKAGE_VERSION:
        raise ValueError("Unsupported extracted package version")
    for relative, expected in manifest["package_members"].items():
        member = root / Path(relative)
        if not member.is_file():
            raise FileNotFoundError(f"Missing Kaggle dataset member: {member}")
        if sha256_file(member) != expected:
            raise ValueError(f"Checksum mismatch for extracted member {relative}")
    train = load_split(root / "data" / "train" / "keycorridor_expert.npz")
    if len(train["episode_ids"]) != 800:
        raise ValueError("Extracted Kaggle train split must contain 800 episodes")
    return {
        "input_root": str(root),
        "package_version": manifest["package_version"],
        "verified_members": len(manifest["package_members"]),
        "train_episodes": int(len(train["episode_ids"])),
        "train_transitions": int(len(train["actions"])),
    }


def package_data(
    processed_root: Path,
    zip_path: Path,
    code_path: Path,
    project_root: Path,
) -> dict[str, Any]:
    reports = validate_data(processed_root, strict_counts=True)
    base_manifest = json.loads(
        (processed_root / "manifest.json").read_text(encoding="utf-8")
    )
    # Processed data can outlive the executable package revision. The archive
    # advertises the code/schema contract used to build it, while retaining
    # the original dataset metadata and split checksums below.
    base_manifest["package_version"] = PACKAGE_VERSION
    byte_members: dict[str, bytes] = {
        "parallel_world_rl.py": code_path.read_bytes(),
        "README_DATA.md": data_readme().encode("utf-8"),
        "LICENSES/MINARI.txt": _distribution_license("minari").encode("utf-8"),
        "LICENSES/MINIGRID.txt": _distribution_license("minigrid").encode("utf-8"),
        "LICENSES/DATASET_NOTICE.txt": dataset_license_notice().encode("utf-8"),
    }
    for split_name in ("train", "val", "test"):
        source = processed_root / split_name / "keycorridor_expert.npz"
        byte_members[f"data/{split_name}/keycorridor_expert.npz"] = source.read_bytes()
    auxiliary_root = processed_root / "auxiliary"
    if auxiliary_root.is_dir():
        for source in sorted(auxiliary_root.rglob("*.npz")):
            relative = source.relative_to(processed_root).as_posix()
            byte_members[f"data/{relative}"] = source.read_bytes()
    readme = project_root / "README.md"
    if readme.is_file():
        byte_members["README.md"] = readme.read_bytes()
    docs = project_root / "docs"
    if docs.is_dir():
        for path in sorted(docs.glob("*.md")):
            byte_members[f"docs/{path.name}"] = path.read_bytes()
    audit = project_root / "ICML_LOG_AUDIT_AND_V2.md"
    if audit.is_file():
        byte_members[audit.name] = audit.read_bytes()

    base_manifest["package_members"] = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in sorted(byte_members.items())
    }
    base_manifest["validation"] = {
        "zip_test": "required",
        "safe_extract": "required",
        "load_one_batch": "required",
        "split_reports": reports,
    }
    byte_members["manifest.json"] = (
        json.dumps(base_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_zip = zip_path.with_suffix(zip_path.suffix + ".part")
    with zipfile.ZipFile(
        temporary_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        for name in sorted(byte_members):
            _zip_write_bytes(archive, name, byte_members[name])
    temporary_zip.replace(zip_path)
    return validate_package(zip_path)


# ---------------------------------------------------------------------------
# Built-in tests
# ---------------------------------------------------------------------------


def synthetic_split() -> dict[str, np.ndarray]:
    lengths = [3, 2]
    transitions = sum(lengths)
    observations = transitions + len(lengths)
    return {
        "obs_image": np.zeros((observations, 7, 7, 3), dtype=np.uint8),
        "obs_direction": np.zeros(observations, dtype=np.int8),
        "obs_mission": np.asarray(["open the door"] * observations, dtype="<U256"),
        "actions": np.asarray([0, 1, 2, 1, 2], dtype=np.int64),
        "rewards": np.asarray([0, 0, 1, 0, 0], dtype=np.float32),
        "terminated": np.asarray([0, 0, 1, 0, 0], dtype=np.bool_),
        "truncated": np.asarray([0, 0, 0, 0, 1], dtype=np.bool_),
        "episode_id": np.asarray([10, 10, 10, 20, 20], dtype=np.int32),
        "t": np.asarray([0, 1, 2, 0, 1], dtype=np.int32),
        "episode_ids": np.asarray([10, 20], dtype=np.int32),
        "obs_starts": np.asarray([0, 4, 7], dtype=np.int64),
        "transition_starts": np.asarray([0, 3, 5], dtype=np.int64),
        "source": np.asarray("synthetic_fixture"),
        "env_id": np.asarray(ENV_ID),
        "behavior_policy": np.asarray("fixture"),
    }


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        seed_everything(123)

    def test_split_has_no_episode_leakage(self) -> None:
        split = stable_episode_split(list(range(1000)), seed=7)
        self.assertEqual([len(split[x]) for x in ("train", "val", "test")], [800, 100, 100])
        self.assertFalse(set(split["train"]) & set(split["val"]))
        self.assertFalse(set(split["train"]) & set(split["test"]))
        self.assertFalse(set(split["val"]) & set(split["test"]))

    def test_t_plus_one_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.npz"
            write_deterministic_npz(path, synthetic_split())
            report = validate_split(path)
            self.assertEqual(report["episodes"], 2)
            self.assertEqual(report["transitions"], 5)

    def test_actor_only_does_not_call_world(self) -> None:
        model = ParallelWorldPolicy(hidden_dim=24)
        belief = torch.randn(2, 3, 24)
        calls = model.world_forward_calls
        logits = model.forward_actor(belief)
        self.assertEqual(tuple(logits.shape), (2, 3, ACTION_DIM))
        self.assertEqual(model.world_forward_calls, calls)

    def test_action_queries_ignore_actor_output(self) -> None:
        model = ParallelWorldPolicy(hidden_dim=24)
        belief = torch.randn(2, 24)
        queries = torch.arange(ACTION_DIM)
        before = {
            name: value.detach().clone()
            for name, value in model.forward_world(belief, queries).items()
        }
        with torch.no_grad():
            model.actor.weight.normal_(mean=100.0, std=10.0)
            model.actor.bias.fill_(999.0)
        after = model.forward_world(belief, queries)
        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]), name)

    def test_coupling_gradients_reach_both_branches(self) -> None:
        model = ParallelWorldPolicy(hidden_dim=24)
        belief = torch.randn(2, 3, 24)
        logits = model.forward_actor(belief)
        loss, _ = decision_loss(
            model,
            belief,
            logits,
            torch.ones(2, 3),
            torch.ones(ACTION_DIM, dtype=torch.bool),
            use_gate=False,
        )
        loss.backward()
        self.assertIsNotNone(model.actor.weight.grad)
        self.assertGreater(float(model.actor.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(model.world_reward.weight.grad)
        self.assertGreater(float(model.world_reward.weight.grad.abs().sum()), 0.0)

    def test_evidence_transport_preserves_mass_and_improves_order(self) -> None:
        reference_logits = torch.zeros(1, 3)
        q_members = torch.tensor(
            [
                [[0.0, 1.0, -1.0]],
                [[0.0, 0.8, -0.8]],
                [[0.0, 1.2, -1.2]],
            ]
        )
        teacher, metrics = evidence_transport(
            reference_logits,
            q_members,
            torch.ones(3, dtype=torch.bool),
            beta=1.0,
            rho=0.2,
        )
        reference = F.softmax(reference_logits, dim=-1)
        mean_q = q_members.mean(dim=0)
        self.assertTrue(torch.allclose(teacher.sum(-1), torch.ones(1)))
        self.assertTrue(bool(torch.all(teacher >= 0.0)))
        self.assertGreater(
            float((teacher * mean_q).sum()),
            float((reference * mean_q).sum()),
        )
        self.assertAlmostEqual(float(metrics["sdo_transport_mass"]), 0.2, places=6)

    def test_evidence_transport_spends_budget_on_largest_lower_gap(self) -> None:
        reference_logits = torch.zeros(1, 3)
        q_members = torch.tensor(
            [
                [[3.0, 2.0, 0.0]],
                [[3.0, 2.0, 0.0]],
                [[3.0, 2.0, 0.0]],
            ]
        )
        teacher, metrics = evidence_transport(
            reference_logits,
            q_members,
            torch.ones(3, dtype=torch.bool),
            beta=0.0,
            rho=0.2,
        )
        reference = F.softmax(reference_logits, dim=-1)
        moved_from_sources = reference - teacher
        self.assertAlmostEqual(float(moved_from_sources[0, 2]), 0.2, places=6)
        self.assertAlmostEqual(float(moved_from_sources[0, 1]), 0.0, places=6)
        self.assertAlmostEqual(
            float(metrics["sdo_lower_bound_surrogate_gain"]), 0.6, places=6
        )

    def test_episode_bootstrap_weights_are_member_specific(self) -> None:
        batch = episode_batch(synthetic_split(), [0, 1], torch.device("cpu"))
        weighted = attach_episode_bootstrap_weights(
            batch, ensemble_size=5, rng=np.random.default_rng(9)
        )
        weights = weighted["ensemble_episode_weights"]
        self.assertEqual(tuple(weights.shape), (5, 2))
        self.assertTrue(bool(torch.all(weights.sum(dim=1) > 0)))
        self.assertGreater(len(torch.unique(weights, dim=0)), 1)

    def test_pairwise_query_control_matches_access_without_gap_loss(self) -> None:
        self.assertTrue(method_collects_paired_gaps("pairwise_query_control"))
        self.assertFalse(method_uses_paired_gap_loss("pairwise_query_control"))
        self.assertTrue(method_collects_paired_gaps("pairwise_sdo"))
        self.assertTrue(method_uses_paired_gap_loss("pairwise_sdo"))

    def test_sdo_decision_loss_updates_actor_only(self) -> None:
        model = DecisionOrderWorldPolicy(hidden_dim=24)
        reference = copy.deepcopy(model).eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        actor_belief = torch.randn(2, 3, 24)
        reference_belief = torch.randn(2, 3, 24)
        logits = model.forward_actor(actor_belief)
        loss, _ = decision_order_loss(
            model,
            reference,
            logits,
            reference_belief,
            torch.ones(2, 3),
            torch.ones(ACTION_DIM, dtype=torch.bool),
            beta=0.0,
            rho=0.2,
        )
        loss.backward()
        self.assertGreater(float(model.actor.weight.grad.abs().sum()), 0.0)
        self.assertTrue(
            all(
                parameter.grad is None
                for member in model.world_members
                for parameter in member.parameters()
            )
        )

    def test_paired_gap_supervision_updates_world_only(self) -> None:
        model = DecisionOrderWorldPolicy(hidden_dim=24)
        reference = copy.deepcopy(model).eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        batch = {
            "gap_reference_beliefs": torch.randn(4, 24),
            "gap_actions_a": torch.tensor([0, 1, 2, 0]),
            "gap_actions_b": torch.tensor([1, 2, 0, 2]),
            "gap_targets": torch.tensor([0.3, -0.2, 0.1, 0.4]),
            "gap_member_weights": torch.ones(3, 4),
        }
        loss, metrics = paired_gap_supervision_loss(model, reference, batch)
        loss.backward()
        world_gradient = sum(
            float(parameter.grad.abs().sum())
            for member in model.world_members
            for parameter in member.parameters()
            if parameter.grad is not None
        )
        self.assertGreater(world_gradient, 0.0)
        self.assertIsNone(model.actor.weight.grad)
        self.assertEqual(float(metrics["paired_gap_queries"]), 4.0)

    def test_truncation_bootstraps_but_termination_does_not(self) -> None:
        reward = torch.tensor([1.0, 1.0])
        terminated = torch.tensor([1.0, 0.0])
        next_value = torch.tensor([5.0, 5.0])
        target = bootstrap_target(reward, terminated, next_value, 0.9)
        self.assertTrue(torch.allclose(target, torch.tensor([1.0, 5.5])))

    def test_safe_zip_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "bad.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../escape.txt", b"bad")
            with self.assertRaises(ValueError):
                safe_extract_zip(archive_path, Path(temporary) / "out")

    def test_one_training_step(self) -> None:
        data = synthetic_split()
        model = ParallelWorldPolicy(hidden_dim=24)
        batch = sample_episode_batch(
            data, 2, np.random.default_rng(2), torch.device("cpu")
        )
        support = torch.ones(ACTION_DIM, dtype=torch.bool)
        loss, metrics = offline_loss(model, batch, "ours_full", support)
        loss.backward()
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertGreater(float(model.actor.weight.grad.abs().sum()), 0.0)

    def test_online_objective_masks_unsupported_actions(self) -> None:
        data = synthetic_split()
        model = ParallelWorldPolicy(hidden_dim=24)
        batch = episode_batch(data, [0], torch.device("cpu"))
        support = torch.tensor([True, True, True, False, False, False, False])
        loss, metrics = online_a2c_loss(
            model, batch, "policy_only", support
        )
        loss.backward()
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertEqual(float(model.actor.bias.grad[3:].abs().sum()), 0.0)

    def test_real_environment_step_when_installed(self) -> None:
        try:
            environment = make_keycorridor_environment()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        observation, _ = environment.reset(seed=11)
        result = environment.step(environment.action_space.sample())
        environment.close()
        self.assertIn("image", observation)
        self.assertEqual(len(result), 5)

    def test_online_rollout_respects_exact_step_cap_when_installed(self) -> None:
        try:
            environment = make_keycorridor_environment()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        model = ParallelWorldPolicy(hidden_dim=24)
        batch, _, _ = collect_online_episode(
            model, environment, torch.device("cpu"), seed=12, max_steps=3
        )
        environment.close()
        self.assertEqual(int(batch["actions"].shape[1]), 3)
        self.assertEqual(float(batch["truncated"][0, -1]), 1.0)

    def test_actor_masks_unsupported_actions(self) -> None:
        model = ParallelWorldPolicy(hidden_dim=24)
        with torch.no_grad():
            model.actor.weight.zero_()
            model.actor.bias.zero_()
            model.actor.bias[-1] = 100.0
            model.actor.bias[2] = 50.0
        observation = {
            "image": np.zeros((7, 7, 3), dtype=np.uint8),
            "direction": 0,
            "mission": "open the door",
        }
        support = torch.tensor([True, True, True, True, True, True, False])
        action, _ = model.act(
            observation,
            memory=None,
            deterministic=True,
            device=torch.device("cpu"),
            action_support=support,
        )
        self.assertEqual(action, 2)

    def test_jupyter_kernel_argument_is_not_parsed_as_command(self) -> None:
        notebook_argv = [
            "/root/.local/share/jupyter/runtime/kernel-123456.json"
        ]
        self.assertIsNone(resolve_cli_argv(notebook_argv, notebook=True))
        self.assertEqual(
            resolve_cli_argv(["selftest"], notebook=True), ["selftest"]
        )


def run_selftests(verbosity: int = 2) -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PipelineTests)
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return result.wasSuccessful()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_path_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=Path("data/source/minari"))
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))


def add_sdo_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sdo-beta", type=float, default=DEFAULT_SDO_BETA)
    parser.add_argument("--sdo-rho", type=float, default=DEFAULT_SDO_RHO)
    parser.add_argument("--sdo-margin", type=float, default=DEFAULT_SDO_MARGIN)
    parser.add_argument("--sdo-weight", type=float, default=DEFAULT_SDO_WEIGHT)
    parser.add_argument(
        "--gap-query-rate", type=float, default=DEFAULT_GAP_QUERY_RATE
    )
    parser.add_argument(
        "--gap-rollout-horizon", type=int, default=DEFAULT_GAP_ROLLOUT_HORIZON
    )
    parser.add_argument("--gap-weight", type=float, default=DEFAULT_GAP_WEIGHT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-file recurrent RL plus parallel world-model pilot"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data", help="download and normalize Minari")
    add_path_arguments(prepare)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    prepare.add_argument(
        "--aux-transitions",
        type=int,
        default=20000,
        help="target transitions for each simulator-generated family; 0 disables",
    )

    validate = subparsers.add_parser("validate-data", help="validate schema and splits")
    validate.add_argument("--processed-root", type=Path, default=Path("data/processed"))

    package = subparsers.add_parser("package-data", help="build deterministic Kaggle ZIP")
    package.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    package.add_argument(
        "--zip", type=Path, default=Path("artifacts/parallel_rl_kaggle_v2.zip")
    )

    check_zip = subparsers.add_parser("validate-package", help="validate an existing ZIP")
    check_zip.add_argument(
        "--zip", type=Path, default=Path("artifacts/parallel_rl_kaggle_v2.zip")
    )

    subparsers.add_parser("selftest", help="run built-in unit and integration tests")

    train = subparsers.add_parser("train", help="offline pretrain then online recurrent A2C")
    add_path_arguments(train)
    train.add_argument("--out", type=Path, default=Path("runs/parallel_rl"))
    train.add_argument("--method", choices=METHODS, default="ours_full")
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--offline-steps", type=int, default=200)
    train.add_argument(
        "--online-steps",
        type=int,
        default=20000,
        help="exact simulator transition budget (not episode count)",
    )
    add_sdo_arguments(train)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument(
        "--online-bc-weight",
        type=float,
        default=DEFAULT_ONLINE_BC_WEIGHT,
        help="expert BC replay weight during online fine-tuning",
    )
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--smoke", action="store_true")

    evaluate = subparsers.add_parser(
        "evaluate", help="held-out offline plus online simulator evaluation"
    )
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument(
        "--processed-root", type=Path, default=Path("data/processed")
    )
    evaluate.add_argument("--episodes", type=int, default=100)
    evaluate.add_argument("--seed", type=int, default=DEFAULT_SEED + 20000)
    evaluate.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    suite = subparsers.add_parser(
        "evaluate-suite",
        help="aggregate matched-seed checkpoints into JSON, CSV, and a plot",
    )
    suite.add_argument("--checkpoint-dir", type=Path, required=True)
    suite.add_argument(
        "--processed-root", type=Path, default=Path("data/processed")
    )
    suite.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    suite.add_argument("--episodes", type=int, default=100)
    suite.add_argument("--seed", type=int, default=DEFAULT_SEED + 20000)
    suite.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    study = subparsers.add_parser(
        "study", help="train all ablations at matched budgets and evaluate them"
    )
    study.add_argument(
        "--processed-root", type=Path, default=Path("data/processed")
    )
    add_sdo_arguments(study)
    study.add_argument("--out", type=Path, default=Path("runs/paper_study"))
    study.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    study.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    study.add_argument("--offline-steps", type=int, default=2000)
    study.add_argument("--online-steps", type=int, default=100000)
    study.add_argument("--batch-size", type=int, default=16)
    study.add_argument("--learning-rate", type=float, default=3e-4)
    study.add_argument(
        "--online-bc-weight",
        type=float,
        default=DEFAULT_ONLINE_BC_WEIGHT,
        help="expert BC replay weight during online fine-tuning",
    )
    study.add_argument("--eval-episodes", type=int, default=100)
    study.add_argument("--eval-seed", type=int, default=DEFAULT_SEED + 20000)
    study.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    study.add_argument("--smoke", action="store_true")

    kaggle = subparsers.add_parser(
        "kaggle-run", help="validate ZIP/extracted Kaggle input and run training"
    )
    kaggle_input = kaggle.add_mutually_exclusive_group(required=True)
    kaggle_input.add_argument("--zip", type=Path)
    kaggle_input.add_argument(
        "--input-root",
        type=Path,
        help="expanded dataset directory, or its README_DATA.md path",
    )
    kaggle.add_argument("--out", type=Path, required=True)
    mode = kaggle.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", default=True)
    mode.add_argument("--full", action="store_true")
    kaggle.add_argument("--method", choices=METHODS, default="ours_full")
    kaggle.add_argument("--seed", type=int, default=DEFAULT_SEED)
    kaggle.add_argument(
        "--online-bc-weight",
        type=float,
        default=DEFAULT_ONLINE_BC_WEIGHT,
    )
    add_sdo_arguments(kaggle)
    kaggle.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def resolve_cli_argv(
    argv: Sequence[str] | None = None,
    notebook: bool | None = None,
) -> list[str] | None:
    """Return CLI args, or None when a notebook launched this file implicitly."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in KNOWN_COMMANDS:
        return raw
    if notebook is None:
        notebook = "ipykernel" in sys.modules or any(
            argument == "-f"
            or (
                argument.lower().endswith(".json")
                and "kernel-" in Path(argument).name.lower()
            )
            for argument in raw
        )
    if notebook:
        return None
    return raw


def is_notebook_runtime(argv: Sequence[str] | None = None) -> bool:
    """Detect IPython/Jupyter without treating its launcher args as our CLI."""
    raw = list(sys.argv[1:] if argv is None else argv)
    return "ipykernel" in sys.modules or any(
        argument == "-f"
        or (
            argument.lower().endswith(".json")
            and "kernel-" in Path(argument).name.lower()
        )
        for argument in raw
    )


def source_file_path() -> Path:
    """Locate this source file when available; pasted notebook cells have none."""
    source_name = globals().get("__file__")
    if source_name:
        source = Path(str(source_name)).resolve()
        if source.is_file():
            return source
    candidate = (Path.cwd() / "parallel_world_rl.py").resolve()
    if candidate.is_file():
        return candidate
    raise RuntimeError(
        "package-data needs parallel_world_rl.py as a real file. "
        "Save the notebook cell to /kaggle/working/parallel_world_rl.py first."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    resolved_argv = resolve_cli_argv(argv)
    if resolved_argv is None:
        print(
            "Notebook kernel detected; its kernel-*.json argument was ignored.\n"
            "Run a shell command with !python parallel_world_rl.py <command>, "
            "or call main(['selftest']) explicitly.\n"
        )
        parser.print_help()
        return 0
    try:
        args = parser.parse_args(resolved_argv)
    except SystemExit as exc:
        if is_notebook_runtime() and exc.code:
            raise ValueError(
                "Invalid pipeline arguments in notebook. The loaded source may "
                "be stale; inspect METHODS and rerun the current source cell."
            ) from None
        raise
    if args.command == "prepare-data":
        result = prepare_data(
            args.data_root, args.processed_root, args.seed, args.download
        )
        if args.aux_transitions:
            result["auxiliary"] = prepare_auxiliary_data(
                args.processed_root, args.seed, args.aux_transitions
            )
            json_dump(args.processed_root / "manifest.json", result)
            validate_data(args.processed_root, strict_counts=True)
    elif args.command == "validate-data":
        result = validate_data(args.processed_root, strict_counts=True)
    elif args.command == "package-data":
        code_path = source_file_path()
        result = package_data(
            args.processed_root,
            args.zip,
            code_path,
            code_path.parent,
        )
    elif args.command == "validate-package":
        result = validate_package(args.zip)
    elif args.command == "selftest":
        return 0 if run_selftests() else 1
    elif args.command == "train":
        offline_steps = 2 if args.smoke else args.offline_steps
        online_steps = 32 if args.smoke else args.online_steps
        batch_size = min(args.batch_size, 2) if args.smoke else args.batch_size
        result = train_model(
            args.processed_root,
            args.out,
            args.method,
            args.seed,
            offline_steps,
            online_steps,
            batch_size,
            args.learning_rate,
            args.device,
            online_bc_weight=args.online_bc_weight,
            sdo_beta=args.sdo_beta,
            sdo_rho=args.sdo_rho,
            sdo_margin=args.sdo_margin,
            sdo_weight=args.sdo_weight,
            gap_query_rate=args.gap_query_rate,
            gap_rollout_horizon=args.gap_rollout_horizon,
            gap_weight=args.gap_weight,
        )
    elif args.command == "evaluate":
        result = evaluate_model(
            args.checkpoint,
            args.processed_root,
            args.episodes,
            args.seed,
            args.device,
        )
    elif args.command == "evaluate-suite":
        checkpoints = sorted(args.checkpoint_dir.glob("*.pt"))
        result = evaluate_suite(
            checkpoints,
            args.processed_root,
            args.out,
            args.episodes,
            args.seed,
            args.device,
        )
    elif args.command == "study":
        offline_steps = 2 if args.smoke else args.offline_steps
        online_steps = 32 if args.smoke else args.online_steps
        batch_size = min(args.batch_size, 2) if args.smoke else args.batch_size
        eval_episodes = 2 if args.smoke else args.eval_episodes
        seeds = args.seeds[:1] if args.smoke else args.seeds
        result = run_study(
            args.processed_root,
            args.out,
            args.methods,
            seeds,
            offline_steps,
            online_steps,
            batch_size,
            args.learning_rate,
            eval_episodes,
            args.eval_seed,
            args.device,
            online_bc_weight=args.online_bc_weight,
            sdo_beta=args.sdo_beta,
            sdo_rho=args.sdo_rho,
            sdo_margin=args.sdo_margin,
            sdo_weight=args.sdo_weight,
            gap_query_rate=args.gap_query_rate,
            gap_rollout_horizon=args.gap_rollout_horizon,
            gap_weight=args.gap_weight,
        )
    elif args.command == "kaggle-run":
        if args.zip is not None:
            package_report = validate_package(args.zip)
            extraction_root = args.out / "package"
            safe_extract_zip(args.zip, extraction_root)
        else:
            package_report = validate_extracted_package(args.input_root)
            extraction_root = (
                args.input_root.parent
                if args.input_root.is_file()
                else args.input_root
            ).resolve()
        if args.full:
            offline_steps, online_steps, batch_size = 2000, 100000, 16
        else:
            offline_steps, online_steps, batch_size = 2, 32, 2
        training = train_model(
            extraction_root / "data",
            args.out,
            args.method,
            args.seed,
            offline_steps,
            online_steps,
            batch_size,
            3e-4,
            args.device,
            online_bc_weight=args.online_bc_weight,
            sdo_beta=args.sdo_beta,
            sdo_rho=args.sdo_rho,
            sdo_margin=args.sdo_margin,
            sdo_weight=args.sdo_weight,
            gap_query_rate=args.gap_query_rate,
            gap_rollout_horizon=args.gap_rollout_horizon,
            gap_weight=args.gap_weight,
        )
        result = {"package": package_report, "training": training}
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    _resolved_argv = resolve_cli_argv()
    if _resolved_argv is None:
        # A pasted notebook cell has __name__ == "__main__" too. Load all
        # definitions but do not call argparse and never raise SystemExit: even
        # SystemExit(0) is rendered by IPython as an exception traceback.
        print(
            "Notebook detected: pipeline loaded without running a command.\n"
            "Next, call main(['selftest']) or main(['kaggle-run', ...])."
        )
    else:
        _exit_code = main(_resolved_argv)
        if is_notebook_runtime():
            if _exit_code:
                raise RuntimeError(f"Pipeline command failed with code {_exit_code}")
        else:
            raise SystemExit(_exit_code)
