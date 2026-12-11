"""Validate pinned data, log native episode returns and resume without changing RNG."""
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZIP_STORED, ZipFile

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def event(out, phase, **values):
    line = json.dumps({"phase": phase, **values}, allow_nan=False)
    with (out / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print("[Minari] " + line, flush=True)


def dataset_files(root, name, plan):
    from huggingface_hub import hf_hub_download
    for filename, digests in (("main_data.hdf5", "corpus_sha256"), ("metadata.json", "metadata_sha256")):
        path = root / name / "data" / filename
        if not path.is_file():
            hf_hub_download(plan["dataset_repository"], name.split("/", 1)[1] + "/data/" + filename,
                            repo_type="dataset", revision=plan["dataset_revision"], local_dir=str(root / "mujoco"))
        if digest(path) != plan[digests][name]:
            raise ValueError(f"Unmatched {filename} in {name}")
    return json.loads((root / name / "data/metadata.json").read_bytes())


def episode_results(evaluation, normalization, expected):
    stats, trajectories, _ = evaluation
    raw, lengths = [], []
    for traj in trajectories:
        rewards = np.asarray(traj["reward"])
        done = np.asarray(traj["done"], dtype=bool)
        if rewards.ndim != 1 or not len(rewards) or done.shape != rewards.shape or not done[-1] or done[:-1].any():
            raise ValueError("Incomplete evaluation trajectory")
        if not np.isfinite(rewards).all():
            raise ValueError("Nonfinite episode return")
        raw.append(float(np.sum(rewards)))
        lengths.append(len(rewards))
    if len(raw) != expected or not np.isclose(np.mean(raw), stats["acc_reward"], rtol=1e-6, atol=1e-6):
        raise ValueError("Raw episodes disagree with the reference evaluator")
    lo, hi = normalization
    return {"returns": raw, "lengths": lengths, "normalized": 100 * (float(stats["acc_reward"]) - lo) / (hi - lo)}


def save_checkpoint(path, agent, step, provenance, training, evaluations):
    from flax import serialization
    state = np.random.get_state()
    meta = {"step": step, "provenance": provenance, "training": training, "evaluations": evaluations,
            "numpy_rng": [state[0], state[1].tolist(), *state[2:]], "python_rng": random.getstate()}
    if int(agent.network.step) != step + 1:
        raise ValueError("Optimizer step differs from the native training loop")
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_STORED) as archive:
        archive.writestr("agent.msgpack", serialization.to_bytes(agent))
        archive.writestr("progress.json", json.dumps(meta, allow_nan=False))
    temp.replace(path)


def restore_checkpoint(path, agent, meta):
    from flax import serialization
    with ZipFile(path) as archive:
        agent = serialization.from_bytes(agent, archive.read("agent.msgpack"))
    kind, values, pos, has_gauss, cached = meta["numpy_rng"]
    np.random.set_state((kind, np.asarray(values, dtype=np.uint32), pos, has_gauss, cached))
    version, py_state, gauss = meta["python_rng"]
    random.setstate((version, tuple(py_state), gauss))
    if int(agent.network.step) != meta["step"] + 1:
        raise ValueError("Invalid optimizer step on restore")
    return agent
