"""Replay the preregistered reset gate on a frozen Hopper evaluation panel."""
import argparse
import json
from pathlib import Path

import numpy as np


def initial_velocity(reset_id):
    # Hopper-v5 defaults: nq=nv=6, zero initial horizontal velocity.
    rng = np.random.Generator(np.random.PCG64(reset_id))
    rng.uniform(-0.005, 0.005, size=6)
    return rng.uniform(-0.005, 0.005, size=6)[0]


def check_gym(ids, speeds):
    import gymnasium as gym

    with gym.make("Hopper-v5") as env:
        for reset_id, expected in zip(ids, speeds, strict=True):
            observation, _ = env.reset(seed=reset_id)
            if env.unwrapped.data.qvel[0] != expected or observation[-6] != expected:
                raise ValueError(f"Reset mismatch at {reset_id}")


def audit(panel, verify_gym=False):
    ids = panel["reset_ids"]
    if (panel["dataset"], panel["seed"], panel["checkpoint_sha256"]) != (
        "mujoco/hopper/medium-v0", 2101,
        "78effc23b3a04f792ed806e761638e723645057e8326bc949f5ba43e147cd627",
    ) or ids != list(range(29310100, 29310200)):
        raise ValueError("Unexpected checkpoint or reset panel")
    speeds = np.array([initial_velocity(seed) for seed in ids])
    if verify_gym:
        check_gym(ids, speeds)
    lo, hi = panel["normalization"]
    rows = {}
    for name, record in panel["results"].items():
        values = (np.asarray(record["returns"]) - lo) * 100 / (hi - lo)
        if values.shape != (100,) or not np.isfinite(values).all() or not np.isclose(values.mean(), record["normalized"]):
            raise ValueError(f"Inconsistent raw evidence for {name}")
        rows[name] = values
    actor, flow = rows["Actor"], rows["VaBC"]
    choose = speeds > 0
    mixed = np.where(choose, actor, flow)
    differences = np.stack([mixed - actor, mixed - flow])
    # Slot-major order in the pinned evaluate_parallel. Resample paired episodes
    # within each slot. These intervals are conditional on this training seed.
    rng = np.random.default_rng(61211)
    indices = rng.integers(10, size=(10000, 10, 10)) + 10 * np.arange(10)[None, :, None]
    replicates = differences[:, indices].mean(axis=(2, 3))
    lower = np.quantile(replicates, 0.025, axis=1)
    gaps = differences.mean(axis=1)
    return {
        "dataset": panel["dataset"], "seed": panel["seed"], "episodes": len(ids),
        "checkpoint_sha256": panel["checkpoint_sha256"], "actor_choices": int(choose.sum()),
        "frozen_scores": {k: float(v.mean()) for k, v in rows.items()},
        "gate": float(mixed.mean()), "reverse_control": float(np.where(choose, flow, actor).mean()),
        "gaps": dict(zip(("Actor", "VaBC"), gaps.tolist())),
        "bonferroni_bootstrap_lower": dict(zip(("Actor", "VaBC"), lower.tolist())),
        "advance_to_live_rollout": bool(np.all(gaps >= 2) and np.all(lower > 0)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-gym", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    panel = json.loads(Path(__file__).with_name("hopper-2101.json").read_bytes())
    report = json.dumps(audit(panel, args.check_gym), indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
