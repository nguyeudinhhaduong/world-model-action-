"""Read-only Minari audit and train-only preprocessing for TALP-10 PRO."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

FIELDS = ("observations", "actions", "rewards", "terminations", "truncations")
SPLITS = ("train", "validation", "test")


def array_hash(x: np.ndarray) -> str:
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(x.shape).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def episode_records(data_dir: Path, keep_arrays: bool = False) -> list[dict]:
    records = []
    with h5py.File(data_dir / "main_data.hdf5", "r") as f:
        keys = sorted(f, key=lambda k: int(f[k].attrs["id"]))
        for key in keys:
            g = f[key]
            a = {k: np.asarray(g[k]) for k in FIELDS}
            n = len(a["actions"])
            if n == 0 or len(a["observations"]) != n + 1:
                raise ValueError(f"{data_dir}/{key}: invalid T+1 observations or empty episode")
            if any(len(a[k]) != n for k in FIELDS[2:]):
                raise ValueError(f"{data_dir}/{key}: transition lengths disagree")
            if any(not np.isfinite(a[k]).all() for k in FIELDS[:3]):
                raise ValueError(f"{data_dir}/{key}: nonfinite observations/actions/rewards")
            end = a["terminations"] | a["truncations"]
            if end[:-1].any() or not end[-1]:
                raise ValueError(f"{data_dir}/{key}: invalid episode boundary")
            hashes = {k: array_hash(a[k]) for k in FIELDS}
            content = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            rec = {"id": int(g.attrs["id"]), "seed": int(g.attrs["seed"]) if "seed" in g.attrs else None,
                   "length": n, "content_sha256": content,
                   "initial_sha256": array_hash(a["observations"][0]),
                   "return": float(a["rewards"].sum()),
                   "terminated": bool(a["terminations"][-1]),
                   "truncated": bool(a["truncations"][-1])}
            if keep_arrays:
                rec["arrays"] = a
            records.append(rec)
    return records


def grouped_split(records: list[dict], split_seed: int = 20261005,
                  val_frac: float = .05, test_frac: float = .05) -> tuple[np.ndarray, dict]:
    """Union duplicate trajectories, reset seeds and exact initial observations.

    Hash buckets are independent of model seed and of the dataset's episode count.
    The same initial observation across quality levels gets the same bucket when
    its reset-seed component is identical. Cross-dataset counts are audited below.
    """
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("Require positive validation/test fractions with sum < 1")
    parent = list(range(len(records)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, rec in enumerate(records):
        tokens = ["content:" + rec["content_sha256"], "initial:" + rec["initial_sha256"]]
        if rec["seed"] is not None:
            tokens.append("reset:" + str(rec["seed"]))
        for token in tokens:
            if token in seen:
                parent[root(i)] = root(seen[token])
            else:
                seen[token] = i
    components = defaultdict(list)
    for i in range(len(records)):
        components[root(i)].append(i)
    labels = np.empty(len(records), dtype="U10")
    groups = {}
    for members in components.values():
        # Initial-state identity also works when collection seeds are absent.
        identity = min(records[i]["initial_sha256"] for i in members)
        h = hashlib.sha256(f"{split_seed}:{identity}".encode()).hexdigest()
        u = int(h[:16], 16) / 2**64
        label = "test" if u < test_frac else "validation" if u < test_frac + val_frac else "train"
        for i in members:
            labels[i] = label
        groups[identity] = {"split": label, "episode_ids": [records[i]["id"] for i in members]}
    if set(labels) != set(SPLITS):
        raise ValueError("At least one split is empty; use more independent episodes or another declared split_seed")
    manifest = {"split_seed": split_seed, "val_frac": val_frac, "test_frac": test_frac,
                "unit": "connected groups of trajectory/initial-state/reset-seed identity",
                "episodes": {s: [r["id"] for r, label in zip(records, labels) if label == s] for s in SPLITS},
                "transitions": {s: sum(r["length"] for r, label in zip(records, labels) if label == s) for s in SPLITS},
                "groups": groups}
    manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return labels, manifest


def fit_preprocessing(obs: np.ndarray, rewards: np.ndarray, rtg: np.ndarray, train: np.ndarray) -> dict:
    if not len(train):
        raise ValueError("Empty train set")
    def moments(array):
        count = 0
        mean = np.zeros(array.shape[1:],dtype=np.float64)
        m2 = np.zeros_like(mean)
        for start in range(0,len(train),4096):
            block = np.asarray(array[train[start:start+4096]],dtype=np.float64)
            block_mean = block.mean(0)
            block_m2 = ((block-block_mean)**2).sum(0)
            delta = block_mean-mean
            total = count+len(block)
            m2 += block_m2+delta**2*count*len(block)/total
            mean += delta*len(block)/total
            count = total
        return mean,np.sqrt(np.maximum(m2/count,0.))
    mean,std = moments(obs)
    _,reward_std = moments(rewards)
    _,rtg_std = moments(rtg)
    return {"obs_mean": mean.astype(np.float32),
            "obs_std": np.maximum(std,1e-4).astype(np.float32),
            "reward_scale": float(max(1.,reward_std)),
            "rtg_scale": float(max(1.,rtg_std)),
            "fit_split": "train", "fit_transitions": len(train)}


def audit(data_root: Path, out: Path, names: list[str] | None = None) -> dict:
    from talp10_core import DATASETS
    # Historical protocol constants, retained only to reproduce the v1 audit.
    CFG = {"seeds":list(range(401,409)), "val_frac":.05, "eval_seed0":810000, "eval_episodes":100}
    all_records, reports = {}, {}
    for name in names or list(DATASETS):
        directory = data_root / DATASETS[name] / "data"
        if not (directory / "main_data.hdf5").is_file():
            reports[name] = {"status": "missing", "path": str(directory)}
            continue
        recs = episode_records(directory)
        labels, manifest = grouped_split(recs)
        digest = file_hash(directory / "main_data.hdf5")
        manifest.update(dataset_id=DATASETS[name], data_sha256=digest,
                        metadata_sha256=file_hash(directory / "metadata.json"))
        write_json(out / "splits" / f"{name}.json", manifest)
        all_records[name] = recs
        dup = {field: sum(n - 1 for n in Counter(r[field] for r in recs).values())
               for field in ("content_sha256", "initial_sha256", "seed")}
        legacy_overlap = []
        for sd in CFG["seeds"]:
            idx = np.arange(len(recs)); np.random.default_rng(sd + 1).shuffle(idx)
            nv = max(1, round(len(idx) * CFG["val_frac"]))
            va, tr = idx[:nv], idx[nv:]
            legacy_overlap.append({"seed": sd, **{field: len({recs[i][field] for i in va} & {recs[i][field] for i in tr})
                                                     for field in ("content_sha256", "initial_sha256", "seed")}})
        # Recompute the old normalizers from the actual corpus; report the
        # largest train/all shift, not an estimate of online performance bias.
        obs_sum = obs_sq = None
        n_all = n_tr = 0
        tr_sum = tr_sq = None
        old_train_ids = set(np.nonzero(labels == "train")[0])
        with h5py.File(directory / "main_data.hdf5", "r") as f:
            for i, r in enumerate(recs):
                x = np.asarray(f[f"episode_{r['id']}"]["observations"][:-1], np.float64)
                sm, sq = x.sum(0), (x * x).sum(0)
                obs_sum = sm if obs_sum is None else obs_sum + sm
                obs_sq = sq if obs_sq is None else obs_sq + sq
                n_all += len(x)
                if i in old_train_ids:
                    tr_sum = sm if tr_sum is None else tr_sum + sm
                    tr_sq = sq if tr_sq is None else tr_sq + sq
                    n_tr += len(x)
        mu_all, mu_tr = obs_sum / n_all, tr_sum / n_tr
        std_all = np.sqrt(np.maximum(obs_sq / n_all - mu_all**2, 1e-8))
        std_tr = np.sqrt(np.maximum(tr_sq / n_tr - mu_tr**2, 1e-8))
        seeds = {r["seed"] for r in recs if r["seed"] is not None}
        intervals = {"legacy": range(CFG["eval_seed0"], CFG["eval_seed0"] + CFG["eval_episodes"]),
                     "pro_validation": range(1_810_000, 1_810_100), "pro_test": range(2_810_000, 2_810_100)}
        reports[name] = {"status": "audited", "episodes": len(recs), "transitions": sum(r["length"] for r in recs),
                         "data_sha256": digest, "duplicate_excess_episodes": dup,
                         "legacy_split_identity_overlap": legacy_overlap,
                         "online_reset_seed_overlap": {k: sorted(seeds & set(v)) for k, v in intervals.items()},
                         "normalizer_all_vs_pro_train": {"max_mean_shift_in_train_sd": float(np.max(abs(mu_all-mu_tr)/std_tr)),
                                                         "max_relative_std_shift": float(np.max(abs(std_all/std_tr-1)))},
                         "pro_split_episodes": {s: int((labels == s).sum()) for s in SPLITS},
                         "terminated_episodes": sum(r["terminated"] for r in recs),
                         "truncated_episodes": sum(r["truncated"] for r in recs),
                         "early_truncated_without_termination": sum(r["truncated"] and not r["terminated"] and r["length"] < 1000 for r in recs),
                         "split_sha256": manifest["sha256"]}
        print(f"AUDIT {name}: {len(recs)} episodes, exact_duplicates={dup['content_sha256']}, split={reports[name]['pro_split_episodes']}", flush=True)
    pairs = []
    keys = list(all_records)
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            if a.split("-")[0] != b.split("-")[0]:
                continue
            pairs.append({"a": a, "b": b, **{field: len({r[field] for r in all_records[a]} & {r[field] for r in all_records[b]})
                                               for field in ("content_sha256", "initial_sha256", "seed")}})
    result = {"version": "talp10-leakage-audit-20261005", "coverage": "full episodes and content hashes; exact identity only, not near-duplicate search",
              "datasets": reports, "within_environment_cross_dataset_overlap": pairs,
              "static_findings": {"all_data_normalization": "confirmed in legacy load_data",
                                  "validation_termination_prevalence_in_loss": "confirmed in legacy train_all",
                                  "simulation_test_used_for_redesign": "old inspected results are exploratory; use fresh confirmation",
                                  "counterfactual_test_labels_in_training": "not found in TALP10 training path; older oracle diagnostics excluded"}}
    write_json(out / "audit.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[3] / "data_minari")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "experiments" / "logs" / "paper_pro_20261005" / "audit")
    p.add_argument("--datasets", nargs="+")
    args = p.parse_args()
    audit(args.data_root, args.out, args.datasets)
