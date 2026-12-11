"""Execute the pinned paper entrypoint, preserving loader, optimizer and evaluator."""
import argparse
import csv
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from zipfile import ZipFile

from evidence import dataset_files, digest, episode_results, event, restore_checkpoint, save_checkpoint, write_json


HERE = Path(__file__).resolve().parent
from paper_recipe import command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Local eight-update integration test")
    parser.add_argument("--check-stop", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    plan = json.loads((HERE / "protocol.json").read_bytes())
    if args.dataset not in plan["datasets"] or args.seed not in plan["seeds"] or args.arm not in plan["arms"]:
        raise ValueError("Unknown experiment identity")
    repo, out = args.checkout.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Upstream checkout has modified tracked files")
    steps = 8 if args.check_only else plan["steps"]
    episodes = 2 if args.check_only else plan["episodes"]
    envs = 2 if args.check_only else plan["envs"]
    interval = 4 if args.check_only else plan["checkpoint_interval"]
    eval_interval = 8 if args.check_only else plan["eval_interval"]
    log_interval = 4 if args.check_only else plan["log_interval"]
    agent_name = args.arm
    recipe = command(repo, args.dataset, agent_name, args.seed)[2:]
    if args.check_only:
        recipe = [s for s in recipe if not s.startswith("offline_steps=")]
        recipe += [f"offline_steps={steps}", f"eval_episodes={episodes}", f"n_eval_envs={envs}",
                   f"eval_interval={eval_interval}", f"log_interval={log_interval}"]
    recipe += [f"save_interval={interval}", "save_last_checkpoint=true", f"save_dir={out.as_posix()}/native",
               f"hydra.run.dir={out.as_posix()}/hydra"]
    if args.resume:
        recipe += ["restore_path=from_paper_checkpoint", "restore_epoch=0"]
    started = time.monotonic()
    lease_start = float(os.environ.get("PAPER_SLICE_START", time.time()))
    root = Path(os.environ["MINARI_DATASETS_PATH"]).resolve()
    data_meta = dataset_files(root, args.dataset, plan)
    sys.path.insert(0, str(repo))
    import jax
    import numpy as np
    from agents import agents
    from omegaconf import OmegaConf
    from envs import env_utils, minari_utils
    from hyperparams import hyperparams
    from utils import evaluation, flax_utils, log_utils

    backend = jax.default_backend()
    gpu = jax.devices()[0].device_kind
    if backend != "gpu" or any("RTX PRO 6000" not in device.device_kind.upper() for device in jax.devices()):
        raise RuntimeError(f"JAX requires RTX PRO 6000, got {backend}/{jax.devices()}")
    family = args.dataset.split("/")[1]
    refs = plan["reference_scores"][family]
    sources = [HERE / name for name in ("train_native.py", "evidence.py", "paper_recipe.py", "requirements.txt")]
    versions = {k: metadata.version(k) for k in ("jax", "jaxlib", "flax", "optax", "numpy", "distrax",
                                                  "gymnasium", "mujoco", "minari", "h5py", "hydra-core")}
    identity = dict(arm=args.arm, dataset=args.dataset, seed=args.seed, revision=plan["revision"],
                    source_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
                    protocol_sha256=digest(HERE/"protocol.json"), corpus_sha256=plan["corpus_sha256"][args.dataset],
                    metadata_sha256=plan["metadata_sha256"][args.dataset], steps=steps,
                    check_only=args.check_only, gpu=gpu, versions=versions)
    history, panels, start_step = [], {}, 0
    if args.resume:
        with ZipFile(args.resume) as archive:
            previous = json.loads(archive.read("progress.json"))
        if previous["provenance"] != identity or not 0 < previous["step"] < steps or previous["step"] % interval:
            raise ValueError("Checkpoint provenance or update boundary mismatch")
        history, panels, start_step = previous["training"], previous["evaluations"], previous["step"]
        flax_utils.restore_agent = lambda agent, *_args: restore_checkpoint(args.resume, agent, previous)
    event(out, "start", **identity, resume_step=start_step)
    write_json(out/"provenance.json", identity | {"argv": recipe, "dataset_revision": plan["dataset_revision"],
               "packages": {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata.get("Name")}})

    original_override = hyperparams.override_non_cli_args_with_default
    def checked_override(cfg, processed_name):
        original_override(cfg, processed_name)
        key = args.dataset.replace("/", "_").replace("-", "_")
        with (repo/"hyperparams"/f"{agent_name}_params.csv").open(newline="", encoding="utf-8") as stream:
            row = next(r for r in csv.DictReader(stream) if r["benchmark"] == "Minari" and r["env_name"] == key)
        for k, value in row.items():
            if k not in ("benchmark", "env_name", "offline_steps"):
                actual = cfg.agent[k]
                if type(actual)(value) != actual:
                    raise ValueError(f"Task CSV mismatch: {k}")
        actuals = (cfg.offline_steps, cfg.online_steps, cfg.n_eval_envs, cfg.eval_episodes,
                   cfg.eval_interval, cfg.log_interval, cfg.dataset_on_gpu, cfg.is_final, cfg.seed, cfg.agent.batch_size)
        if actuals != (steps, 0, envs, episodes, eval_interval, log_interval, True, True, args.seed, plan["batch"]):
            raise ValueError(f"Effective reference configuration mismatch: {actuals}")
        write_json(out/"resolved.json", OmegaConf.to_container(cfg, resolve=True))
    hyperparams.override_non_cli_args_with_default = checked_override

    # The released utility can raise on the first nonmatching family when metadata omits scores.
    # Use the exact published table for each registered dataset, preserving native score computation.
    def check_scores(dataset):
        if dataset.id != args.dataset or list(minari_utils.MINARI_DICT_REF_SCORES[family]) != refs:
            raise ValueError("Normalization differs from the published Minari table")
        minari_utils.MINARI_REF_SCORES = tuple(refs)
    minari_utils.check_ref_scores = check_scores

    make_data = env_utils.make_env_and_datasets
    def checked_loader(*pos, **kwargs):
        if args.check_only and os.name == "nt":
            os.environ["MUJOCO_GL"] = "glfw"
        env, factory, train, validation = make_data(*pos, **kwargs)
        if train.size != data_meta["total_steps"] or validation is not None:
            raise ValueError("Not the full published Minari training set")
        event(out, "dataset_loaded", transitions=int(train.size), episodes=data_meta["total_episodes"], env=env.spec.id)
        if args.check_only and os.name == "nt":
            def windows_factory():
                os.environ["MUJOCO_GL"] = "glfw"
                return factory()
            return env, windows_factory, train, validation
        return env, factory, train, validation
    env_utils.make_env_and_datasets = checked_loader

    cursor = {"step": start_step, "stop": False, "last_time": time.monotonic()}
    def update_range(begin, end):
        if (begin, end) != (1, steps + 1):
            raise ValueError("Unexpected upstream update loop")
        for i in range(start_step + 1, end):
            if cursor["stop"]:
                break
            cursor["step"] = i
            if i == start_step + 1 or i % 1000 == 0:
                print(f"[Minari] {args.dataset} {args.arm} seed={args.seed} update={i}/{steps}", flush=True)
            yield i

    original_evaluate = evaluation.evaluate_parallel
    def capture(agent_fn, *pos, **kwargs):
        result = original_evaluate(agent_fn, *pos, **kwargs)
        label = {"sample_actions": "Actor", "sample_flow_actions": "Flow"}[agent_fn.__name__]
        record = episode_results(result, refs, episodes)
        panels.setdefault(str(cursor["step"]), {})[label] = record
        write_json(out/"evaluations.json", panels)
        event(out, "evaluation", step=cursor["step"], policy=label, score=record["normalized"], episodes=episodes)
        return result
    evaluation.evaluate_parallel = capture

    original_log = log_utils.CsvLogger.log
    def log_row(self, row, step):
        original_log(self, row, step)
        if Path(self.path).name == "train.csv":
            values = {k: float(v) for k, v in row.items() if k.startswith("training/")}
            if not values or not all(np.isfinite(list(values.values()))):
                raise FloatingPointError("Nonfinite native training metrics")
            history.append({"step": int(step), **values})
            event(out, "training", step=int(step), **values)
    log_utils.CsvLogger.log = log_row

    def checkpoint(agent, _directory, step):
        now = time.monotonic()
        duration = now - cursor["last_time"]
        cursor["last_time"] = now
        save_checkpoint(out/"continuation.zip", agent, step, identity, history, panels)
        write_json(out/"checkpoint.json", {"step": step, "source_sha256": identity["source_sha256"]})
        # Continue across leases at an exact native optimizer boundary.
        if args.check_only:
            cursor["stop"] = step >= args.check_stop
        else:
            cursor["stop"] = time.time() - lease_start + max(2 * duration, 600) >= 11 * 3600
        event(out, "checkpoint", step=step, seconds_since_previous=round(duration, 2))
    flax_utils.save_agent = checkpoint

    sys.argv = [str(repo/"main.py"), *recipe]
    runpy.run_path(str(repo/"main.py"), init_globals={"range": update_range}, run_name="__main__")
    completed = cursor["step"]
    if not (out/"continuation.zip").exists() or completed <= start_step or completed % interval:
        raise RuntimeError("Native loop exited without a restorable checkpoint")
    final = completed == steps
    if final:
        labels = {"Actor"}
        if hasattr(agents[agent_name], "sample_flow_actions"):
            labels.add("Flow")
        if set(panels.get(str(steps), {})) != labels or [row["step"] for row in history] != list(range(log_interval, steps + 1, log_interval)):
            raise ValueError("Missing final policy or native training history")
    write_json(out/"paper_seed.json", {"status": "complete" if final else "partial", "step": completed,
               "from_step": start_step, "provenance": identity, "history": history, "evaluations": panels,
               "runtime_seconds": time.monotonic()-started, "normalization": refs,
               "checkpoint_sha256": digest(out/"continuation.zip")})
    event(out, "completed" if final else "slice_complete", step=completed, arm=args.arm, seed=args.seed)


if __name__ == "__main__":
    main()
