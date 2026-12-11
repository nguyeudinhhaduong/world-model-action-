"""Print the GFP authors' Minari command with explicit per-task CSV overrides."""
import argparse
import csv
from pathlib import Path
import shlex
import subprocess


REV = "1abbd5f0e287caf9bda70e7bc655d0a499ac8401"


def command(checkout, dataset, agent, seed):
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if rev != REV:
        raise ValueError(f"Expected revision {REV}, found {rev}")
    name = dataset.replace("/", "_").replace("-", "_")
    with (checkout / "hyperparams" / f"{agent}_params.csv").open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["benchmark"] == "Minari" and r["env_name"] == name]
    if len(rows) != 1:
        raise ValueError(f"Expected one published {agent} configuration for {dataset}, found {len(rows)}")
    cfg = rows[0]
    if (cfg["offline_steps"], cfg["batch_size"], cfg["discount"]) != ("1000000", "1024", "0.99"):
        raise ValueError("Task row differs from the published Minari locomotion setting")
    args = ["python", "main.py", f"agent={agent}", f"env_name={dataset}", f"seed={seed}",
            "is_final=true", "log_on_wandb=false", "log_locally=true"]
    for field, value in cfg.items():
        if field not in ("benchmark", "env_name"):
            key = field if field == "offline_steps" else f"agent.{field}"
            args.append(f"{key}={value}")
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("agent", choices=("fql", "gfp", "rebrac"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    print(shlex.join(command(args.checkout, args.dataset, args.agent, args.seed)))
