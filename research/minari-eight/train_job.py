"""Kaggle-side bootstrap for one registered GFP or FQL training seed."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def run(args, **kwargs):
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def require_pro6000():
    report = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    )
    names = [name.strip() for name in report.splitlines() if name.strip()]
    if not names or any("RTX PRO 6000" not in name.upper() for name in names):
        raise RuntimeError(f"RTX PRO 6000 required, Kaggle allocated {names}")
    print("Verified Kaggle GPU:", ", ".join(names), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    parser.add_argument("arm")
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("resume_source", nargs="?")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    plan = json.loads((source / "protocol.json").read_bytes())
    if args.dataset not in plan["datasets"] or args.seed not in plan["seeds"] or args.arm not in plan["arms"]:
        raise ValueError("Unregistered experiment")
    require_pro6000()
    os.environ.update(PAPER_SLICE_START=str(time.time()), MINARI_DATASETS_PATH=str(source / "datasets"),
                      WANDB_MODE="disabled", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MUJOCO_GL="egl")
    checkout = source / "guided-flow-policy"
    if not (checkout / ".git").exists():
        run(["git", "clone", "--quiet", "--no-checkout", plan["upstream"], checkout])
    run(["git", "-C", checkout, "checkout", "--quiet", "--detach", plan["revision"]])
    uv = shutil.which("uv")
    if uv is None:
        run([sys.executable, "-m", "pip", "install", "uv==0.9.18"])
        uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv must be on PATH")
    venv = source / "venv"
    run([uv, "venv", "--allow-existing", "--python", "3.12", venv])
    python = venv / "bin/python"
    run([uv, "pip", "install", "--python", python, "-r", source / "requirements.txt"])
    out = Path("/kaggle/working/run")
    command = [python, "-u", source / "train_native.py", "--dataset", args.dataset, "--seed", args.seed,
               "--arm", args.arm, "--checkout", checkout, "--out", out]
    if args.mode == "smoke":
        run([*command, "--check-only", "--check-stop", 4], cwd=checkout)
        run([*command, "--check-only", "--resume", out / "continuation.zip"], cwd=checkout)
    elif args.resume_source:
        slug = args.resume_source.split("/")[-1]
        matches = [p for p in Path("/kaggle/input").rglob("continuation.zip") if slug in p.parts]
        if len(matches) != 1:
            raise ValueError("Expected exactly one mounted checkpoint for the requested notebook")
        run([*command, "--resume", matches[0]], cwd=checkout)
    else:
        run(command, cwd=checkout)


if __name__ == "__main__":
    main()
