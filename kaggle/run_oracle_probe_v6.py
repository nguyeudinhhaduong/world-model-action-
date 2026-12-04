"""Kaggle CLI launcher for the CAR-RL v6 locked-bank oracle & matched-random diagnostic."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def _discover_checkpoint_dir(datasets: list[str]) -> Path | None:
    anchor = f"{datasets[0]}.pt"
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates = sorted(
            {
                p.parent
                for p in kaggle_input.rglob(anchor)
                if all((p.parent / f"{ds}.pt").is_file() for ds in datasets)
            }
        )
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise RuntimeError(
                f"Ambiguous checkpoint directories under /kaggle/input: {candidates}; pass --checkpoint-dir"
            )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory with v6 *.pt checkpoints")
    parser.add_argument("--data-root", type=Path, default=None, help="Minari corpus directory or ZIP")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for diagnostic JSON/MD")
    parser.add_argument("--datasets", nargs="+", default=["hopper-medium", "hopper-expert", "walker2d-medium"])
    parser.add_argument("--reset-seed0", type=int, default=16_810_000)
    parser.add_argument("--num-resets", type=int, default=5)
    parser.add_argument("--stages", nargs="+", type=int, default=[20, 150, 350])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--run-closed-loop-matched-random", action="store_true")
    parser.add_argument("--dry-run-plan", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    probe_script = repo_root / "src" / "car_rl" / "oracle_probe_v6.py"

    kaggle_working = Path("/kaggle/working")
    default_out = (
        kaggle_working / "car_rl_oracle_probe_v6"
        if kaggle_working.is_dir()
        else repo_root / "experiments" / "logs" / "car_rl_oracle_probe_v6_20261204"
    )
    out_dir = args.out_dir or default_out

    ckpt_dir = args.checkpoint_dir
    if ckpt_dir is None and not args.dry_run_plan:
        ckpt_dir = _discover_checkpoint_dir(args.datasets)

    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        str(probe_script),
        "--out-dir",
        str(out_dir),
        "--datasets",
        *args.datasets,
        "--reset-seed0",
        str(args.reset_seed0),
        "--num-resets",
        str(args.num_resets),
        "--stages",
        *[str(t) for t in args.stages],
        "--device",
        args.device,
    ]
    if ckpt_dir is not None:
        cmd.extend(["--checkpoint-dir", str(ckpt_dir)])
    if args.data_root is not None:
        cmd.extend(["--data-root", str(args.data_root)])
    if args.run_closed_loop_matched_random:
        cmd.append("--run-closed-loop-matched-random")
    if args.dry_run_plan:
        cmd.append("--dry-run-plan")

    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
