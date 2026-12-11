"""Build a private Kaggle job and optionally submit it with your Kaggle identity."""
import argparse
import itertools
import json
from pathlib import Path
import re
import tempfile
from uuid import uuid4


HERE = Path(__file__).resolve().parent


def slots():
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    return list(itertools.product(protocol["datasets"], protocol["seeds"], protocol["arms"]))


def build(mode, slot, resume_source=None):
    files = ["audit.py", "hopper-2101.json"] if mode == "audit" else [
        "train_native.py", "evidence.py", "paper_recipe.py", "requirements.txt", "protocol.json", "train_job.py",
    ]
    sources = {name: (HERE / name).read_text(encoding="utf-8") for name in files}
    script = """from pathlib import Path
import subprocess
import sys
root = Path('/kaggle/temp/minari-eight')
root.mkdir(parents=True, exist_ok=True)
out = Path('/kaggle/working')
"""
    script += f"sources = {sources!r}\n"
    script += "for name, source in sources.items():\n    (root / name).write_text(source, encoding='utf-8')\n"
    if mode == "audit":
        script += "subprocess.run([sys.executable, 'audit.py', '--output', str(out / 'audit.json')], cwd=root, check=True)\n"
    else:
        args = [*map(str, slots()[slot]), mode]
        if resume_source:
            args.append(resume_source)
        script += f"subprocess.run([sys.executable, 'train_job.py', {', '.join(map(repr, args))}], cwd=root, check=True)\n"
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("list", "audit", "smoke", "train"))
    parser.add_argument("--slot", type=int, choices=range(len(slots())), metavar="0..127")
    parser.add_argument("--emit", type=Path, help="Write the script without submitting")
    parser.add_argument("--resume-source", metavar="OWNER/SLUG", help="Attach a previous private job's outputs")
    args = parser.parse_args()
    if args.mode == "list":
        for index, row in enumerate(slots()):
            print(index, *row)
        return
    if (args.mode == "audit") != (args.slot is None):
        parser.error("smoke/train require a slot, audit takes no slot")
    if args.resume_source and (args.mode != "train" or not re.fullmatch(r"[\w-]+/[\w-]+", args.resume_source)):
        parser.error("--resume-source requires train and OWNER/SLUG")
    script = build(args.mode, args.slot, args.resume_source)
    if args.emit:
        args.emit.write_text(script, encoding="utf-8")
        return
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    owner = api.get_config_value("username")
    tag = args.mode if args.slot is None else f"{args.mode}-{args.slot:03d}"
    slug = f"minari8-{tag}-{uuid4().hex[:8]}"
    ref = f"{owner}/{slug}"
    gpu = args.mode != "audit"
    metadata = {
        "id": ref, "title": slug, "code_file": "job.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": gpu, "enable_internet": gpu,
        "competition_sources": [], "dataset_sources": [], "kernel_sources": [args.resume_source] if args.resume_source else [],
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "job.py").write_text(script, encoding="utf-8")
        (path / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        print(f"Submitting https://www.kaggle.com/code/{ref}", flush=True)
        response = api.kernels_push(folder, timeout="43200" if gpu else "600")
    if response.error or not response.version_number:
        raise RuntimeError(f"Kaggle submission failed: {response.error}")
    print(f"{ref}/{response.version_number}")


if __name__ == "__main__":
    main()
