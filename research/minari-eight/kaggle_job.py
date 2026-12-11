"""Build a private Kaggle job and optionally submit it with your Kaggle identity."""
import argparse
import itertools
import json
from pathlib import Path
import re
import tempfile
from uuid import uuid4


HERE = Path(__file__).resolve().parent
GPU_SHAPE = "NvidiaRtxPro6000"


def slots():
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    return list(itertools.product(protocol["datasets"], protocol["seeds"], protocol["arms"]))


def build(mode, slot, resume_source=None):
    if mode == "audit":
        files = ["audit.py", "hopper-2101.json"]
    elif mode == "panel":
        files = ["panel_preflight.py", "paper_recipe.py", "protocol.json"]
    else:
        files = ["train_native.py", "evidence.py", "paper_recipe.py", "requirements.txt", "protocol.json", "train_job.py"]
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
    elif mode == "panel":
        script += "subprocess.run([sys.executable, 'panel_preflight.py'], cwd=root, check=True)\n"
    else:
        args = [*map(str, slots()[slot]), mode]
        if resume_source:
            args.append(resume_source)
        script += f"subprocess.run([sys.executable, 'train_job.py', {', '.join(map(repr, args))}], cwd=root, check=True)\n"
    return script


def submit_pro6000(api, ref, script, sources, seconds):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    request = ApiSaveKernelRequest()
    request.slug = ref
    request.new_title = ref.split("/")[-1]
    request.kernel_type = "notebook"
    request.language = "python"
    request.text = json.dumps({
        "nbformat": 4, "nbformat_minor": 4,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": script}],
    })
    request.is_private = True
    request.enable_internet = True
    request.kernel_data_sources = sources
    request.machine_shape = GPU_SHAPE
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    request.session_timeout_seconds = seconds
    with api.build_kaggle_client() as client:
        return client.kernels.kernels_api_client.save_kernel(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("list", "audit", "panel", "smoke", "train"))
    parser.add_argument("--slot", type=int, choices=range(len(slots())), metavar="0..127")
    parser.add_argument("--emit", type=Path, help="Write the script without submitting")
    parser.add_argument("--resume-source", metavar="OWNER/SLUG", help="Attach a previous private job's outputs")
    args = parser.parse_args()
    if args.mode == "list":
        for index, row in enumerate(slots()):
            print(index, *row)
        return
    gpu = args.mode in ("smoke", "train")
    if gpu != (args.slot is not None):
        parser.error("smoke/train require a slot, audit/panel take no slot")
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
    print(f"Submitting https://www.kaggle.com/code/{ref}", flush=True)
    if gpu:
        sources = [args.resume_source] if args.resume_source else []
        response = submit_pro6000(api, ref, script, sources, 5400 if args.mode == "smoke" else 43200)
    else:
        metadata = {
            "id": ref, "title": slug, "code_file": "job.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_internet": args.mode == "panel",
            "competition_sources": [], "dataset_sources": [], "kernel_sources": [],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "job.py").write_text(script, encoding="utf-8")
            (path / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            response = api.kernels_push(folder, timeout="3600" if args.mode == "panel" else "600")
    if response.error or response.invalid_kernel_sources or not response.version_number:
        raise RuntimeError(f"Kaggle submission failed: {response.error}")
    print(f"{ref}/{response.version_number}")


if __name__ == "__main__":
    main()
