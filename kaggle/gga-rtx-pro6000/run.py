"""Run a private CUDA preflight on Kaggle for Generalist Gaming Agent."""

import argparse
import json
from pathlib import Path
import re
import tempfile
import time
from uuid import uuid4

COMPETITION = "generalist-gaming-agent"
ACCELERATOR = "NvidiaRtxPro6000"
PROOF_FILE = "cuda-proof.json"
CELL = r"""import json
import subprocess
from pathlib import Path

sources = (
    Path("/kaggle/input/competitions/generalist-gaming-agent"),
    Path("/kaggle/input/generalist-gaming-agent"),
)
competition_input = next((path for path in sources if path.is_dir()), None)
print(f"GGA_INPUT {competition_input}", flush=True)

gpus = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True,
).splitlines()
for gpu in gpus:
    print(f"GGA_GPU {gpu}", flush=True)
if competition_input is None:
    raise RuntimeError("Generalist Gaming Agent input could not be found")

index = next((index for index, gpu in enumerate(gpus) if "RTX PRO 6000" in gpu.upper()), None)
if index is None:
    raise RuntimeError("Kaggle did not allocate an RTX PRO 6000")

import torch

values = torch.arange(4096, device=f"cuda:{index}", dtype=torch.int32)
checksum = int((values * 2 + 1).sum().item())
if checksum != 4096 ** 2:
    raise RuntimeError("CUDA checksum mismatch")
proof = {"gpu": gpus[index], "checksum": checksum, "pytorch": torch.__version__}
Path("/kaggle/working/cuda-proof.json").write_text(json.dumps(proof) + "\n", encoding="utf-8")
print("GGA_CUDA_PROOF " + json.dumps(proof), flush=True)
"""


def submit(api, slug):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    owner = api.get_config_value("username")
    if not owner:
        raise SystemExit("Authenticate with Kaggle before submitting the notebook.")

    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": CELL,
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    request = ApiSaveKernelRequest()
    request.slug = f"{owner}/{slug}"
    request.new_title = slug
    request.text = json.dumps(notebook)
    request.language = "python"
    request.kernel_type = "notebook"
    request.is_private = True
    request.enable_internet = False
    request.competition_data_sources = [COMPETITION]
    request.machine_shape = ACCELERATOR
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    request.session_timeout_seconds = 300

    print(f"Notebook: https://www.kaggle.com/code/{request.slug}", flush=True)
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    if response.error or response.invalid_competition_sources or not response.version_number:
        raise SystemExit("Kaggle did not accept the run. Verify access to the competition dataset.")
    return f"{request.slug}/{response.version_number}"


def get_proof(api, ref):
    with tempfile.TemporaryDirectory(prefix="gga-cuda-") as output:
        api.kernels_output(ref, output, r"^cuda-proof\.json$", force=True)
        path = Path(output) / PROOF_FILE
        if not path.is_file():
            raise FileNotFoundError(PROOF_FILE)
        proof = json.loads(path.read_text(encoding="utf-8"))
    if "RTX PRO 6000" not in proof["gpu"].upper() or proof["checksum"] != 16777216:
        raise SystemExit("The notebook output did not verify an RTX PRO 6000 CUDA computation.")
    return proof


def watch(api, ref, wait_minutes):
    from requests.exceptions import ConnectionError as RequestConnectionError, Timeout

    owner, slug, version = ref.split("/")
    logs_url = f"https://www.kaggle.com/code/{owner}/{slug}/log"
    print(f"Run: {ref}", flush=True)
    print(f"Logs: {logs_url}", flush=True)
    deadline = time.monotonic() + wait_minutes * 60
    last_status = None
    proof_checks = 0
    while time.monotonic() < deadline:
        try:
            status = api.kernels_status(ref).status.name.lower()
            if status != last_status:
                print(f"Status: {status}", flush=True)
                last_status = status
            if status == "complete":
                proof_checks += 1
                try:
                    proof = get_proof(api, ref)
                except (OSError, ValueError, KeyError):
                    if proof_checks >= 3:
                        raise SystemExit(f"CUDA proof unavailable. Check {logs_url}")
                else:
                    print(f"Verified GPU: {proof['gpu']}")
                    print(f"CUDA checksum: {proof['checksum']}")
                    print(f"PyTorch: {proof['pytorch']}")
                    return
            if status in {"error", "cancel_acknowledged"}:
                raise SystemExit(f"Kaggle ended with {status}. Check {logs_url}")
        except (RequestConnectionError, Timeout):
            print("Kaggle connection interrupted. Retrying status.", flush=True)
        except Exception as error:
            response = getattr(error, "response", None)
            code = getattr(response, "status_code", None)
            if code != 429 and (not isinstance(code, int) or code < 500):
                raise
            print(f"Kaggle HTTP {code}. Retrying status.", flush=True)
        time.sleep(25)
    raise SystemExit(f"Wait expired. Resume with --watch {ref}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", metavar="OWNER/SLUG/VERSION", help="Resume monitoring an existing run.")
    parser.add_argument("--wait-minutes", type=int, default=90, help="Maximum local wait in minutes.")
    args = parser.parse_args()
    if args.wait_minutes < 1:
        parser.error("--wait-minutes must be positive")
    if args.watch and not re.fullmatch(r"[\w-]+/[\w-]+/v?[1-9]\d*", args.watch):
        parser.error("--watch needs OWNER/SLUG/VERSION from the initial run")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    slug = "gga-pro6000-api-" + uuid4().hex[:8]
    ref = args.watch or submit(api, slug)
    try:
        watch(api, ref, args.wait_minutes)
    except KeyboardInterrupt:
        raise SystemExit(f"Stopped local monitoring. Resume with --watch {ref}") from None


if __name__ == "__main__":
    main()
