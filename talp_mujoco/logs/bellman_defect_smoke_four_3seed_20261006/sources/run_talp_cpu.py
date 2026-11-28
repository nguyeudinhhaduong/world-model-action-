"""Chạy script/test TALP trên CPU; đường dự phòng WMI chỉ trong tiến trình này."""
from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--windows-no-wmi", action="store_true",
                        help="Dùng fallback của Python khi WMI đã được chẩn đoán treo")
    parser.add_argument("script", help="Đường dẫn .py hoặc pytest")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads phải dương")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    if args.windows_no_wmi and sys.platform == "win32":
        def unavailable(*_args):
            raise OSError("WMI disabled only inside this TALP process")
        platform._wmi_query = unavailable
        print("STARTUP dùng fallback Windows của Python; không sửa dịch vụ WMI", flush=True)
    import torch
    torch.set_num_threads(args.threads)
    if args.script == "pytest":
        os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
        import pytest
        raise SystemExit(pytest.main(args.arguments))
    path = Path(args.script).resolve(strict=True)
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path), *args.arguments]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
