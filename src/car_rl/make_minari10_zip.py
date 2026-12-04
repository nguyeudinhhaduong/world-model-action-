# -*- coding: utf-8 -*-
"""Đóng gói 10 tập Minari MuJoCo thành MỘT file zip để upload làm Kaggle Dataset.

10 tập: 9 tập Minari locomotion mà GFP (ICLR 2026, Appendix C) báo cáo
(hopper/walker2d/halfcheetah × simple/medium/expert) + ant/medium.

Chạy (máy nào có Internet, cần minari==0.5.3):
    python src/car_rl/make_minari10_zip.py
- Tập đã có trong data_minari được dùng lại, thiếu thì tải bằng Minari.
- Ghi zip kiểu STORED (HDF5 đã nén sẵn), đọc/ghi theo luồng nên không tốn RAM.
- Kiểm tra CRC toàn bộ zip và ghi MANIFEST.json (sha256, số episode/transition).

Trên Kaggle (Internet ON) script tự ghi ra /kaggle/working/minari_mujoco10.zip.
Upload zip lên Kaggle Datasets; Kaggle tự giải nén thành thư mục minari_mujoco10/.
Runner talp10_pro.py nhận thư mục minari_mujoco10 bằng --data-root.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATASET_IDS = [
    "mujoco/hopper/simple-v0",
    "mujoco/hopper/medium-v0",
    "mujoco/hopper/expert-v0",
    "mujoco/walker2d/simple-v0",
    "mujoco/walker2d/medium-v0",
    "mujoco/walker2d/expert-v0",
    "mujoco/halfcheetah/simple-v0",
    "mujoco/halfcheetah/medium-v0",
    "mujoco/halfcheetah/expert-v0",
    "mujoco/ant/medium-v0",
]
TOP = "minari_mujoco10"
ON_KAGGLE = Path("/kaggle/working").is_dir()
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT = HERE.parents[1] if HERE.name == "car_rl" else (HERE.parent if HERE.name == "code" else HERE)
DATA_ROOT = Path("/kaggle/working/minari_root") if ON_KAGGLE else PROJECT / "data_minari"
OUT_ZIP = Path("/kaggle/working/minari_mujoco10.zip") if ON_KAGGLE else PROJECT / "archive" / "minari_mujoco10.zip"


def say(msg: str) -> None:
    print(f"[ZIP10 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    # Minari 0.5.x đọc biến này lúc dùng; phải đặt trước khi import.
    os.environ["MINARI_DATASETS_PATH"] = str(DATA_ROOT.resolve())
    try:
        import minari
    except ImportError:
        sys.exit('Thiếu minari: python -m pip install "minari[all]==0.5.3" mujoco==3.2.3 gymnasium==1.2.3')
    say(f"minari {minari.__version__} | data_root={DATA_ROOT} | out={OUT_ZIP}")

    local = set(minari.list_local_datasets())
    for dsid in DATASET_IDS:
        if dsid in local:
            say(f"có sẵn   {dsid}")
            continue
        say(f"tải      {dsid} ...")
        try:
            minari.download_dataset(dsid)
        except Exception as exc:  # thiếu extra remote hoặc sai ID
            sys.exit(f"Tải {dsid} lỗi: {exc!r}\nThử: pip install \"minari[all]==0.5.3\" rồi chạy lại.")

    files: list[tuple[Path, str]] = []
    info: dict[str, dict] = {}
    for dsid in DATASET_IDS:
        ds = minari.load_dataset(dsid)
        info[dsid] = {"episodes": int(ds.total_episodes), "transitions": int(ds.total_steps)}
        folder = DATA_ROOT / dsid / "data"
        for name in ("main_data.hdf5", "metadata.json"):
            p = folder / name
            if not p.is_file():
                sys.exit(f"Thiếu file {p}")
            files.append((p, f"{TOP}/{dsid}/data/{name}"))
        ns = DATA_ROOT / Path(dsid).parent / "namespace_metadata.json"
        arc = f"{TOP}/{Path(dsid).parent.as_posix()}/namespace_metadata.json"
        if ns.is_file() and arc not in {a for _, a in files}:
            files.append((ns, arc))
        say(f"kiểm tra {dsid}: {info[dsid]['episodes']} ep, {info[dsid]['transitions']} transition")

    total = sum(p.stat().st_size for p, _ in files)
    free = shutil.disk_usage(OUT_ZIP.parent if OUT_ZIP.parent.exists() else DATA_ROOT).free
    say(f"{len(files)} file, {total / 2**30:.2f} GiB; ổ trống {free / 2**30:.1f} GiB")
    if free < total * 1.05:
        sys.exit("Không đủ chỗ trống để ghi zip.")

    manifest = {"datasets": info, "files": {}}
    for p, arc in files:
        manifest["files"][arc] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p, arc in files:
            say(f"ghi {arc} ({p.stat().st_size / 2**20:.0f} MiB)")
            z.write(p, arc)
        z.writestr(f"{TOP}/MANIFEST.json", json.dumps(manifest, indent=2))
        z.writestr(f"{TOP}/README.txt",
                   "Minari MuJoCo 10 tap cho TALP-10. Dat MINARI_DATASETS_PATH = thu muc minari_mujoco10 "
                   "(thu muc chua mujoco/). Truyen duong dan nay vao talp10_pro.py --data-root.\n")
    os.replace(tmp, OUT_ZIP)
    say("kiểm tra CRC toàn bộ zip ...")
    with zipfile.ZipFile(OUT_ZIP) as z:
        bad = z.testzip()
    if bad:
        sys.exit(f"CRC lỗi ở {bad}")
    say(f"XONG: {OUT_ZIP} ({OUT_ZIP.stat().st_size / 2**30:.2f} GiB). Upload file này lên Kaggle Datasets.")
    for dsid, v in info.items():
        print(f"  {dsid:32s} {v['episodes']:6d} ep {v['transitions']:9d} transition")


if __name__ == "__main__":
    main()
