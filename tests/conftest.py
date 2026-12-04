"""Ensure src/, src/car_rl/, and src/car_rl/legacy_talp10/ are importable in pytest."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for candidate in (
    ROOT / "src",
    ROOT / "src" / "car_rl",
    ROOT / "src" / "car_rl" / "legacy_talp10",
):
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)
