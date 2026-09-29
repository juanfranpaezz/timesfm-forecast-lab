"""Dataset access: ETTh1 (Electricity Transformer Temperature, hourly).

Source repository: https://github.com/zhouhaoyi/ETDataset
License of the data: Creative Commons Attribution-NoDerivatives 4.0 International
(CC BY-ND 4.0). Redistribution of modified copies is not allowed, so this project
downloads the file on demand and never commits it (see .gitignore).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
DATA_LICENSE = "CC BY-ND 4.0 (https://github.com/zhouhaoyi/ETDataset/blob/main/LICENSE)"
DATA_CITATION = (
    "Zhou, H. et al. (2021). Informer: Beyond Efficient Transformer for Long Sequence "
    "Time-Series Forecasting. AAAI 2021."
)
DEFAULT_TARGET = "OT"  # oil temperature, the canonical ETTh1 target
EXPECTED_COLUMNS = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_PATH = RAW_DIR / "ETTh1.csv"
CHECKSUM_PATH = PROJECT_ROOT / "data" / "checksums.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_series(path: Path = RAW_PATH, column: str = DEFAULT_TARGET) -> pd.Series:
    """Return the target column as a float64 Series indexed by hourly timestamps."""
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"unexpected ETTh1 layout, missing columns: {missing}")
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")[column].astype("float64")
    s.name = column
    if not s.index.is_monotonic_increasing:
        raise ValueError("timestamps are not sorted")
    if s.index.has_duplicates:
        raise ValueError("duplicate timestamps")
    return s


def verify_checksum(path: Path = RAW_PATH, checksum_path: Path = CHECKSUM_PATH) -> bool:
    """True when the file on disk matches the recorded sha256."""
    recorded = json.loads(checksum_path.read_text(encoding="utf-8"))
    return sha256_file(path) == recorded[path.name]["sha256"]
