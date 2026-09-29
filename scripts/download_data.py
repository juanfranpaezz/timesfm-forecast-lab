"""Download ETTh1.csv from the ETDataset GitHub repository and record its sha256.

Usage:  python scripts/download_data.py
The raw file lands in data/raw/ (gitignored, CC BY-ND 4.0); the checksum is written to
data/checksums.json so a later run can verify the download byte-for-byte.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmlab.data import (  # noqa: E402
    CHECKSUM_PATH,
    DATA_CITATION,
    DATA_LICENSE,
    DATA_URL,
    RAW_DIR,
    RAW_PATH,
    load_series,
    sha256_file,
)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        print(f"downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL, timeout=120) as resp, open(RAW_PATH, "wb") as out:
            out.write(resp.read())
    else:
        print(f"already present: {RAW_PATH}")

    digest = sha256_file(RAW_PATH)
    s = load_series(RAW_PATH)
    record = {
        RAW_PATH.name: {
            "sha256": digest,
            "bytes": RAW_PATH.stat().st_size,
            "rows": int(len(s)),
            "first_timestamp": str(s.index[0]),
            "last_timestamp": str(s.index[-1]),
            "url": DATA_URL,
            "license": DATA_LICENSE,
            "citation": DATA_CITATION,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    }
    if CHECKSUM_PATH.exists():
        previous = json.loads(CHECKSUM_PATH.read_text(encoding="utf-8"))
        old = previous.get(RAW_PATH.name, {}).get("sha256")
        if old and old != digest:
            print(f"CHECKSUM MISMATCH: recorded {old}, got {digest}", file=sys.stderr)
            return 2
        record[RAW_PATH.name]["downloaded_utc"] = previous[RAW_PATH.name].get(
            "downloaded_utc", record[RAW_PATH.name]["downloaded_utc"]
        )
    CHECKSUM_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"sha256 {digest}")
    print(f"rows {len(s)}  span {s.index[0]} .. {s.index[-1]}")
    print(f"checksum recorded at {CHECKSUM_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
