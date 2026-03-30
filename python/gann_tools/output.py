from __future__ import annotations

import datetime as dt
import json
from pathlib import Path


def output_dir() -> Path:
    path = Path("output")
    path.mkdir(exist_ok=True)
    return path


def timestamp_now() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def write_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
