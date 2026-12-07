"""The owner's chosen everyday model on this machine ('scoreboard [laptop] use <model>').

Stored in data/everyday_model.json. It only takes effect while that model is
installed, so removing a model can never leave XemAi without one.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

PIN_FILE = "everyday_model.json"


def pinned(data_dir: Path) -> str:
    try:
        data = json.loads((Path(data_dir) / PIN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(data.get("model") or "").strip() if isinstance(data, dict) else ""


def set_pin(data_dir: Path, model: str | None) -> None:
    path = Path(data_dir) / PIN_FILE
    if not model:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"model": model, "pinned": time.time()}), encoding="utf-8")
    os.replace(tmp, path)


def match(names: list[str], wanted: str) -> str:
    key = str(wanted or "").lower().removesuffix(":latest")
    return next((n for n in names if n.lower().removesuffix(":latest") == key), "") if key else ""
