"""Experiment output helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

from Benchmarks.Paths import E1_DIR as DEFAULT_DATA_DIR


def _safe_arm_filename(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
