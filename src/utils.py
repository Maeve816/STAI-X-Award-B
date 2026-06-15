"""Shared utility helpers for Award B."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a directory and return it as a Path."""
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def to_jsonable(value: Any) -> Any:
    """Convert common numpy/pandas objects to JSON-serializable values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return val if np.isfinite(val) else None
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.tolist()
    if pd.isna(value) if not isinstance(value, (str, bytes, list, dict, tuple, set)) else False:
        return None
    return value


def write_json(path: str | Path, value: Any) -> Path:
    """Write pretty JSON after coercing values to serializable forms."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(to_jsonable(value), indent=2, ensure_ascii=True), encoding="utf-8")
    return destination


class TimeBudget:
    """Small helper for priority scheduling under a soft wall-clock budget."""

    def __init__(self, max_seconds: float | None = None):
        self.max_seconds = float(max_seconds) if max_seconds else None
        self.start_time = time.perf_counter()
        self.marks: list[dict[str, Any]] = []

    def elapsed(self) -> float:
        """Return elapsed seconds since creation."""
        return time.perf_counter() - self.start_time

    def remaining(self) -> float | None:
        """Return remaining seconds, or None when no budget was provided."""
        if self.max_seconds is None:
            return None
        return max(0.0, self.max_seconds - self.elapsed())

    def should_stop_optional(self, buffer_seconds: float = 300) -> bool:
        """Return True when optional work should be skipped."""
        remaining = self.remaining()
        return False if remaining is None else remaining <= buffer_seconds

    def mark(self, stage_name: str) -> dict[str, Any]:
        """Record and return a timing mark for diagnostics."""
        item = {
            "stage": stage_name,
            "elapsed_seconds": round(self.elapsed(), 3),
            "remaining_seconds": None if self.remaining() is None else round(self.remaining(), 3),
        }
        self.marks.append(item)
        return item
