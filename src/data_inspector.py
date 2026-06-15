"""Lightweight inspection of tabular Award B data directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


TABULAR_EXTENSIONS = {".csv", ".parquet", ".json", ".jsonl"}


def _read_sample(path: Path, max_rows: int) -> pd.DataFrame | None:
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, nrows=max_rows, low_memory=False)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path).head(max_rows)
        if path.suffix.lower() == ".jsonl":
            return pd.read_json(path, lines=path.suffix.lower() == ".jsonl").head(max_rows)
        if path.suffix.lower() == ".json":
            try:
                return pd.read_json(path).head(max_rows)
            except Exception:
                with path.open("r", encoding="utf-8") as handle:
                    obj = json.load(handle)
                if isinstance(obj, dict):
                    return pd.DataFrame(list(obj.items()), columns=["key", "value"]).head(max_rows)
                if isinstance(obj, list):
                    return pd.DataFrame(obj).head(max_rows)
    except Exception:
        return None
    return None


def _jsonable(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def _inspect_frame(df: pd.DataFrame) -> dict[str, Any]:
    missing = df.isna().mean().to_dict()
    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    object_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_summary: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        numeric_summary[col] = {
            "mean": _jsonable(series.mean()),
            "std": _jsonable(series.std()),
            "min": _jsonable(series.min()),
            "max": _jsonable(series.max()),
        }
    categorical_cardinality = {col: int(df[col].nunique(dropna=True)) for col in object_cols}
    return {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_rates": {col: _jsonable(rate) for col, rate in missing.items()},
        "numeric_summary": numeric_summary,
        "categorical_cardinality": categorical_cardinality,
    }


def inspect_data_dir(data_dir: str | Path, max_rows: int = 1000) -> dict[str, Any]:
    """List files and compute lightweight JSON-serializable table diagnostics."""
    root = Path(data_dir)
    result: dict[str, Any] = {
        "data_dir": str(root),
        "exists": root.exists(),
        "files": {},
        "tables": {},
        "warnings": [],
    }
    if not root.exists():
        result["warnings"].append(f"Data directory does not exist: {root}")
        return result

    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        rel = path.relative_to(root).as_posix()
        record = {
            "path": str(path),
            "relative_path": rel,
            "suffix": path.suffix.lower(),
            "size_bytes": int(path.stat().st_size),
        }
        result["files"][rel] = record
        if path.suffix.lower() in TABULAR_EXTENSIONS:
            df = _read_sample(path, max_rows=max_rows)
            if df is not None:
                result["tables"][rel] = _inspect_frame(df)
            else:
                result["warnings"].append(f"Could not read table sample: {rel}")

    sample_keys = [key for key in result["tables"] if "sample" in key.lower() and "submission" in key.lower()]
    if sample_keys:
        result["sample_submission_row_count"] = result["tables"][sample_keys[0]]["shape"][0]
    return result
