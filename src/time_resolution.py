"""Canonical time ordering helpers for generic Award B tables."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TIME_MAP_FILE_HINTS = ("period", "time", "calendar", "date", "month", "cycle", "window")
ORDER_COLUMN_HINTS = ("order", "idx", "index", "number", "seq", "sequence", "rank")
DATE_COLUMN_HINTS = ("date", "month", "time", "period")


def normalize_time_order(values: pd.Series) -> pd.Series:
    """Normalize common time encodings to a sortable numeric order."""
    series = pd.Series(values).copy()
    if series.empty:
        return pd.Series(dtype=float, index=series.index)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() >= 0.8:
        return numeric.astype(float)

    as_text = series.astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().mean() >= 0.8:
        parsed_int = parsed.astype("int64").astype(float)
        parsed_int[parsed.isna()] = np.nan
        return pd.Series(parsed_int, index=series.index, dtype=float)

    trailing_number = as_text.str.extract(r"(\d+)(?!.*\d)", expand=False)
    trailing_numeric = pd.to_numeric(trailing_number, errors="coerce")
    if trailing_numeric.notna().mean() >= 0.8:
        return trailing_numeric.astype(float)

    unique_values = sorted(as_text.dropna().unique().tolist())
    mapping = {value: idx for idx, value in enumerate(unique_values)}
    return as_text.map(mapping).astype(float)


def _value_key(value: Any) -> str:
    return "" if pd.isna(value) else str(value)


def _series_keys(values: pd.Series) -> set[str]:
    return {_value_key(value) for value in values.dropna().unique()}


def _mapping_order(order_values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(order_values, errors="coerce")
    if numeric.notna().mean() >= 0.8:
        return numeric.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(order_values, errors="coerce")
    if parsed.notna().mean() >= 0.8:
        return parsed.rank(method="dense").astype(float)
    return normalize_time_order(order_values)


def _mapping_dates(order_values: pd.Series) -> dict[str, str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(order_values, errors="coerce")
    out: dict[str, str] = {}
    for key, value in parsed.items():
        if pd.notna(value):
            out[str(key)] = value.date().isoformat()
    return out


def _resolution_from_pairs(
    pairs: pd.DataFrame,
    period_col: str,
    order_col: str,
    file_path: str,
    observed_keys: set[str],
) -> dict[str, Any] | None:
    if period_col not in pairs.columns or order_col not in pairs.columns:
        return None
    work = pairs[[period_col, order_col]].dropna().copy()
    if work.empty:
        return None
    period_keys = work[period_col].map(_value_key)
    coverage = len(set(period_keys) & observed_keys) / max(1, len(observed_keys)) if observed_keys else 0.0
    if observed_keys and coverage < 0.5:
        return None

    order_values = work[order_col]
    order = _mapping_order(order_values)
    order_map = {str(period): float(value) for period, value in zip(period_keys, order) if pd.notna(value)}
    if not order_map:
        return None
    date_by_row = _mapping_dates(order_values)
    date_map = {str(period): date_by_row.get(str(idx)) for idx, period in period_keys.items() if date_by_row.get(str(idx))}
    return {
        "source": "mapping_file",
        "mapping_file": file_path,
        "key_column": period_col,
        "value_column": order_col,
        "coverage": round(float(coverage), 6),
        "confidence": 1.0 if coverage >= 0.95 else 0.85,
        "order_map": order_map,
        "date_map": date_map,
    }


def _candidate_columns(columns: list[str], hints: tuple[str, ...]) -> list[str]:
    hinted = [col for col in columns if any(hint in col.lower() for hint in hints)]
    return list(dict.fromkeys(hinted + columns))


def _resolution_from_table(df: pd.DataFrame, rel: str, time_col: str, observed_keys: set[str]) -> dict[str, Any] | None:
    if df.empty or df.shape[1] < 2:
        return None
    columns = df.columns.tolist()
    key_candidates = [col for col in columns if col.lower() == time_col.lower()]
    key_candidates.extend(_candidate_columns(columns, ("period", "time", "id", "key", "code")))
    order_candidates = _candidate_columns(columns, ORDER_COLUMN_HINTS + DATE_COLUMN_HINTS)
    best: dict[str, Any] | None = None
    for key_col in dict.fromkeys(key_candidates):
        for order_col in dict.fromkeys(order_candidates):
            if key_col == order_col:
                continue
            candidate = _resolution_from_pairs(df, key_col, order_col, rel, observed_keys)
            if candidate and (best is None or candidate["coverage"] > best["coverage"]):
                best = candidate
    if best is None and len(columns) == 2:
        first, second = columns
        best = _resolution_from_pairs(df, first, second, rel, observed_keys)
        reverse = _resolution_from_pairs(df, second, first, rel, observed_keys)
        if reverse and (best is None or reverse["coverage"] > best["coverage"]):
            best = reverse
    return best


def _json_to_mapping_frame(path: Path) -> pd.DataFrame | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            obj = json.load(handle)
    except Exception:
        return None
    if isinstance(obj, dict):
        return pd.DataFrame({"key": list(obj.keys()), "value": list(obj.values())})
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    return None


def infer_time_resolution(
    data_dir: str | Path,
    files: dict[str, Path],
    tables: dict[str, pd.DataFrame],
    time_col: str | None,
    observed_values: pd.Series | None = None,
) -> dict[str, Any]:
    """Infer a canonical time ordering source for the selected time column."""
    if not time_col:
        return {"source": "none", "confidence": 0.0, "warnings": ["No time column was inferred."]}

    observed = observed_values if observed_values is not None else pd.Series(dtype=object)
    observed_keys = _series_keys(observed)
    candidates = [
        (rel, path)
        for rel, path in files.items()
        if path.suffix.lower() in {".csv", ".json", ".jsonl", ".parquet"}
        and any(hint in Path(rel).name.lower() for hint in TIME_MAP_FILE_HINTS)
    ]
    candidates = sorted(candidates, key=lambda item: (0 if "map" in Path(item[0]).name.lower() or "calendar" in Path(item[0]).name.lower() else 1, len(item[0])))

    for rel, path in candidates:
        if rel in tables:
            df = tables[rel]
        elif path.suffix.lower() == ".json":
            df = _json_to_mapping_frame(path)
        else:
            df = None
        if df is None:
            continue
        resolution = _resolution_from_table(df, rel, time_col, observed_keys)
        if resolution:
            return resolution

    return {
        "source": "heuristic",
        "confidence": 0.6 if observed_keys else 0.4,
        "method": "numeric_datetime_trailing_number_lexical",
        "warnings": ["No usable time mapping file was detected; using heuristic ordering."],
    }


def apply_time_order(values: pd.Series, schema: dict | None = None) -> pd.Series:
    """Return canonical numeric order, preferring schema mapping metadata."""
    series = pd.Series(values).copy()
    resolution = (schema or {}).get("time_resolution") or {}
    order_map = resolution.get("order_map") or {}
    if order_map:
        mapped = series.map(lambda value: order_map.get(_value_key(value)))
        mapped_numeric = pd.to_numeric(mapped, errors="coerce")
        if mapped_numeric.notna().mean() >= 0.5:
            fallback = normalize_time_order(series)
            return mapped_numeric.fillna(fallback).astype(float)
    return normalize_time_order(series)


def derive_time_features(df: pd.DataFrame, time_col: str | None, schema: dict | None = None) -> pd.DataFrame:
    """Build generic numeric features from the canonical time representation."""
    out = pd.DataFrame(index=df.index)
    if not time_col or time_col not in df.columns:
        return out
    values = df[time_col]
    order = apply_time_order(values, schema)
    if order.notna().any():
        out[f"{time_col}__ordinal"] = order.fillna(order.median()).astype(float)

    resolution = (schema or {}).get("time_resolution") or {}
    date_map = resolution.get("date_map") or {}
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if date_map:
        parsed = pd.to_datetime(values.map(lambda value: date_map.get(_value_key(value))), errors="coerce")
    if parsed.notna().mean() < 0.5:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(values, errors="coerce")

    if parsed.notna().any():
        out[f"{time_col}__year"] = parsed.dt.year.fillna(parsed.dt.year.median()).astype(float)
        out[f"{time_col}__month"] = parsed.dt.month.fillna(0).astype(float)
        out[f"{time_col}__quarter"] = parsed.dt.quarter.fillna(0).astype(float)
        month = parsed.dt.month.fillna(0).astype(float)
        out[f"{time_col}__month_sin"] = np.sin(2 * np.pi * month / 12.0)
        out[f"{time_col}__month_cos"] = np.cos(2 * np.pi * month / 12.0)
    return out
