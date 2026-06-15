"""Generic schema inference for Award B tabular datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .time_resolution import infer_time_resolution


ROW_ID_NAMES = {"row_id", "id", "sample_id"}
TARGET_HINTS = ["target", "label", "y", "rate", "value", "outcome", "score", "response"]
TARGET_SUBSTRING_HINTS = ["target", "rate", "value", "outcome", "score", "response"]
TIME_HINTS = ["period", "time", "date", "month", "year", "timestamp", "cycle", "window"]
ENTITY_HINTS = ["jurisdiction", "state", "region", "location", "site", "entity", "unit", "facility", "area", "branch", "service"]
CATEGORY_HINTS = ["category", "type", "class", "block", "group", "kind", "activity", "condition", "event"]
PATH_HINTS = ["image", "path", "file"]


def _load_table(path: Path, max_rows: int | None = 2000) -> pd.DataFrame | None:
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, nrows=max_rows, low_memory=False)
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
            return df.head(max_rows) if max_rows else df
        if path.suffix.lower() == ".jsonl":
            df = pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
            return df.head(max_rows) if max_rows else df
        if path.suffix.lower() == ".json":
            try:
                df = pd.read_json(path)
                return df.head(max_rows) if max_rows else df
            except Exception:
                with path.open("r", encoding="utf-8") as handle:
                    obj = json.load(handle)
                if isinstance(obj, dict):
                    df = pd.DataFrame(list(obj.items()), columns=["key", "value"])
                    return df.head(max_rows) if max_rows else df
                if isinstance(obj, list):
                    df = pd.DataFrame(obj)
                    return df.head(max_rows) if max_rows else df
    except Exception:
        return None
    return None


def _resolve_mentioned_file(data_dir: Path, mentioned: str | None, files: dict[str, Path]) -> str | None:
    if not mentioned:
        return None
    normalized = mentioned.replace("\\", "/").strip("./")
    for rel in files:
        if rel == normalized or rel.endswith(normalized) or normalized.endswith(rel):
            return rel
    candidate = data_dir / mentioned
    if candidate.exists():
        return candidate.relative_to(data_dir).as_posix()
    return None


def _table_meta(path: Path, rel: str, df: pd.DataFrame) -> dict[str, Any]:
    return {
        "path": str(path),
        "relative_path": rel,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


def _find_sample_submission(files: dict[str, Path], tables: dict[str, pd.DataFrame], parsed: dict[str, Any]) -> str | None:
    mentioned = _resolve_mentioned_file(Path(parsed.get("data_dir", "")), parsed.get("sample_submission_file"), files)
    if mentioned:
        return mentioned
    candidates = [rel for rel in tables if "sample" in rel.lower() and "submission" in rel.lower()]
    if candidates:
        return sorted(candidates, key=len)[0]
    candidates = [rel for rel in tables if "submission" in rel.lower()]
    return sorted(candidates, key=len)[0] if candidates else None


def _infer_row_id(sample: pd.DataFrame | None, parsed: dict[str, Any]) -> tuple[str | None, float]:
    parsed_row_id = parsed.get("row_id_column")
    if parsed_row_id and sample is not None and parsed_row_id in sample.columns:
        return parsed_row_id, 1.0
    if sample is not None:
        for col in sample.columns:
            if col.lower() in ROW_ID_NAMES:
                return col, 0.95
        if len(sample.columns) > 0 and sample.iloc[:, 0].is_unique:
            return sample.columns[0], 0.8
    return parsed_row_id, 0.4 if parsed_row_id else 0.0


def _key_like_column(column: str) -> bool:
    lower = column.lower()
    key_hints = TIME_HINTS + ENTITY_HINTS + CATEGORY_HINTS + ["id", "key", "code", "name"]
    return any(hint in lower for hint in key_hints)


def _infer_target(sample: pd.DataFrame | None, tables: dict[str, pd.DataFrame], row_id: str | None, parsed: dict[str, Any]) -> tuple[str | None, float]:
    parsed_target = parsed.get("target_column")
    if parsed_target:
        if any(parsed_target in df.columns for df in tables.values()):
            return parsed_target, 1.0
    if sample is not None:
        non_id = [col for col in sample.columns if col != row_id]
        if len(non_id) == 1:
            return non_id[0], 0.9
        for col in non_id:
            lower = col.lower()
            if lower in TARGET_HINTS or any(hint in lower for hint in TARGET_SUBSTRING_HINTS):
                return col, 0.8
        scored: list[tuple[float, str]] = []
        non_sample_tables = [df for rel, df in tables.items() if sample is None or not df.equals(sample)]
        for index, col in enumerate(non_id):
            score = 0.0
            sample_numeric = pd.to_numeric(sample[col], errors="coerce")
            if sample_numeric.notna().mean() >= 0.8:
                score += 3.0
            appears_in = [df for df in non_sample_tables if col in df.columns]
            if appears_in:
                score += 1.0
                if any(pd.to_numeric(df[col], errors="coerce").notna().mean() >= 0.8 for df in appears_in):
                    score += 1.0
                if len(appears_in) < len(non_sample_tables):
                    score += 1.0
            if _key_like_column(col):
                score -= 3.0
            if index == len(non_id) - 1:
                score += 1.0
            scored.append((score, col))
        if scored:
            best_score, best_col = sorted(scored, key=lambda item: (item[0], non_id.index(item[1])), reverse=True)[0]
            if best_score >= 2.0:
                return best_col, 0.7
    for df in tables.values():
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        for col in numeric_cols:
            lower = col.lower()
            if col != row_id and (lower in TARGET_HINTS or any(hint in lower for hint in TARGET_SUBSTRING_HINTS)):
                return col, 0.65
    return None, 0.0


def _role_files(files: dict[str, Path], tables: dict[str, pd.DataFrame], parsed: dict[str, Any], target: str | None, sample_rel: str | None) -> tuple[str | None, str | None]:
    parsed_train = _resolve_mentioned_file(Path(parsed.get("data_dir", "")), parsed.get("train_file"), files)
    parsed_val = _resolve_mentioned_file(Path(parsed.get("data_dir", "")), parsed.get("validation_file"), files)
    train_rel = parsed_train
    val_rel = parsed_val
    if not train_rel and target:
        containing_target = [rel for rel, df in tables.items() if target in df.columns and rel != sample_rel]
        if containing_target:
            train_rel = sorted(containing_target, key=lambda rel: ("train" not in rel.lower(), len(rel)))[0]
    if not val_rel:
        candidates = [rel for rel in tables if rel != sample_rel and rel != train_rel and any(token in rel.lower() for token in ["val", "valid", "test", "predict", "prediction", "future", "holdout"])]
        if candidates:
            val_rel = sorted(candidates, key=len)[0]
    return train_rel, val_rel


def _column_hints(columns: list[str], hints: list[str]) -> list[str]:
    return [col for col in columns if any(hint in col.lower() for hint in hints)]


def _canonicalize_columns(candidates: list[str], columns: list[str]) -> list[str]:
    by_lower = {col.lower(): col for col in columns}
    canonical: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = by_lower.get(candidate.lower(), candidate)
        if resolved.lower() not in seen:
            seen.add(resolved.lower())
            canonical.append(resolved)
    return canonical


def _text_columns(df: pd.DataFrame) -> list[str]:
    out: list[str] = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        sample = df[col].dropna().astype(str).head(200)
        if sample.empty:
            continue
        if float(sample.str.len().mean()) > 30 or float(sample.str.count(" ").mean()) >= 3:
            out.append(col)
    return out


def _path_columns(df: pd.DataFrame) -> list[str]:
    out: list[str] = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        lower = col.lower()
        sample = df[col].dropna().astype(str).head(200)
        has_path_value = bool(sample.str.lower().str.endswith((".png", ".jpg", ".jpeg", ".webp", ".tif", ".bmp")).any())
        if has_path_value or any(hint in lower for hint in PATH_HINTS):
            out.append(col)
    return out


def infer_schema(data_dir: str | Path, parsed_description: dict[str, Any] | None = None) -> dict[str, Any]:
    """Infer target, IDs, table roles, and basic feature columns."""
    root = Path(data_dir)
    parsed = parsed_description or {}
    parsed["data_dir"] = str(root)
    warnings: list[str] = []
    files = {
        path.relative_to(root).as_posix(): path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".csv", ".parquet", ".json", ".jsonl"}
    }
    tables: dict[str, pd.DataFrame] = {}
    table_meta: dict[str, dict[str, Any]] = {}
    for rel, path in files.items():
        df = _load_table(path)
        if df is None:
            warnings.append(f"Could not read table: {rel}")
            continue
        tables[rel] = df
        table_meta[rel] = _table_meta(path, rel, df)

    sample_rel = _find_sample_submission(files, tables, parsed)
    sample_df = tables.get(sample_rel) if sample_rel else None
    row_id, row_conf = _infer_row_id(sample_df, parsed)
    target, target_conf = _infer_target(sample_df, tables, row_id, parsed)
    train_rel, val_rel = _role_files(files, tables, parsed, target, sample_rel)
    train_df = tables.get(train_rel) if train_rel else None
    val_df = tables.get(val_rel) if val_rel else None

    all_columns: list[str] = []
    for df in [sample_df, train_df, val_df]:
        if df is not None:
            all_columns.extend(df.columns.tolist())
    all_columns = list(dict.fromkeys(all_columns))

    sample_cols = sample_df.columns.tolist() if sample_df is not None else []
    train_cols = train_df.columns.tolist() if train_df is not None else []
    val_cols = val_df.columns.tolist() if val_df is not None else []
    feature_df = val_df if val_df is not None else train_df if train_df is not None else pd.DataFrame()
    text_cols = _text_columns(feature_df)
    path_cols = _path_columns(feature_df)
    non_structural_cols = set(text_cols + path_cols)

    parsed_time_hints = _canonicalize_columns(parsed.get("time_column_hints") or [], all_columns)
    parsed_entity_hints = _canonicalize_columns(parsed.get("entity_column_hints") or [], all_columns)
    parsed_category_hints = _canonicalize_columns(parsed.get("category_column_hints") or [], all_columns)
    time_columns = [
        col
        for col in list(dict.fromkeys(parsed_time_hints + _column_hints(all_columns, TIME_HINTS)))
        if col not in non_structural_cols and col not in {row_id, target}
    ]
    raw_entity_columns = [
        col
        for col in list(dict.fromkeys(parsed_entity_hints + _column_hints(all_columns, ENTITY_HINTS)))
        if col not in non_structural_cols and col not in {row_id, target}
    ]
    raw_category_columns = [
        col
        for col in list(dict.fromkeys(parsed_category_hints + _column_hints(all_columns, CATEGORY_HINTS)))
        if col not in non_structural_cols and col not in {row_id, target}
    ]
    time_column = time_columns[0] if time_columns else None
    observed_time_values = pd.Series(dtype=object)
    if time_column:
        observed_parts = [df[time_column] for df in [train_df, val_df, sample_df] if df is not None and time_column in df.columns]
        if observed_parts:
            observed_time_values = pd.concat(observed_parts, ignore_index=True)
    time_resolution = infer_time_resolution(root, files, tables, time_column, observed_time_values)
    forced_entity = set(parsed_entity_hints)
    forced_category = set(parsed_category_hints)
    category_columns = [
        col
        for col in raw_category_columns
        if col != time_column and (col in forced_category or (col not in forced_entity and col not in raw_entity_columns))
    ]
    entity_columns = [
        col
        for col in raw_entity_columns
        if col != time_column and col not in forced_category and (col not in set(category_columns) or col in forced_entity)
    ]

    join_key_candidates = [
        col
        for col in sample_cols
        if col != row_id and col != target and (col in train_cols or col in val_cols)
    ]
    if not join_key_candidates and train_cols and val_cols:
        join_key_candidates = [col for col in train_cols if col in val_cols and col != target]

    feature_columns = [col for col in val_cols if col not in {row_id, target}]
    if not feature_columns and train_df is not None:
        feature_columns = [col for col in train_df.columns if col not in {row_id, target}]
    numeric_features = [col for col in feature_columns if col in feature_df.select_dtypes(include=["number", "bool"]).columns]
    categorical_features = [
        col
        for col in feature_columns
        if col in feature_df.select_dtypes(include=["object", "string", "category", "bool"]).columns
        and col not in text_cols
        and col not in path_cols
    ]

    if not sample_rel:
        warnings.append("Could not identify a sample submission table.")
    if not train_rel:
        warnings.append("Could not identify a training target table.")
    if not target:
        warnings.append("Could not infer target column.")
    if not row_id:
        warnings.append("Could not infer row ID column.")

    return {
        "data_dir": str(root),
        "files": {rel: {"path": str(path), "suffix": path.suffix.lower(), "size_bytes": int(path.stat().st_size)} for rel, path in files.items()},
        "tables": table_meta,
        "sample_submission": table_meta.get(sample_rel) if sample_rel else None,
        "train_table": table_meta.get(train_rel) if train_rel else None,
        "validation_table": table_meta.get(val_rel) if val_rel else None,
        "sample_submission_path": sample_rel,
        "train_table_path": train_rel,
        "validation_table_path": val_rel,
        "row_id_column": row_id,
        "target_column": target,
        "time_column": time_column,
        "time_resolution": time_resolution,
        "entity_columns": [col for col in entity_columns if col in all_columns],
        "category_columns": [col for col in category_columns if col in all_columns],
        "join_key_candidates": join_key_candidates,
        "feature_columns": feature_columns,
        "numeric_feature_columns": numeric_features,
        "categorical_feature_columns": categorical_features,
        "text_columns": [col for col in text_cols if col in feature_columns],
        "path_columns": [col for col in path_cols if col in feature_columns],
        "warnings": warnings,
        "confidence": {
            "row_id": row_conf,
            "target": target_conf,
            "time": 0.85 if time_column else 0.0,
            "entity": 0.8 if entity_columns else 0.0,
            "category": 0.8 if category_columns else 0.0,
        },
    }


def summarize_schema(schema: dict[str, Any]) -> str:
    """Return a compact human-readable schema summary."""
    lines = [
        "# Schema Inference Summary",
        "",
        f"Data directory: `{schema.get('data_dir')}`",
        f"Sample submission: `{schema.get('sample_submission_path')}`",
        f"Train table: `{schema.get('train_table_path')}`",
        f"Prediction table: `{schema.get('validation_table_path')}`",
        f"Row ID column: `{schema.get('row_id_column')}`",
        f"Target column: `{schema.get('target_column')}`",
        f"Time column: `{schema.get('time_column')}`",
        f"Time order source: `{(schema.get('time_resolution') or {}).get('source')}`",
        f"Entity columns: `{', '.join(schema.get('entity_columns') or [])}`",
        f"Category columns: `{', '.join(schema.get('category_columns') or [])}`",
        f"Join key candidates: `{', '.join(schema.get('join_key_candidates') or [])}`",
    ]
    warnings = schema.get("warnings") or []
    if warnings:
        lines.extend(["", "Warnings:"])
        lines.extend(f"- {warning}" for warning in warnings)
    return "\n".join(lines)
