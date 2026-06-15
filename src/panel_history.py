"""Leakage-safe generic panel target-history features for Award B."""

from __future__ import annotations

from typing import Any
import re

import numpy as np
import pandas as pd

from .time_resolution import apply_time_order, normalize_time_order as _heuristic_normalize_time_order


DEFAULT_LAGS = [1, 2, 3, 6, 12]
DEFAULT_WINDOWS = [3, 6, 12]


def _unique_existing(columns: list[str], df: pd.DataFrame | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for col in columns:
        if not col or col in seen:
            continue
        if df is not None and col not in df.columns:
            continue
        seen.add(col)
        out.append(col)
    return out


def detect_panel_capability(schema: dict) -> dict:
    """Return whether target-history features can be built safely."""
    time_col = schema.get("time_column")
    target_col = schema.get("target_column")
    group_cols = [
        col
        for col in _unique_existing((schema.get("entity_columns") or []) + (schema.get("category_columns") or []))
        if col not in {time_col, target_col, schema.get("row_id_column")}
    ]
    warnings: list[str] = []
    if not time_col:
        warnings.append("No time column was inferred.")
    if not target_col:
        warnings.append("No target column was inferred.")
    if not group_cols:
        warnings.append("No entity/category group columns were inferred.")
    enabled = bool(time_col and target_col and group_cols)
    confidence = 0.0
    if enabled:
        confidence = 0.65
        confidence += min(0.2, 0.05 * len(group_cols))
        confidence += 0.1 if schema.get("confidence", {}).get("time", 0) >= 0.5 else 0
        confidence = min(confidence, 0.95)
    return {
        "enabled": enabled,
        "reason": "panel structure detected" if enabled else "; ".join(warnings),
        "time_column": time_col,
        "target_column": target_col,
        "group_columns": group_cols,
        "confidence": confidence,
        "warnings": warnings,
    }


def normalize_time_order(values: pd.Series, schema: dict | None = None) -> pd.Series:
    """Normalize time values, preferring schema-provided canonical mappings."""
    if schema:
        return apply_time_order(values, schema)
    return _heuristic_normalize_time_order(values)


def _feature_columns(lags: list[int], windows: list[int]) -> list[str]:
    cols = ["target_latest_observed"]
    cols.extend(f"target_lag_{lag}" for lag in lags)
    cols.extend(f"target_roll_mean_{window}" for window in windows)
    cols.extend(f"target_roll_median_{window}" for window in windows)
    cols.extend(f"target_roll_std_{window}" for window in windows if window in {3, 6})
    cols.extend(f"target_roll_min_{window}" for window in windows if window == 6)
    cols.extend(f"target_roll_max_{window}" for window in windows if window == 6)
    cols.extend(
        [
            "target_recent_delta_1",
            "target_recent_delta_3",
            "target_last_minus_roll_mean_3",
            "target_last_minus_roll_mean_6",
            "target_history_count",
            "target_history_missing_rate",
            "horizon_index",
        ]
    )
    return list(dict.fromkeys(cols))


def _safe_feature_token(value: Any) -> str:
    token = re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_").lower()
    return token or "missing"


def _cross_category_feature_columns(categories: list[Any]) -> list[str]:
    cols: list[str] = []
    for category in categories:
        token = _safe_feature_token(category)
        cols.extend(
            [
                f"cc_{token}_lag_1",
                f"cc_{token}_lag_2",
                f"cc_{token}_roll_mean_3",
                f"cc_{token}_roll_mean_6",
            ]
        )
    return list(dict.fromkeys(cols))


def _cross_category_capability(schema: dict, df: pd.DataFrame | None = None) -> dict[str, Any]:
    time_col = schema.get("time_column")
    target_col = schema.get("target_column")
    entity_cols = [
        col
        for col in _unique_existing(schema.get("entity_columns") or [], df)
        if col not in {time_col, target_col, schema.get("row_id_column")}
    ]
    category_cols = [
        col
        for col in _unique_existing(schema.get("category_columns") or [], df)
        if col not in {time_col, target_col, schema.get("row_id_column")}
    ]
    warnings: list[str] = []
    if not time_col:
        warnings.append("No time column was inferred.")
    if not target_col:
        warnings.append("No target column was inferred.")
    if not entity_cols:
        warnings.append("No entity columns were inferred.")
    if len(category_cols) != 1:
        warnings.append("Cross-category history requires exactly one category column.")
    enabled = bool(time_col and target_col and entity_cols and len(category_cols) == 1)
    return {
        "enabled": enabled,
        "reason": "cross-category panel structure detected" if enabled else "; ".join(warnings),
        "time_column": time_col,
        "target_column": target_col,
        "entity_columns": entity_cols,
        "category_column": category_cols[0] if len(category_cols) == 1 else None,
        "warnings": warnings,
    }


def _empty_features(index: pd.Index, lags: list[int], windows: list[int]) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=_feature_columns(lags, windows), dtype=float)


def _empty_cross_category_features(index: pd.Index, categories: list[Any]) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=index, columns=_cross_category_feature_columns(categories), dtype=float)


def _group_key(row: pd.Series, group_cols: list[str]) -> tuple[Any, ...]:
    return tuple(row.get(col) for col in group_cols)


def _history_stats(values: pd.Series, lags: list[int], windows: list[int]) -> dict[str, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float).to_numpy()
    out = {col: np.nan for col in _feature_columns(lags, windows)}
    out["target_history_count"] = float(len(numeric))
    out["target_history_missing_rate"] = 0.0
    if len(numeric) == 0:
        return out
    out["target_latest_observed"] = float(numeric[-1])
    for lag in lags:
        if len(numeric) >= lag:
            out[f"target_lag_{lag}"] = float(numeric[-lag])
    for window in windows:
        if len(numeric) >= 1:
            window_values = numeric[-window:]
            out[f"target_roll_mean_{window}"] = float(np.mean(window_values))
            out[f"target_roll_median_{window}"] = float(np.median(window_values))
            if window in {3, 6} and len(window_values) > 1:
                out[f"target_roll_std_{window}"] = float(np.std(window_values, ddof=1))
            if window == 6:
                out[f"target_roll_min_{window}"] = float(np.min(window_values))
                out[f"target_roll_max_{window}"] = float(np.max(window_values))
    if np.isfinite(out.get("target_lag_1", np.nan)) and np.isfinite(out.get("target_lag_2", np.nan)):
        out["target_recent_delta_1"] = out["target_lag_1"] - out["target_lag_2"]
    if np.isfinite(out.get("target_lag_1", np.nan)) and np.isfinite(out.get("target_lag_3", np.nan)):
        out["target_recent_delta_3"] = out["target_lag_1"] - out["target_lag_3"]
    for window in [3, 6]:
        mean_value = out.get(f"target_roll_mean_{window}", np.nan)
        if np.isfinite(out.get("target_lag_1", np.nan)) and np.isfinite(mean_value):
            out[f"target_last_minus_roll_mean_{window}"] = out["target_lag_1"] - mean_value
    return out


def _history_stats_array(values: list[float] | np.ndarray, lags: list[int], windows: list[int]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    numeric = arr[np.isfinite(arr)]
    out = {col: np.nan for col in _feature_columns(lags, windows)}
    out["target_history_count"] = float(len(numeric))
    out["target_history_missing_rate"] = 0.0
    if len(numeric) == 0:
        return out
    out["target_latest_observed"] = float(numeric[-1])
    for lag in lags:
        if len(numeric) >= lag:
            out[f"target_lag_{lag}"] = float(numeric[-lag])
    for window in windows:
        vals = numeric[-window:]
        if len(vals):
            out[f"target_roll_mean_{window}"] = float(np.mean(vals))
            out[f"target_roll_median_{window}"] = float(np.median(vals))
            if window in {3, 6} and len(vals) > 1:
                out[f"target_roll_std_{window}"] = float(np.std(vals, ddof=1))
            if window == 6:
                out[f"target_roll_min_{window}"] = float(np.min(vals))
                out[f"target_roll_max_{window}"] = float(np.max(vals))
    if np.isfinite(out.get("target_lag_1", np.nan)) and np.isfinite(out.get("target_lag_2", np.nan)):
        out["target_recent_delta_1"] = out["target_lag_1"] - out["target_lag_2"]
    if np.isfinite(out.get("target_lag_1", np.nan)) and np.isfinite(out.get("target_lag_3", np.nan)):
        out["target_recent_delta_3"] = out["target_lag_1"] - out["target_lag_3"]
    for window in [3, 6]:
        mean_value = out.get(f"target_roll_mean_{window}", np.nan)
        if np.isfinite(out.get("target_lag_1", np.nan)) and np.isfinite(mean_value):
            out[f"target_last_minus_roll_mean_{window}"] = out["target_lag_1"] - mean_value
    return out


def _cross_category_stats(values: list[float] | np.ndarray) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    numeric = arr[np.isfinite(arr)]
    if len(numeric) == 0:
        return np.nan, np.nan, np.nan, np.nan
    lag1 = float(numeric[-1])
    lag2 = float(numeric[-2]) if len(numeric) >= 2 else np.nan
    roll3 = float(np.mean(numeric[-3:]))
    roll6 = float(np.mean(numeric[-6:]))
    return lag1, lag2, roll3, roll6


def build_training_cross_category_features(train_df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build same-entity, per-category prior target features for recursive models."""
    capability = _cross_category_capability(schema, train_df)
    diagnostics: dict[str, Any] = {
        "capability": capability,
        "source_policy": "row_past_cross_category_targets_only",
        "validation_target_used": False,
        "warnings": [],
    }
    if not capability["enabled"]:
        diagnostics["warnings"].append(capability["reason"])
        diagnostics["history_feature_count"] = 0
        return pd.DataFrame(index=train_df.index), diagnostics

    entity_cols = list(capability["entity_columns"])
    category_col = capability["category_column"]
    time_col = capability["time_column"]
    target_col = capability["target_column"]
    required = entity_cols + [category_col, time_col, target_col]
    missing = [col for col in required if col not in train_df.columns]
    if missing:
        diagnostics["warnings"].append(f"Missing required cross-category columns: {missing}")
        diagnostics["history_feature_count"] = 0
        return pd.DataFrame(index=train_df.index), diagnostics

    categories = sorted(pd.Series(train_df[category_col]).dropna().astype(str).unique().tolist())
    features = _empty_cross_category_features(train_df.index, categories)
    if not categories:
        diagnostics["warnings"].append("No category values were available for cross-category history.")
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    work = train_df[required].copy()
    work["__time_order"] = normalize_time_order(work[time_col], schema)
    work["__t"] = pd.to_numeric(work[target_col], errors="coerce")
    history: dict[tuple[Any, ...], dict[str, list[float]]] = {}
    rows: list[dict[str, float]] = []
    row_indices: list[Any] = []
    work = work.sort_values(entity_cols + ["__time_order", category_col], kind="mergesort")
    for batch_key, batch in work.groupby(entity_cols + ["__time_order"], dropna=False, sort=False):
        batch_key_tuple = batch_key if isinstance(batch_key, tuple) else (batch_key,)
        entity_key = tuple(batch_key_tuple[: len(entity_cols)])
        entity_history = history.setdefault(entity_key, {})
        for row in batch.itertuples(index=True, name=None):
            original_index = row[0]
            feats: dict[str, float] = {}
            for category in categories:
                token = _safe_feature_token(category)
                lag1, lag2, roll3, roll6 = _cross_category_stats(entity_history.get(category, []))
                feats[f"cc_{token}_lag_1"] = lag1
                feats[f"cc_{token}_lag_2"] = lag2
                feats[f"cc_{token}_roll_mean_3"] = roll3
                feats[f"cc_{token}_roll_mean_6"] = roll6
            rows.append(feats)
            row_indices.append(original_index)
        for category_value, target_value in batch[[category_col, "__t"]].itertuples(index=False, name=None):
            if np.isfinite(float(target_value)):
                entity_history.setdefault(str(category_value), []).append(float(target_value))

    if rows:
        features = pd.DataFrame(rows, index=row_indices, columns=features.columns, dtype=float).reindex(train_df.index)
    diagnostics["history_feature_count"] = int(features.shape[1])
    diagnostics["history_feature_columns"] = features.columns.tolist()
    diagnostics["categories"] = categories
    diagnostics["entity_columns"] = entity_cols
    diagnostics["category_column"] = category_col
    diagnostics["time_column"] = time_col
    diagnostics["time_resolution"] = schema.get("time_resolution")
    diagnostics["missing_rates"] = features.isna().mean().round(6).to_dict()
    return features, diagnostics


def build_history_state(
    train_df: pd.DataFrame,
    schema: dict,
    lags: list[int] = DEFAULT_LAGS,
    windows: list[int] = DEFAULT_WINDOWS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize mutable per-group history for recursive forecasting."""
    capability = detect_panel_capability(schema)
    diagnostics: dict[str, Any] = {
        "capability": capability,
        "source_policy": "history_state_from_training_rows",
        "validation_target_used": False,
        "lags": lags,
        "windows": windows,
        "warnings": [],
    }
    state: dict[str, Any] = {
        "enabled": False,
        "group_columns": [],
        "time_column": None,
        "target_column": None,
        "values": {},
        "times": {},
        "cross_enabled": False,
        "cross_entity_columns": [],
        "cross_category_column": None,
        "cross_categories": [],
        "cross_values": {},
        "cross_times": {},
        "lags": lags,
        "windows": windows,
    }
    if not capability["enabled"]:
        diagnostics["warnings"].append(capability["reason"])
        return state, diagnostics

    time_col = capability["time_column"]
    target_col = capability["target_column"]
    group_cols = _unique_existing(capability["group_columns"], train_df)
    required = group_cols + [time_col, target_col]
    missing = [col for col in required if col not in train_df.columns]
    if missing:
        diagnostics["warnings"].append(f"Missing required panel columns: {missing}")
        return state, diagnostics

    work = train_df[required].copy()
    work["__time_order"] = normalize_time_order(work[time_col], schema)
    work["__t"] = pd.to_numeric(work[target_col], errors="coerce")
    state.update({"enabled": True, "group_columns": group_cols, "time_column": time_col, "target_column": target_col})
    for key, group in work.sort_values(group_cols + ["__time_order"], kind="mergesort").groupby(group_cols, dropna=False, sort=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        state["times"][key_tuple] = pd.to_numeric(group["__time_order"], errors="coerce").to_numpy(dtype=float).tolist()
        state["values"][key_tuple] = pd.to_numeric(group["__t"], errors="coerce").to_numpy(dtype=float).tolist()
    diagnostics["group_count"] = len(state["values"])
    diagnostics["group_columns"] = group_cols
    diagnostics["time_column"] = time_col
    diagnostics["target_column"] = target_col
    cross_capability = _cross_category_capability(schema, train_df)
    diagnostics["cross_category"] = {"capability": cross_capability, "enabled": False, "warnings": []}
    if cross_capability["enabled"]:
        entity_cols = list(cross_capability["entity_columns"])
        category_col = cross_capability["category_column"]
        categories = sorted(pd.Series(train_df[category_col]).dropna().astype(str).unique().tolist())
        state.update(
            {
                "cross_enabled": True,
                "cross_entity_columns": entity_cols,
                "cross_category_column": category_col,
                "cross_categories": categories,
            }
        )
        cross_work = train_df[entity_cols + [category_col, time_col, target_col]].copy()
        cross_work["__time_order"] = normalize_time_order(cross_work[time_col], schema)
        cross_work["__t"] = pd.to_numeric(cross_work[target_col], errors="coerce")
        for key, group in cross_work.sort_values(entity_cols + [category_col, "__time_order"], kind="mergesort").groupby(
            entity_cols + [category_col], dropna=False, sort=False
        ):
            key_tuple = key if isinstance(key, tuple) else (key,)
            *entity_values, category_value = key_tuple
            entity_key = tuple(entity_values)
            category_key = str(category_value)
            state["cross_times"].setdefault(entity_key, {})[category_key] = pd.to_numeric(
                group["__time_order"], errors="coerce"
            ).to_numpy(dtype=float).tolist()
            state["cross_values"].setdefault(entity_key, {})[category_key] = pd.to_numeric(
                group["__t"], errors="coerce"
            ).to_numpy(dtype=float).tolist()
        diagnostics["cross_category"] = {
            "capability": cross_capability,
            "enabled": True,
            "categories": categories,
            "history_feature_count": len(_cross_category_feature_columns(categories)),
            "warnings": [],
        }
    elif cross_capability.get("warnings"):
        diagnostics["cross_category"]["warnings"] = cross_capability.get("warnings") or []
    return state, diagnostics


def build_prediction_history_features_from_state(
    history_state: dict[str, Any],
    pred_df: pd.DataFrame,
    schema: dict,
    lags: list[int] | None = None,
    windows: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build prediction history features from mutable recursive history state."""
    lags = lags or history_state.get("lags") or DEFAULT_LAGS
    windows = windows or history_state.get("windows") or DEFAULT_WINDOWS
    diagnostics: dict[str, Any] = {
        "source_policy": "recursive_history_state_prior_targets_only",
        "validation_target_used": False,
        "lags": lags,
        "windows": windows,
        "warnings": [],
    }
    features = _empty_features(pred_df.index, lags, windows)
    if not history_state.get("enabled"):
        diagnostics["warnings"].append("History state is disabled.")
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    group_cols = list(history_state.get("group_columns") or [])
    time_col = history_state.get("time_column")
    missing = [col for col in group_cols + [time_col] if col not in pred_df.columns]
    if missing:
        diagnostics["warnings"].append(f"Missing prediction panel columns: {missing}")
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    feature_cols = _feature_columns(lags, windows)
    pred_work = pred_df[group_cols + [time_col]].copy()
    pred_work["__time_order"] = normalize_time_order(pred_work[time_col], schema)
    pred_work["__original_index"] = pred_work.index
    missing_groups: set[tuple[Any, ...]] = set()
    rows: list[dict[str, float]] = []
    row_indices: list[Any] = []
    for row in pred_work.sort_values(group_cols + ["__time_order", "__original_index"], kind="mergesort").itertuples(index=False, name=None):
        *group_values, period_value, time_order, original_index = row
        key_tuple = tuple(group_values)
        values = history_state["values"].get(key_tuple)
        times = history_state["times"].get(key_tuple)
        feats = {col: np.nan for col in feature_cols}
        if values is None or times is None:
            missing_groups.add(key_tuple)
            feats["horizon_index"] = 1.0
        else:
            feats.update(_history_stats_array(values, lags, windows))
            finite_times = np.asarray(times, dtype=float)
            finite_times = finite_times[np.isfinite(finite_times)]
            if finite_times.size and np.isfinite(float(time_order)):
                feats["horizon_index"] = max(1.0, float(time_order) - float(np.max(finite_times)))
            else:
                feats["horizon_index"] = 1.0
        rows.append(feats)
        row_indices.append(original_index)

    if rows:
        features = pd.DataFrame(rows, index=row_indices, columns=feature_cols, dtype=float).reindex(pred_df.index)

    if missing_groups:
        diagnostics["warnings"].append(f"{len(missing_groups)} prediction groups had no training history.")
    diagnostics["groups_missing_history"] = int(len(missing_groups))
    diagnostics["history_feature_count"] = int(features.shape[1])
    diagnostics["missing_rates"] = features.isna().mean().round(6).to_dict()
    diagnostics["group_columns"] = group_cols
    diagnostics["time_column"] = time_col
    diagnostics["time_resolution"] = schema.get("time_resolution")
    diagnostics["target_column"] = history_state.get("target_column")
    return features, diagnostics


def build_cross_category_features_from_state(history_state: dict[str, Any], pred_df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build cross-category prediction features from mutable recursive history state."""
    categories = list(history_state.get("cross_categories") or [])
    diagnostics: dict[str, Any] = {
        "source_policy": "recursive_cross_category_state_prior_targets_only",
        "validation_target_used": False,
        "categories": categories,
        "warnings": [],
    }
    features = _empty_cross_category_features(pred_df.index, categories)
    if not history_state.get("cross_enabled") or not categories:
        diagnostics["warnings"].append("Cross-category history state is disabled.")
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    entity_cols = list(history_state.get("cross_entity_columns") or [])
    category_col = history_state.get("cross_category_column")
    time_col = history_state.get("time_column")
    missing = [col for col in entity_cols + [category_col, time_col] if col not in pred_df.columns]
    if missing:
        diagnostics["warnings"].append(f"Missing prediction cross-category columns: {missing}")
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    rows: list[dict[str, float]] = []
    row_indices: list[Any] = []
    work = pred_df[entity_cols + [category_col, time_col]].copy()
    work["__time_order"] = normalize_time_order(work[time_col], schema)
    work["__original_index"] = work.index
    for row in work.sort_values(entity_cols + ["__time_order", category_col, "__original_index"], kind="mergesort").itertuples(
        index=False, name=None
    ):
        *entity_values, _category_value, _period_value, _time_order, original_index = row
        entity_key = tuple(entity_values)
        entity_history = history_state.get("cross_values", {}).get(entity_key, {})
        feats: dict[str, float] = {}
        for category in categories:
            token = _safe_feature_token(category)
            lag1, lag2, roll3, roll6 = _cross_category_stats(entity_history.get(str(category), []))
            feats[f"cc_{token}_lag_1"] = lag1
            feats[f"cc_{token}_lag_2"] = lag2
            feats[f"cc_{token}_roll_mean_3"] = roll3
            feats[f"cc_{token}_roll_mean_6"] = roll6
        rows.append(feats)
        row_indices.append(original_index)

    if rows:
        features = pd.DataFrame(rows, index=row_indices, columns=features.columns, dtype=float).reindex(pred_df.index)
    diagnostics["history_feature_count"] = int(features.shape[1])
    diagnostics["history_feature_columns"] = features.columns.tolist()
    diagnostics["entity_columns"] = entity_cols
    diagnostics["category_column"] = category_col
    diagnostics["time_column"] = time_col
    diagnostics["time_resolution"] = schema.get("time_resolution")
    diagnostics["missing_rates"] = features.isna().mean().round(6).to_dict()
    return features, diagnostics


def append_predictions_to_history_state(history_state: dict[str, Any], pred_df: pd.DataFrame, schema: dict, predictions: np.ndarray) -> None:
    """Append one forecast period's predictions to mutable history state."""
    if not history_state.get("enabled"):
        return
    group_cols = list(history_state.get("group_columns") or [])
    time_col = history_state.get("time_column")
    if not group_cols or not time_col or time_col not in pred_df.columns:
        return
    work = pred_df[group_cols + [time_col]].copy()
    work["__time_order"] = normalize_time_order(work[time_col], schema)
    for row, y_hat in zip(work[group_cols + ["__time_order"]].itertuples(index=False, name=None), np.asarray(predictions, dtype=float)):
        *group_values, time_order = row
        key = tuple(group_values)
        history_state["times"].setdefault(key, []).append(float(time_order) if np.isfinite(time_order) else np.nan)
        history_state["values"].setdefault(key, []).append(float(y_hat))
    if history_state.get("cross_enabled"):
        entity_cols = list(history_state.get("cross_entity_columns") or [])
        category_col = history_state.get("cross_category_column")
        if entity_cols and category_col and all(col in pred_df.columns for col in entity_cols + [category_col, time_col]):
            cross_work = pred_df[entity_cols + [category_col, time_col]].copy()
            cross_work["__time_order"] = normalize_time_order(cross_work[time_col], schema)
            for row, y_hat in zip(
                cross_work[entity_cols + [category_col, "__time_order"]].itertuples(index=False, name=None),
                np.asarray(predictions, dtype=float),
            ):
                *entity_values, category_value, time_order = row
                entity_key = tuple(entity_values)
                category_key = str(category_value)
                history_state["cross_times"].setdefault(entity_key, {}).setdefault(category_key, []).append(
                    float(time_order) if np.isfinite(time_order) else np.nan
                )
                history_state["cross_values"].setdefault(entity_key, {}).setdefault(category_key, []).append(float(y_hat))


def build_training_lag_features(
    train_df: pd.DataFrame,
    schema: dict,
    lags: list[int] = DEFAULT_LAGS,
    windows: list[int] = DEFAULT_WINDOWS,
) -> tuple[pd.DataFrame, dict]:
    """Build training lag features using only prior target rows in each group.

    Vectorised with groupby+shift+rolling. When training targets have no NaN
    (the common case) results are identical to the original row-by-row version.
    With NaN targets the rolling window spans time positions rather than only
    non-NaN observations, but pandas rolling with min_periods=1 still skips NaN
    values when aggregating, so practical differences are minimal.
    """
    capability = detect_panel_capability(schema)
    diagnostics: dict[str, Any] = {
        "capability": capability,
        "source_policy": "row_past_targets_only",
        "validation_target_used": False,
        "lags": lags,
        "windows": windows,
        "warnings": [],
    }
    if not capability["enabled"]:
        diagnostics["warnings"].append(capability["reason"])
        diagnostics["history_feature_count"] = 0
        return _empty_features(train_df.index, lags, windows).iloc[:, 0:0], diagnostics

    time_col = capability["time_column"]
    target_col = capability["target_column"]
    group_cols = _unique_existing(capability["group_columns"], train_df)
    required = group_cols + [time_col, target_col]
    missing = [col for col in required if col not in train_df.columns]
    if missing:
        diagnostics["warnings"].append(f"Missing required panel columns: {missing}")
        diagnostics["history_feature_count"] = 0
        return _empty_features(train_df.index, lags, windows).iloc[:, 0:0], diagnostics

    # Sort so each group's rows are contiguous — required for .values alignment below.
    work = train_df[required].copy()
    work["__time_order"] = normalize_time_order(work[time_col], schema)
    work = work.sort_values(group_cols + ["__time_order"], kind="mergesort")
    work["__gid"] = work.groupby(group_cols, dropna=False, sort=False).ngroup()
    work["__t"] = pd.to_numeric(work[target_col], errors="coerce")

    features = pd.DataFrame(np.nan, index=work.index, columns=_feature_columns(lags, windows), dtype=float)

    g = work.groupby("__gid", sort=False)["__t"]

    # Lag features: shift(k) gives the k-th prior value within each group.
    # .values is safe because groups are contiguous after the sort above.
    features["target_latest_observed"] = g.shift(1).values
    for lag in lags:
        col = f"target_lag_{lag}"
        if col in features.columns:
            features[col] = g.shift(lag).values

    # Rolling stats computed on the shift(1) series so each row excludes itself.
    work["__shifted"] = g.shift(1).values
    gs = work.groupby("__gid", sort=False)["__shifted"]
    for window in windows:
        roll = gs.rolling(window, min_periods=1)
        if f"target_roll_mean_{window}" in features.columns:
            features[f"target_roll_mean_{window}"] = roll.mean().values
        if f"target_roll_median_{window}" in features.columns:
            features[f"target_roll_median_{window}"] = roll.median().values
        if window in {3, 6} and f"target_roll_std_{window}" in features.columns:
            features[f"target_roll_std_{window}"] = gs.rolling(window, min_periods=2).std().values
        if window == 6:
            if f"target_roll_min_{window}" in features.columns:
                features[f"target_roll_min_{window}"] = roll.min().values
            if f"target_roll_max_{window}" in features.columns:
                features[f"target_roll_max_{window}"] = roll.max().values

    # Derived delta / deviation features.
    lag1 = features["target_lag_1"].values if "target_lag_1" in features.columns else np.full(len(features), np.nan)
    lag2 = features["target_lag_2"].values if "target_lag_2" in features.columns else np.full(len(features), np.nan)
    lag3 = features["target_lag_3"].values if "target_lag_3" in features.columns else np.full(len(features), np.nan)
    if "target_recent_delta_1" in features.columns:
        features["target_recent_delta_1"] = lag1 - lag2
    if "target_recent_delta_3" in features.columns:
        features["target_recent_delta_3"] = lag1 - lag3
    if "target_last_minus_roll_mean_3" in features.columns:
        r3 = features["target_roll_mean_3"].values if "target_roll_mean_3" in features.columns else np.full(len(features), np.nan)
        features["target_last_minus_roll_mean_3"] = lag1 - r3
    if "target_last_minus_roll_mean_6" in features.columns:
        r6 = features["target_roll_mean_6"].values if "target_roll_mean_6" in features.columns else np.full(len(features), np.nan)
        features["target_last_minus_roll_mean_6"] = lag1 - r6

    # History count: non-NaN target values strictly before the current row in group.
    valid_arr = work["__t"].notna().astype(float).values
    work["__v"] = valid_arr
    cum_valid = work.groupby("__gid", sort=False)["__v"].cumsum().values
    features["target_history_count"] = cum_valid - valid_arr

    # History missing rate: fraction of NaN among all prior rows in group.
    nan_arr = work["__t"].isna().astype(float).values
    work["__n"] = nan_arr
    cum_nan = work.groupby("__gid", sort=False)["__n"].cumsum().values - nan_arr
    cum_total = work.groupby("__gid", sort=False).cumcount().values
    with np.errstate(invalid="ignore", divide="ignore"):
        features["target_history_missing_rate"] = np.where(cum_total > 0, cum_nan / cum_total, np.nan)

    features["horizon_index"] = 0.0

    # Restore original row order from train_df.
    features = features.reindex(train_df.index)

    diagnostics["history_feature_count"] = int(features.shape[1])
    diagnostics["missing_rates"] = features.isna().mean().round(6).to_dict()
    diagnostics["group_columns"] = group_cols
    diagnostics["time_column"] = time_col
    diagnostics["time_resolution"] = schema.get("time_resolution")
    diagnostics["target_column"] = target_col
    return features, diagnostics


def build_prediction_history_features(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    schema: dict,
    lags: list[int] = DEFAULT_LAGS,
    windows: list[int] = DEFAULT_WINDOWS,
) -> tuple[pd.DataFrame, dict]:
    """Build prediction history features from training target history only."""
    capability = detect_panel_capability(schema)
    diagnostics: dict[str, Any] = {
        "capability": capability,
        "source_policy": "training_history_only_for_prediction",
        "validation_target_used": False,
        "lags": lags,
        "windows": windows,
        "warnings": [],
    }
    features = _empty_features(pred_df.index, lags, windows)
    if not capability["enabled"]:
        diagnostics["warnings"].append(capability["reason"])
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    time_col = capability["time_column"]
    target_col = capability["target_column"]
    group_cols = _unique_existing(capability["group_columns"])
    missing_train = [col for col in group_cols + [time_col, target_col] if col not in train_df.columns]
    missing_pred = [col for col in group_cols if col not in pred_df.columns]
    if time_col not in pred_df.columns:
        missing_pred.append(time_col)
    if missing_train or missing_pred:
        diagnostics["warnings"].append(f"Missing panel columns; train={missing_train}, pred={missing_pred}")
        diagnostics["history_feature_count"] = 0
        return features.iloc[:, 0:0], diagnostics

    train_work = train_df[group_cols + [time_col, target_col]].copy()
    train_work["__time_order"] = normalize_time_order(train_work[time_col], schema)
    history_by_group: dict[tuple[Any, ...], pd.DataFrame] = {}
    max_time_by_group: dict[tuple[Any, ...], float] = {}
    for key, group in train_work.sort_values(group_cols + ["__time_order"], kind="mergesort").groupby(group_cols, dropna=False, sort=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        history_by_group[key_tuple] = group
        max_time_by_group[key_tuple] = float(pd.to_numeric(group["__time_order"], errors="coerce").max())

    pred_work = pred_df[group_cols + [time_col]].copy()
    pred_work["__time_order"] = normalize_time_order(pred_work[time_col], schema)
    pred_work["__original_index"] = pred_work.index
    missing_groups: set[tuple[Any, ...]] = set()
    for key, group in pred_work.sort_values(group_cols + ["__time_order", "__original_index"], kind="mergesort").groupby(group_cols, dropna=False, sort=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        pred_indices = group["__original_index"].values  # all pred-row indices for this group

        train_group = history_by_group.get(key_tuple)
        if train_group is None:
            missing_groups.add(key_tuple)
            features.loc[pred_indices, "horizon_index"] = np.arange(1.0, len(pred_indices) + 1.0)
            continue

        history_values = pd.to_numeric(train_group[target_col], errors="coerce")
        max_train_time = max_time_by_group.get(key_tuple)

        # Compute stats once — they are identical for every pred row in this group.
        stats = _history_stats(history_values, lags, windows)
        stats.pop("horizon_index", None)

        # Batch-assign all stats to every prediction row in the group at once.
        for col, value in stats.items():
            if col in features.columns:
                features.loc[pred_indices, col] = value

        # Vectorised horizon_index: max(1, pred_time - max_train_time).
        pred_times = pd.to_numeric(group["__time_order"], errors="coerce").values.astype(float)
        if max_train_time is not None:
            horizon = np.where(
                np.isfinite(pred_times),
                np.maximum(1.0, pred_times - float(max_train_time)),
                np.arange(1.0, len(pred_indices) + 1.0),
            )
        else:
            horizon = np.arange(1.0, len(pred_indices) + 1.0)
        features.loc[pred_indices, "horizon_index"] = horizon

    if missing_groups:
        diagnostics["warnings"].append(f"{len(missing_groups)} prediction groups had no training history.")
    diagnostics["groups_missing_history"] = int(len(missing_groups))
    diagnostics["history_feature_count"] = int(features.shape[1])
    diagnostics["missing_rates"] = features.isna().mean().round(6).to_dict()
    diagnostics["group_columns"] = group_cols
    diagnostics["time_column"] = time_col
    diagnostics["time_resolution"] = schema.get("time_resolution")
    diagnostics["target_column"] = target_col
    return features, diagnostics


def build_fold_safe_lag_features(
    full_train_df: pd.DataFrame,
    schema: dict,
    fold_train_indices: list[int],
    fold_valid_indices: list[int],
    lags: list[int] = DEFAULT_LAGS,
    windows: list[int] = DEFAULT_WINDOWS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build fold features where validation rows use fold-train history only."""
    train_part = full_train_df.loc[fold_train_indices].copy()
    valid_part = full_train_df.loc[fold_valid_indices].copy()
    train_features, train_diag = build_training_lag_features(train_part, schema, lags=lags, windows=windows)
    valid_features, valid_diag = build_prediction_history_features(train_part, valid_part, schema, lags=lags, windows=windows)
    diagnostics: dict[str, Any] = {
        "validation_target_used": False,
        "source_policy": "fold_train_history_only_for_valid",
        "train": train_diag,
        "valid": valid_diag,
        "valid_lag_missing_rate": float(valid_features.isna().mean().mean()) if not valid_features.empty else None,
        "groups_missing_history": valid_diag.get("groups_missing_history", 0),
        "warnings": (train_diag.get("warnings") or []) + (valid_diag.get("warnings") or []),
    }
    return train_features, valid_features, diagnostics


def audit_lag_feature_safety(diagnostics: dict) -> dict:
    """Audit diagnostics for target-history leakage policy violations."""
    warnings = list(diagnostics.get("warnings") or [])
    validation_target_used = bool(diagnostics.get("validation_target_used", False))
    source_policy = diagnostics.get("source_policy") or diagnostics.get("valid", {}).get("source_policy")
    status = "fail" if validation_target_used else "warning" if warnings else "pass"
    return {
        "status": status,
        "validation_target_used": validation_target_used,
        "source_policy": source_policy,
        "warnings": warnings,
    }
