"""Validation strategy registry and fold builders for Award B."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .metrics import mean_absolute_error_safe
from .panel_history import build_fold_safe_lag_features, normalize_time_order


def _group_columns(schema: dict, train_df: pd.DataFrame | None = None) -> list[str]:
    blocked = {schema.get("row_id_column"), schema.get("target_column"), schema.get("time_column"), None}
    columns = list(dict.fromkeys((schema.get("entity_columns") or []) + (schema.get("category_columns") or [])))
    columns = [col for col in columns if col not in blocked]
    if train_df is not None:
        columns = [col for col in columns if col in train_df.columns]
    return columns


def _time_values(train_df: pd.DataFrame, time_col: str, schema: dict | None = None) -> list[Any]:
    frame = pd.DataFrame({"period": train_df[time_col].dropna().drop_duplicates()})
    if frame.empty:
        return []
    frame["order"] = normalize_time_order(frame["period"], schema)
    frame = frame.sort_values(["order", "period"], kind="mergesort")
    return frame["period"].tolist()


def infer_prediction_horizon_periods(pred_df: pd.DataFrame | None, schema: dict) -> int | None:
    """Infer forecast horizon from unique prediction time periods."""
    if pred_df is None:
        return None
    time_col = schema.get("time_column")
    if not time_col or time_col not in pred_df.columns:
        return None
    periods = _time_values(pred_df, time_col, schema)
    return len(periods) if periods else None


def _indices_for_periods(train_df: pd.DataFrame, time_col: str, periods: list[Any]) -> list[Any]:
    return train_df.index[train_df[time_col].isin(set(periods))].tolist()


def _make_fold(fold_id: str, strategy: str, train_indices: list[Any], valid_indices: list[Any], **extra) -> dict:
    return {
        "fold_id": fold_id,
        "strategy": strategy,
        "train_indices": list(train_indices),
        "valid_indices": list(valid_indices),
        "train_periods": [str(item) for item in extra.get("train_periods", [])],
        "valid_periods": [str(item) for item in extra.get("valid_periods", [])],
        "heldout_groups": [str(item) for item in extra.get("heldout_groups", [])],
        "notes": extra.get("notes", []),
        "is_primary": bool(extra.get("is_primary", True)),
    }


def detect_validation_capability(train_df: pd.DataFrame, schema: dict) -> dict:
    """Inspect data and recommend a validation strategy."""
    warnings: list[str] = []
    n_rows = int(len(train_df))
    time_col = schema.get("time_column")
    has_time = bool(time_col and time_col in train_df.columns)
    time_values = _time_values(train_df, time_col, schema) if has_time else []
    group_cols = _group_columns(schema, train_df)
    n_groups = int(train_df[group_cols].drop_duplicates().shape[0]) if group_cols else None

    strategies: list[str] = []
    if has_time and len(time_values) >= 4:
        strategies.append("time_last_block")
        if len(time_values) >= 12:
            strategies.extend(["time_multi_origin", "time_expanding_window"])
    if n_groups is not None and n_groups >= 4:
        strategies.append("group_holdout")
    if n_rows >= 20:
        strategies.append("random_holdout")
    strategies.append("none")

    if has_time and len(time_values) >= 12:
        primary = "time_multi_origin"
    elif has_time and 4 <= len(time_values) < 12:
        primary = "time_last_block"
    elif n_groups is not None and n_groups >= 4:
        primary = "group_holdout"
    elif n_rows >= 20:
        primary = "random_holdout"
    else:
        primary = "none"
        warnings.append("Dataset is too small or lacks usable validation structure.")

    return {
        "has_time": has_time,
        "has_panel_groups": bool(group_cols),
        "has_category_blocks": bool([col for col in schema.get("category_columns") or [] if col in train_df.columns]),
        "n_rows": n_rows,
        "n_time_values": len(time_values) if has_time else None,
        "n_groups": n_groups,
        "recommended_primary": primary,
        "supported_strategies": strategies,
        "warnings": warnings,
    }


def _time_last_block_folds(
    train_df: pd.DataFrame,
    time_col: str,
    holdout_fraction: float,
    min_train_periods: int,
    horizon_periods: int | None = None,
    schema: dict | None = None,
    is_primary: bool = True,
) -> list[dict]:
    periods = _time_values(train_df, time_col, schema)
    if len(periods) < 4:
        return []
    holdout_count = int(horizon_periods) if horizon_periods and horizon_periods > 0 else max(1, int(np.ceil(len(periods) * holdout_fraction)))
    holdout_count = min(holdout_count, max(1, len(periods) - min_train_periods))
    train_periods = periods[:-holdout_count]
    valid_periods = periods[-holdout_count:]
    if not train_periods or not valid_periods:
        return []
    return [
        _make_fold(
            "time_last_block_0",
            "time_last_block",
            _indices_for_periods(train_df, time_col, train_periods),
            _indices_for_periods(train_df, time_col, valid_periods),
            train_periods=train_periods,
            valid_periods=valid_periods,
            is_primary=is_primary,
        )
    ]


def _time_multi_origin_folds(
    train_df: pd.DataFrame,
    time_col: str,
    holdout_fraction: float,
    max_folds: int,
    min_train_periods: int,
    strategy_name: str = "time_multi_origin",
    horizon_periods: int | None = None,
    schema: dict | None = None,
    is_primary: bool = True,
) -> list[dict]:
    periods = _time_values(train_df, time_col, schema)
    n_periods = len(periods)
    if n_periods < 12:
        return []
    block = int(horizon_periods) if horizon_periods and horizon_periods > 0 else max(1, int(round(n_periods * holdout_fraction)))
    block = min(block, max(1, (n_periods - min_train_periods) // 2))
    possible = max(1, (n_periods - min_train_periods) // block)
    fold_count = max(2, min(max_folds, possible))
    start = n_periods - block * fold_count
    folds: list[dict] = []
    for i in range(fold_count):
        valid_start = start + i * block
        valid_end = min(n_periods, valid_start + block)
        train_periods = periods[:valid_start]
        valid_periods = periods[valid_start:valid_end]
        if len(train_periods) < min_train_periods or not valid_periods:
            continue
        folds.append(
            _make_fold(
                f"{strategy_name}_{i}",
                strategy_name,
                _indices_for_periods(train_df, time_col, train_periods),
                _indices_for_periods(train_df, time_col, valid_periods),
                train_periods=train_periods,
                valid_periods=valid_periods,
                is_primary=is_primary,
            )
        )
    return folds


def _group_holdout_folds(
    train_df: pd.DataFrame,
    group_cols: list[str],
    random_state: int,
    max_folds: int,
    holdout_fraction: float,
    is_primary: bool = True,
) -> list[dict]:
    if not group_cols:
        return []
    groups = train_df[group_cols].drop_duplicates().reset_index(drop=True)
    if len(groups) < 4:
        return []
    rng = np.random.default_rng(random_state)
    order = np.arange(len(groups))
    rng.shuffle(order)
    holdout_count = max(1, int(np.ceil(len(groups) * holdout_fraction)))
    fold_count = min(max_folds, max(1, len(groups) // holdout_count))
    key_series = train_df[group_cols].astype(str).agg("||".join, axis=1)
    group_keys = groups.astype(str).agg("||".join, axis=1).tolist()
    folds: list[dict] = []
    for i in range(fold_count):
        selected = order[i * holdout_count : (i + 1) * holdout_count]
        if len(selected) == 0:
            continue
        heldout = [group_keys[int(group_index)] for group_index in selected]
        valid_mask = key_series.isin(set(heldout))
        train_indices = train_df.index[~valid_mask].tolist()
        valid_indices = train_df.index[valid_mask].tolist()
        if train_indices and valid_indices:
            folds.append(
                _make_fold(
                    f"group_holdout_{i}",
                    "group_holdout",
                    train_indices,
                    valid_indices,
                    heldout_groups=heldout,
                    is_primary=is_primary,
                )
            )
    return folds


def _random_holdout_fold(train_df: pd.DataFrame, random_state: int, holdout_fraction: float, is_primary: bool = True) -> list[dict]:
    if len(train_df) < 20:
        return []
    rng = np.random.default_rng(random_state)
    indices = np.array(train_df.index.tolist())
    rng.shuffle(indices)
    valid_size = max(1, int(round(len(indices) * holdout_fraction)))
    valid_indices = sorted(indices[:valid_size].tolist())
    train_indices = sorted(indices[valid_size:].tolist())
    if not train_indices or not valid_indices:
        return []
    return [_make_fold("random_holdout_0", "random_holdout", train_indices, valid_indices, is_primary=is_primary)]


def build_validation_plan(
    train_df: pd.DataFrame,
    schema: dict,
    strategy: str = "auto",
    random_state: int = 42,
    max_folds: int = 5,
    min_train_periods: int = 6,
    holdout_fraction: float = 0.2,
    validation_horizon_periods: int | None = None,
    include_diagnostic_folds: bool = True,
) -> dict:
    """Build validation folds for forecasting, grouped, or tabular data."""
    warnings: list[str] = []
    capability = detect_validation_capability(train_df, schema)
    selected = capability["recommended_primary"] if strategy == "auto" else strategy
    if selected not in capability["supported_strategies"] and selected != "none":
        warnings.append(f"Requested validation strategy `{selected}` is not available; falling back to auto.")
        selected = capability["recommended_primary"]

    time_col = schema.get("time_column") if capability["has_time"] else None
    group_cols = _group_columns(schema, train_df)
    folds: list[dict] = []
    if selected == "time_multi_origin" and time_col:
        folds = _time_multi_origin_folds(
            train_df,
            time_col,
            holdout_fraction,
            max_folds,
            min_train_periods,
            "time_multi_origin",
            validation_horizon_periods,
            schema,
            True,
        )
        if not folds:
            warnings.append("time_multi_origin was unavailable; using time_last_block.")
            selected = "time_last_block"
    if selected == "time_expanding_window" and time_col:
        folds = _time_multi_origin_folds(
            train_df,
            time_col,
            holdout_fraction,
            max_folds,
            min_train_periods,
            "time_expanding_window",
            validation_horizon_periods,
            schema,
            True,
        )
        if not folds:
            warnings.append("time_expanding_window was unavailable; using time_last_block.")
            selected = "time_last_block"
    if selected == "time_last_block" and time_col:
        folds = _time_last_block_folds(train_df, time_col, holdout_fraction, min_train_periods, validation_horizon_periods, schema, True)
    if selected == "group_holdout":
        folds = _group_holdout_folds(train_df, group_cols, random_state, max_folds, holdout_fraction, True)
    if selected == "random_holdout":
        folds = _random_holdout_fold(train_df, random_state, holdout_fraction, True)
    if selected == "none":
        folds = []

    if not folds and selected != "none":
        warnings.append(f"Could not build `{selected}` folds; validation disabled.")
        selected = "none"

    diagnostic_folds: list[dict] = []
    if include_diagnostic_folds and selected.startswith("time_"):
        if group_cols:
            diagnostic_folds.extend(_group_holdout_folds(train_df, group_cols, random_state + 7, 1, holdout_fraction, False))
        diagnostic_folds.extend(_random_holdout_fold(train_df, random_state + 13, holdout_fraction, False))
    all_folds = folds + diagnostic_folds
    primary_ids = [fold["fold_id"] for fold in all_folds if fold.get("is_primary")]
    diagnostic_ids = [fold["fold_id"] for fold in all_folds if not fold.get("is_primary")]
    return {
        "strategy": selected,
        "primary_metric": "mae",
        "folds": all_folds,
        "primary_fold_ids": primary_ids,
        "diagnostic_fold_ids": diagnostic_ids,
        "time_column": time_col,
        "time_resolution": schema.get("time_resolution") if isinstance(schema, dict) else None,
        "validation_horizon_periods": validation_horizon_periods,
        "group_columns": group_cols,
        "category_columns": [col for col in schema.get("category_columns") or [] if col in train_df.columns],
        "warnings": warnings + capability.get("warnings", []),
        "capability": capability,
        "train_indices": all_folds[0]["train_indices"] if all_folds else train_df.index.tolist(),
        "valid_indices": all_folds[0]["valid_indices"] if all_folds else [],
        "holdout_periods": all_folds[0]["valid_periods"] if all_folds else [],
    }


def build_simple_validation_split(train_df: pd.DataFrame, schema: dict, random_state: int = 42) -> dict:
    """Backward-compatible wrapper returning the first validation fold."""
    plan = build_validation_plan(train_df, schema, random_state=random_state, max_folds=1, include_diagnostic_folds=False)
    if not plan["folds"]:
        return {"strategy": "skip", "train_index": train_df.index.tolist(), "valid_index": [], "reason": "Validation unavailable."}
    fold = plan["folds"][0]
    return {
        "strategy": fold["strategy"],
        "train_index": fold["train_indices"],
        "valid_index": fold["valid_indices"],
        "holdout_periods": fold.get("valid_periods", []),
    }


def evaluate_feature_model_with_validation(
    train_df: pd.DataFrame,
    schema: dict,
    feature_mode: str,
    model_config: dict,
    random_state: int = 42,
) -> dict:
    """Return validation feasibility metadata for a feature/model pair."""
    plan = build_validation_plan(train_df, schema, random_state=random_state)
    if not plan.get("primary_fold_ids"):
        return {"status": "skipped", "reason": "validation unavailable", "validation_plan": plan}
    if feature_mode == "basic_plus_panel_history":
        fold = next(item for item in plan["folds"] if item["fold_id"] in plan["primary_fold_ids"])
        try:
            _, _, diagnostics = build_fold_safe_lag_features(train_df, schema, fold["train_indices"], fold["valid_indices"])
            return {
                "status": "ok",
                "validation_plan": plan,
                "leakage_safety": diagnostics,
                "model": model_config.get("name"),
            }
        except Exception as exc:
            return {"status": "skipped", "reason": f"panel validation skipped for safety: {exc}", "validation_plan": plan}
    return {"status": "ok", "validation_plan": plan, "model": model_config.get("name")}
