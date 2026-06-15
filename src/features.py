"""CPU-friendly feature construction for Award B."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .panel_history import (
    append_predictions_to_history_state,
    audit_lag_feature_safety,
    build_cross_category_features_from_state,
    build_history_state,
    build_fold_safe_lag_features,
    build_prediction_history_features,
    build_prediction_history_features_from_state,
    build_training_cross_category_features,
    build_training_lag_features,
    detect_panel_capability,
)
from .time_resolution import derive_time_features
from .time_resolution import apply_time_order


def _make_text_features(df: pd.DataFrame, text_columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in text_columns:
        if col not in df.columns:
            continue
        values = df[col].fillna("").astype(str)
        out[f"{col}__is_empty"] = values.str.strip().eq("").astype(int)
        out[f"{col}__char_count"] = values.str.len().astype(float)
        out[f"{col}__word_count"] = values.str.split().str.len().astype(float)
    return out


def _make_time_features(df: pd.DataFrame, time_col: str | None, schema: dict | None = None) -> pd.DataFrame:
    return derive_time_features(df, time_col, schema)


def _compatible_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _schema_with_extra_features(schema: dict, extra_columns: list[str]) -> dict:
    out = dict(schema)
    existing = list(out.get("feature_columns") or [])
    out["feature_columns"] = list(dict.fromkeys(existing + extra_columns))
    out["numeric_feature_columns"] = list(dict.fromkeys(list(out.get("numeric_feature_columns") or []) + extra_columns))
    return out


def build_basic_tabular_features(train_df: pd.DataFrame, pred_df: pd.DataFrame, schema: dict):
    """Build simple numeric, categorical, text-length, and time-derived features."""
    target = schema.get("target_column")
    y_train = pd.to_numeric(train_df[target], errors="coerce") if target in train_df.columns else pd.Series(dtype=float)
    base_exclude = {schema.get("row_id_column"), target}
    feature_candidates = [
        col
        for col in (schema.get("feature_columns") or [])
        if col in train_df.columns and col in pred_df.columns and col not in base_exclude
    ]
    if not feature_candidates:
        feature_candidates = [
            col
            for col in train_df.columns
            if col in pred_df.columns and col not in base_exclude
        ]

    train_base = train_df[feature_candidates].copy()
    pred_base = pred_df[feature_candidates].copy()
    text_cols = [col for col in schema.get("text_columns", []) if col in feature_candidates]
    path_cols = [col for col in schema.get("path_columns", []) if col in feature_candidates]
    categorical_cols = [
        col
        for col in feature_candidates
        if col in train_base.select_dtypes(include=["object", "string", "category", "bool"]).columns
        and col not in text_cols
        and col not in path_cols
    ]
    numeric_cols = [
        col
        for col in feature_candidates
        if col in train_base.select_dtypes(include=["number", "bool"]).columns
        and col not in categorical_cols
    ]

    notes: list[str] = []
    extra_train = [_make_text_features(train_df, text_cols), _make_time_features(train_df, schema.get("time_column"), schema)]
    extra_pred = [_make_text_features(pred_df, text_cols), _make_time_features(pred_df, schema.get("time_column"), schema)]
    train_extra_df = pd.concat(extra_train, axis=1) if extra_train else pd.DataFrame(index=train_df.index)
    pred_extra_df = pd.concat(extra_pred, axis=1) if extra_pred else pd.DataFrame(index=pred_df.index)
    extra_numeric_cols = train_extra_df.columns.tolist()
    if extra_numeric_cols:
        train_base = pd.concat([train_base, train_extra_df], axis=1)
        pred_base = pd.concat([pred_base, pred_extra_df], axis=1)
        numeric_cols.extend(extra_numeric_cols)
        notes.append(f"Added derived text/time numeric features: {len(extra_numeric_cols)}.")
    if text_cols:
        notes.append("Used text length/count features only; no semantic text features.")
    if path_cols:
        notes.append("Detected path/image-like columns but did not load image content.")

    transformers = []
    if numeric_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _compatible_one_hot_encoder()),
                    ]
                ),
                categorical_cols,
            )
        )

    if not transformers:
        train_base["__constant"] = 1.0
        pred_base["__constant"] = 1.0
        numeric_cols = ["__constant"]
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_cols))
        notes.append("No usable feature columns were inferred; used a constant feature.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
    X_train = preprocessor.fit_transform(train_base)
    X_pred = preprocessor.transform(pred_base)
    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    return {
        "X_train": np.asarray(X_train, dtype=float),
        "y_train": y_train.to_numpy(dtype=float),
        "X_pred": np.asarray(X_pred, dtype=float),
        "feature_names": feature_names,
        "preprocessing_notes": notes,
        "feature_columns_used": feature_candidates,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "text_columns": text_cols,
        "path_columns": path_cols,
        "preprocessor": preprocessor,
    }


def transform_basic_tabular_features(df: pd.DataFrame, schema: dict, fitted: dict) -> np.ndarray:
    """Transform rows with a preprocessor fitted by build_basic_tabular_features."""
    feature_candidates = list(fitted.get("feature_columns_used") or [])
    static_base = fitted.get("static_pred_base")
    dynamic_cols = set(fitted.get("dynamic_feature_columns") or [])
    if static_base is not None:
        base = static_base.reindex(df.index).copy()
        for col in feature_candidates:
            if col in dynamic_cols and col in df.columns:
                base[col] = df[col]
            elif col not in base.columns:
                base[col] = df[col] if col in df.columns else np.nan
    else:
        base = pd.DataFrame(index=df.index)
        for col in feature_candidates:
            base[col] = df[col] if col in df.columns else np.nan
        text_cols = [col for col in schema.get("text_columns", []) if col in feature_candidates]
        extra_df = pd.concat(
            [_make_text_features(df, text_cols), _make_time_features(df, schema.get("time_column"), schema)],
            axis=1,
        )
        if not extra_df.empty:
            base = pd.concat([base, extra_df], axis=1)
    X = fitted["preprocessor"].transform(base)
    return np.asarray(X, dtype=float)


def prepare_static_transform_base(df: pd.DataFrame, schema: dict, fitted: dict, dynamic_columns: list[str]) -> pd.DataFrame:
    """Precompute non-recursive transform columns for repeated period transforms."""
    feature_candidates = list(fitted.get("feature_columns_used") or [])
    dynamic = set(dynamic_columns)
    base = pd.DataFrame(index=df.index)
    for col in feature_candidates:
        if col in dynamic:
            continue
        base[col] = df[col] if col in df.columns else np.nan
    text_cols = [col for col in schema.get("text_columns", []) if col in feature_candidates]
    extra_df = pd.concat(
        [_make_text_features(df, text_cols), _make_time_features(df, schema.get("time_column"), schema)],
        axis=1,
    )
    if not extra_df.empty:
        base = pd.concat([base, extra_df], axis=1)
    return base


def _validation_indices(validation_plan: dict | None) -> tuple[list[Any], list[Any]]:
    if not validation_plan:
        return [], []
    train_indices = validation_plan.get("train_indices") or validation_plan.get("train_index") or []
    valid_indices = validation_plan.get("valid_indices") or validation_plan.get("valid_index") or []
    return list(train_indices), list(valid_indices)


def build_fold_features(
    full_train_df: pd.DataFrame,
    schema: dict,
    fold: dict,
    feature_mode: str,
    enable_panel_history: bool = True,
) -> dict:
    """Build one fold's features with preprocessing fit on fold-train only."""
    train_indices = list(fold.get("train_indices") or [])
    valid_indices = list(fold.get("valid_indices") or [])
    target = schema.get("target_column")
    if not train_indices or not valid_indices or not target or target not in full_train_df.columns:
        raise ValueError("Fold is missing train/valid indices or target column.")
    fold_train = full_train_df.loc[train_indices].copy()
    fold_valid = full_train_df.loc[valid_indices].copy()
    actual_mode = feature_mode
    lag_diag = None
    warnings_out: list[str] = []
    try:
        if feature_mode == "basic_plus_panel_history" and enable_panel_history:
            train_hist, valid_hist, lag_diag = build_fold_safe_lag_features(full_train_df, schema, train_indices, valid_indices)
            hist_cols = train_hist.columns.tolist()
            if hist_cols:
                fold_train = pd.concat([fold_train, train_hist], axis=1)
                fold_valid = pd.concat([fold_valid, valid_hist], axis=1)
                schema_for_validation = _schema_with_extra_features(schema, hist_cols)
            else:
                actual_mode = "basic"
                schema_for_validation = schema
                warnings_out.append("Panel history unavailable for fold; used basic features.")
        else:
            actual_mode = "basic"
            schema_for_validation = schema
    except Exception as exc:
        actual_mode = "basic"
        schema_for_validation = schema
        lag_diag = {"validation_target_used": False, "source_policy": "panel_history_failed_basic_fallback", "warnings": [str(exc)]}
        warnings_out.append(f"Panel fold feature build failed; used basic features: {exc}")
    validation_features = build_basic_tabular_features(fold_train, fold_valid, schema_for_validation)
    return {
        "fold_id": fold.get("fold_id"),
        "strategy": fold.get("strategy"),
        "is_primary": bool(fold.get("is_primary", True)),
        "X_train": validation_features["X_train"],
        "y_train": validation_features["y_train"],
        "X_valid": validation_features["X_pred"],
        "y_valid": pd.to_numeric(fold_valid[target], errors="coerce").to_numpy(dtype=float),
        "feature_names": validation_features.get("feature_names") or [],
        "feature_mode_requested": feature_mode,
        "feature_mode_actual": actual_mode,
        "train_df": fold_train,
        "valid_df": fold_valid,
        "fold": fold,
        "diagnostics": {
            "panel_history": lag_diag,
            "warnings": warnings_out,
            "leakage_safety_status": audit_lag_feature_safety(lag_diag)["status"] if lag_diag else "not_applicable",
            "validation_target_used": bool(lag_diag.get("validation_target_used", False)) if lag_diag else False,
        },
    }


def _add_validation_features(feature_set: dict, train_df: pd.DataFrame, schema: dict, validation_plan: dict | None, mode: str) -> None:
    folds = (validation_plan or {}).get("folds") or []
    feature_mode = "basic_plus_panel_history" if mode == "panel" else "basic"
    validation_folds: list[dict] = []
    for fold in folds:
        try:
            validation_folds.append(build_fold_features(train_df, schema, fold, feature_mode, enable_panel_history=mode == "panel"))
        except Exception as exc:
            feature_set.setdefault("diagnostics", {}).setdefault("warnings", []).append(f"Validation fold build failed: {exc}")
    feature_set["validation_folds"] = validation_folds
    feature_set["validation"] = next((item for item in validation_folds if item.get("is_primary")), validation_folds[0] if validation_folds else None)


def build_basic_features_only(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    schema: dict,
    fold_info: dict | None = None,
) -> dict:
    """Build the baseline feature set and optional validation matrices."""
    result = build_basic_tabular_features(train_df, pred_df, schema)
    feature_set = {
        **result,
        "feature_set_name": "basic",
        "diagnostics": {
            "feature_set_name": "basic",
            "panel_history": {"enabled": False, "reason": "not requested for basic feature set"},
            "preprocessing_notes": result.get("preprocessing_notes") or [],
            "feature_count": len(result.get("feature_names") or []),
            "warnings": [],
        },
        "train_df": train_df,
        "pred_df": pred_df,
    }
    _add_validation_features(feature_set, train_df, schema, fold_info, mode="basic")
    return feature_set


def build_basic_plus_panel_history_features(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    schema: dict,
    fold_info: dict | None = None,
) -> dict:
    """Build basic features augmented with leakage-safe panel target history."""
    capability = detect_panel_capability(schema)
    if not capability["enabled"]:
        return {
            "feature_set_name": "basic_plus_panel_history",
            "status": "skipped",
            "diagnostics": {"panel_history": capability, "warnings": capability.get("warnings") or []},
        }

    train_hist, train_diag = build_training_lag_features(train_df, schema)
    pred_hist, pred_diag = build_prediction_history_features(train_df, pred_df, schema)
    hist_cols = train_hist.columns.tolist()
    if not hist_cols:
        return {
            "feature_set_name": "basic_plus_panel_history",
            "status": "skipped",
            "diagnostics": {"panel_history": {"enabled": False, "reason": "no history features were generated"}, "warnings": train_diag.get("warnings", []) + pred_diag.get("warnings", [])},
        }

    train_aug = pd.concat([train_df, train_hist], axis=1)
    pred_aug = pd.concat([pred_df, pred_hist], axis=1)
    schema_aug = _schema_with_extra_features(schema, hist_cols)
    result = build_basic_tabular_features(train_aug, pred_aug, schema_aug)
    audit = audit_lag_feature_safety(
        {
            "validation_target_used": False,
            "source_policy": "train_rows_use_prior_targets_prediction_rows_use_training_history",
            "warnings": (train_diag.get("warnings") or []) + (pred_diag.get("warnings") or []),
        }
    )
    diagnostics = {
        "feature_set_name": "basic_plus_panel_history",
        "panel_history": {
            "enabled": True,
            "capability": capability,
            "train": train_diag,
            "prediction": pred_diag,
            "safety_audit": audit,
            "history_feature_columns": hist_cols,
            "history_feature_count": len(hist_cols),
            "missing_rates": pred_diag.get("missing_rates") or train_diag.get("missing_rates") or {},
        },
        "preprocessing_notes": result.get("preprocessing_notes") or [],
        "feature_count": len(result.get("feature_names") or []),
        "warnings": (train_diag.get("warnings") or []) + (pred_diag.get("warnings") or []),
    }
    feature_set = {
        **result,
        "feature_set_name": "basic_plus_panel_history",
        "diagnostics": diagnostics,
        "train_df": train_aug,
        "pred_df": pred_aug,
    }
    _add_validation_features(feature_set, train_df, schema, fold_info, mode="panel")
    if feature_set.get("validation", {}).get("diagnostics"):
        diagnostics["panel_history"]["fold_validation"] = feature_set["validation"]["diagnostics"]
        diagnostics["panel_history"]["safety_audit"] = audit_lag_feature_safety(feature_set["validation"]["diagnostics"])
    return feature_set


def _sorted_periods(df: pd.DataFrame, schema: dict) -> list[Any]:
    time_col = schema.get("time_column")
    if not time_col or time_col not in df.columns:
        return []
    frame = pd.DataFrame({"period": df[time_col].dropna().drop_duplicates()})
    if frame.empty:
        return []
    frame["order"] = apply_time_order(frame["period"], schema)
    return frame.sort_values(["order", "period"], kind="mergesort")["period"].tolist()


def recursive_predict_estimator(estimator: Any, train_df: pd.DataFrame, pred_df: pd.DataFrame, schema: dict, feature_state: dict) -> tuple[np.ndarray, dict]:
    """Predict future panel rows period by period, feeding predictions back into history."""
    target = schema.get("target_column")
    time_col = schema.get("time_column")
    if not target or not time_col or time_col not in pred_df.columns:
        raise ValueError("Recursive panel forecast requires target and time columns.")
    schema_aug = feature_state["schema_aug"]
    history_state, state_diag = build_history_state(train_df, schema)
    predictions = pd.Series(np.nan, index=pred_df.index, dtype=float)
    periods = _sorted_periods(pred_df, schema)
    period_rows: list[dict[str, Any]] = []
    for step, period in enumerate(periods, start=1):
        period_df = pred_df.loc[pred_df[time_col] == period].copy()
        if period_df.empty:
            continue
        hist, hist_diag = build_prediction_history_features_from_state(history_state, period_df, schema)
        cross_hist, cross_diag = build_cross_category_features_from_state(history_state, period_df, schema)
        period_aug = pd.concat([period_df, hist, cross_hist], axis=1)
        X_period = transform_basic_tabular_features(period_aug, schema_aug, feature_state)
        y_hat = np.asarray(estimator.predict(X_period), dtype=float).reshape(-1)
        if len(y_hat) != len(period_df) or not np.isfinite(y_hat).all():
            raise ValueError("Recursive panel forecast produced invalid predictions.")
        predictions.loc[period_df.index] = y_hat
        append_predictions_to_history_state(history_state, period_df, schema, y_hat)
        period_rows.append(
            {
                "period": str(period),
                "step": step,
                "rows": int(len(period_df)),
                "groups_missing_history": hist_diag.get("groups_missing_history", 0),
                "cross_category_feature_count": cross_diag.get("history_feature_count", 0),
            }
        )
    pred = predictions.to_numpy(dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("Recursive panel forecast did not produce every prediction row.")
    return pred, {
        "period_count": len(period_rows),
        "periods": period_rows,
        "source_policy": "future_rows_use_prior_actuals_and_prior_predictions",
        "history_state": state_diag,
        "validation_target_used": False,
    }


def build_fold_recursive_features(full_train_df: pd.DataFrame, schema: dict, fold: dict) -> dict:
    """Build fold train features; validation prediction is generated recursively later."""
    train_indices = list(fold.get("train_indices") or [])
    valid_indices = list(fold.get("valid_indices") or [])
    target = schema.get("target_column")
    if not train_indices or not valid_indices or not target or target not in full_train_df.columns:
        raise ValueError("Fold is missing train/valid indices or target column.")
    fold_train = full_train_df.loc[train_indices].copy()
    fold_valid = full_train_df.loc[valid_indices].copy()
    train_hist, train_diag = build_training_lag_features(fold_train, schema)
    train_cross, train_cross_diag = build_training_cross_category_features(fold_train, schema)
    valid_hist, valid_diag = build_prediction_history_features(fold_train, fold_valid, schema)
    history_frames = [train_hist]
    valid_history_frames = [valid_hist]
    hist_cols = train_hist.columns.tolist() + train_cross.columns.tolist()
    if not train_cross.empty:
        history_frames.append(train_cross)
        state_for_valid, _ = build_history_state(fold_train, schema)
        valid_cross, valid_cross_diag = build_cross_category_features_from_state(state_for_valid, fold_valid, schema)
        valid_history_frames.append(valid_cross)
    else:
        valid_cross_diag = train_cross_diag
    if not hist_cols:
        raise ValueError("Panel history unavailable for recursive validation.")
    schema_aug = _schema_with_extra_features(schema, hist_cols)
    fold_train_aug = pd.concat([fold_train] + history_frames, axis=1)
    fold_valid_aug = pd.concat([fold_valid] + valid_history_frames, axis=1)
    result = build_basic_tabular_features(fold_train_aug, fold_valid_aug, schema_aug)
    diagnostics = {
        "panel_history": {
            "train": train_diag,
            "initial_valid": valid_diag,
            "cross_category_train": train_cross_diag,
            "cross_category_initial_valid": valid_cross_diag,
            "source_policy": "recursive_fold_train_history_then_prior_predictions",
            "validation_target_used": False,
        },
        "warnings": (train_diag.get("warnings") or [])
        + (valid_diag.get("warnings") or [])
        + (train_cross_diag.get("warnings") or [])
        + (valid_cross_diag.get("warnings") or []),
        "leakage_safety_status": "pass",
        "validation_target_used": False,
    }
    return {
        "fold_id": fold.get("fold_id"),
        "strategy": fold.get("strategy"),
        "is_primary": bool(fold.get("is_primary", True)),
        "X_train": result["X_train"],
        "y_train": result["y_train"],
        "X_valid": result["X_pred"],
        "y_valid": pd.to_numeric(fold_valid[target], errors="coerce").to_numpy(dtype=float),
        "feature_names": result.get("feature_names") or [],
        "feature_mode_requested": "recursive_panel_forecast",
        "feature_mode_actual": "recursive_panel_forecast",
        "train_df": fold_train_aug,
        "valid_df": fold_valid,
        "fold": fold,
        "prediction_policy": "recursive_panel_forecast",
        "recursive_train_df": fold_train,
        "recursive_pred_df": fold_valid,
        "recursive_feature_state": {
            **result,
            "schema_aug": schema_aug,
            "dynamic_feature_columns": hist_cols,
            "static_pred_base": prepare_static_transform_base(fold_valid, schema_aug, result, hist_cols),
        },
        "diagnostics": diagnostics,
    }


def build_recursive_panel_forecast_features(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    schema: dict,
    fold_info: dict | None = None,
) -> dict:
    """Build a recursive same-category panel forecast feature set."""
    capability = detect_panel_capability(schema)
    if not capability["enabled"]:
        return {
            "feature_set_name": "recursive_panel_forecast",
            "status": "skipped",
            "diagnostics": {"panel_history": capability, "warnings": capability.get("warnings") or []},
        }
    train_hist, train_diag = build_training_lag_features(train_df, schema)
    train_cross, train_cross_diag = build_training_cross_category_features(train_df, schema)
    pred_hist, pred_diag = build_prediction_history_features(train_df, pred_df, schema)
    history_frames = [train_hist]
    pred_history_frames = [pred_hist]
    hist_cols = train_hist.columns.tolist() + train_cross.columns.tolist()
    if not train_cross.empty:
        history_frames.append(train_cross)
        state_for_pred, _ = build_history_state(train_df, schema)
        pred_cross, pred_cross_diag = build_cross_category_features_from_state(state_for_pred, pred_df, schema)
        pred_history_frames.append(pred_cross)
    else:
        pred_cross_diag = train_cross_diag
    if not hist_cols:
        return {
            "feature_set_name": "recursive_panel_forecast",
            "status": "skipped",
            "diagnostics": {
                "panel_history": {"enabled": False, "reason": "no history features were generated"},
                "warnings": (train_diag.get("warnings", []) + pred_diag.get("warnings", []) + train_cross_diag.get("warnings", [])),
            },
        }
    schema_aug = _schema_with_extra_features(schema, hist_cols)
    train_aug = pd.concat([train_df] + history_frames, axis=1)
    pred_aug = pd.concat([pred_df] + pred_history_frames, axis=1)
    result = build_basic_tabular_features(train_aug, pred_aug, schema_aug)
    feature_set = {
        **result,
        "feature_set_name": "recursive_panel_forecast",
        "prediction_policy": "recursive_panel_forecast",
        "schema": schema,
        "train_df": train_aug,
        "pred_df": pred_aug,
        "recursive_train_df": train_df,
        "recursive_pred_df": pred_df,
        "recursive_feature_state": {
            **result,
            "schema_aug": schema_aug,
            "dynamic_feature_columns": hist_cols,
            "static_pred_base": prepare_static_transform_base(pred_df, schema_aug, result, hist_cols),
        },
        "diagnostics": {
            "feature_set_name": "recursive_panel_forecast",
            "panel_history": {
                "enabled": True,
                "capability": capability,
                "train": train_diag,
                "initial_prediction": pred_diag,
                "cross_category_train": train_cross_diag,
                "cross_category_initial_prediction": pred_cross_diag,
                "history_feature_columns": hist_cols,
                "history_feature_count": len(hist_cols),
                "source_policy": "future_rows_use_prior_actuals_and_prior_predictions",
                "validation_target_used": False,
            },
            "preprocessing_notes": result.get("preprocessing_notes") or [],
            "feature_count": len(result.get("feature_names") or []),
            "warnings": (train_diag.get("warnings") or [])
            + (pred_diag.get("warnings") or [])
            + (train_cross_diag.get("warnings") or [])
            + (pred_cross_diag.get("warnings") or []),
        },
    }
    validation_folds: list[dict] = []
    for fold in (fold_info or {}).get("folds") or []:
        try:
            validation_folds.append(build_fold_recursive_features(train_df, schema, fold))
        except Exception as exc:
            feature_set["diagnostics"].setdefault("warnings", []).append(f"Recursive validation fold build failed: {exc}")
    feature_set["validation_folds"] = validation_folds
    feature_set["validation"] = next((item for item in validation_folds if item.get("is_primary")), validation_folds[0] if validation_folds else None)
    return feature_set


def build_features(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    schema: dict,
    enable_panel_history: bool = True,
    fold_info: dict | None = None,
) -> dict:
    """Build available feature sets and choose the richest safe default."""
    feature_sets: list[dict] = []
    warnings_out: list[str] = []
    basic = build_basic_features_only(train_df, pred_df, schema, fold_info=fold_info)
    feature_sets.append(basic)

    panel_attempt: dict[str, Any] = {"attempted": bool(enable_panel_history), "enabled": False}
    if enable_panel_history:
        recursive_attempt: dict[str, Any] = {"attempted": True, "enabled": False}
        try:
            panel = build_basic_plus_panel_history_features(train_df, pred_df, schema, fold_info=fold_info)
            panel_attempt = panel.get("diagnostics", {}).get("panel_history", panel.get("diagnostics", {}))
            if panel.get("status") != "skipped" and "X_train" in panel:
                feature_sets.append(panel)
                panel_attempt["enabled"] = True
            else:
                warnings_out.extend(panel.get("diagnostics", {}).get("warnings") or [])
        except Exception as exc:
            panel_attempt = {"attempted": True, "enabled": False, "reason": str(exc), "warnings": [str(exc)]}
            warnings_out.append(f"Panel history feature build failed: {exc}")
        try:
            recursive = build_recursive_panel_forecast_features(train_df, pred_df, schema, fold_info=fold_info)
            recursive_attempt = recursive.get("diagnostics", {}).get("panel_history", recursive.get("diagnostics", {}))
            if recursive.get("status") != "skipped" and "X_train" in recursive:
                feature_sets.append(recursive)
                recursive_attempt["enabled"] = True
            else:
                warnings_out.extend(recursive.get("diagnostics", {}).get("warnings") or [])
        except Exception as exc:
            recursive_attempt = {"attempted": True, "enabled": False, "reason": str(exc), "warnings": [str(exc)]}
            warnings_out.append(f"Recursive panel forecast feature build failed: {exc}")
    else:
        panel_attempt = {"attempted": False, "enabled": False, "reason": "disabled by command line"}
        recursive_attempt = {"attempted": False, "enabled": False, "reason": "disabled by command line"}

    selected = feature_sets[-1] if len(feature_sets) > 1 else basic
    return {
        **selected,
        "available_feature_sets": feature_sets,
        "feature_set_name": selected["feature_set_name"],
        "diagnostics": {
            "selected_feature_set": selected["feature_set_name"],
            "available_feature_sets": [item["feature_set_name"] for item in feature_sets],
            "panel_history": panel_attempt,
            "recursive_panel_forecast": recursive_attempt,
            "warnings": warnings_out,
        },
    }
