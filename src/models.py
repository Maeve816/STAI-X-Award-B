"""Priority-scheduled CPU-friendly model zoo for Award B."""

from __future__ import annotations

import copy
import importlib.util
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor

from .features import recursive_predict_estimator
from .metrics import block_mae_diagnostics, mae
from .time_resolution import apply_time_order
from .utils import TimeBudget


def _finite_prediction(pred, n_rows: int) -> np.ndarray | None:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != n_rows or not np.isfinite(arr).all():
        return None
    return arr


def _finite_training_arrays(X, y) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        X_arr = X_arr.reshape(len(y_arr), -1)
    mask = np.isfinite(y_arr)
    return X_arr[mask], y_arr[mask]


def _group_columns(schema: dict) -> list[str]:
    blocked = {schema.get("row_id_column"), schema.get("target_column"), schema.get("time_column"), None}
    return [col for col in list(dict.fromkeys((schema.get("entity_columns") or []) + (schema.get("category_columns") or []))) if col not in blocked]


def _group_mean_prediction(train_df, pred_df, target: str | None, group_columns: list[str], global_mean: float) -> np.ndarray | None:
    if train_df is None or pred_df is None or not target:
        return None
    usable = [col for col in group_columns if col in train_df.columns and col in pred_df.columns and col != target]
    if not usable:
        return None
    try:
        train_work = train_df[usable + [target]].copy()
        train_work[target] = pd.to_numeric(train_work[target], errors="coerce")
        group_means = train_work.dropna(subset=[target]).groupby(usable, dropna=False)[target].mean().reset_index()
        merged = pred_df[usable].copy().merge(group_means, on=usable, how="left")
        return merged[target].fillna(global_mean).to_numpy(dtype=float)
    except Exception:
        return None


def _history_prediction(pred_df: pd.DataFrame | None, n_pred: int, global_mean: float, column: str) -> np.ndarray | None:
    if pred_df is None or column not in pred_df.columns:
        return None
    pred = pd.to_numeric(pred_df[column], errors="coerce").fillna(global_mean).to_numpy(dtype=float)
    return _finite_prediction(pred, n_pred)


# Tunable hyperparameter: rolling-mean window for the `rolling_mean` baseline.
DEFAULT_ROLLING_MEAN_WINDOW = 6
ROLLING_MEAN_WINDOW_CANDIDATES = [4, DEFAULT_ROLLING_MEAN_WINDOW, 8.5]


def _window_label(window: float) -> str:
    return ("%g" % float(window)).replace(".", "p")


def _rolling_mean_model_name(window: float) -> str:
    return "rolling_mean" if float(window) == float(DEFAULT_ROLLING_MEAN_WINDOW) else f"rolling_mean_w{_window_label(window)}"


def _rolling_mean_registry_entries(priority_start: int = 4) -> list[dict]:
    entries = []
    seen: set[str] = set()
    priority = priority_start
    for window in ROLLING_MEAN_WINDOW_CANDIDATES:
        window = float(window)
        names = [_rolling_mean_model_name(window)]
        if window == float(DEFAULT_ROLLING_MEAN_WINDOW):
            names.append(f"rolling_mean_w{_window_label(window)}")
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            entry = {"name": name, "tier": 0, "priority": priority, "estimator": None, "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"}
            if name != "rolling_mean":
                entry["rolling_mean_window"] = window
            entries.append(entry)
            priority += 1
    return entries


def _wave_baseline_method(name: str) -> str | None:
    if name == "fourier_lowpass":
        return "fourier_lowpass"
    if name == "rolling_mean" or name.startswith("rolling_mean_w"):
        return "rolling_mean"
    return None


def _rolling_tail_mean(values: np.ndarray, window: float) -> float:
    window = max(float(window), 1.0)
    full = int(np.floor(window))
    frac = window - full
    tail_count = min(len(values), max(full, 1))
    if len(values) <= full or frac == 0:
        return float(np.mean(values[-tail_count:]))
    weighted_sum = float(np.sum(values[-full:])) + frac * float(values[-full - 1])
    return weighted_sum / (full + frac)


def _wave_manual_forecast(values, horizon: int, method: str, window: float = DEFAULT_ROLLING_MEAN_WINDOW) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    horizon = int(horizon)
    if horizon <= 0:
        return np.asarray([], dtype=float)
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)
    last = float(values[-1])
    if method == "rolling_mean":
        return np.repeat(_rolling_tail_mean(values, window), horizon)
    if method == "fourier_lowpass":
        n = len(values)
        centered = values - values.mean()
        fft = np.fft.rfft(centered)
        keep = min(4, len(fft))
        filtered = np.zeros_like(fft)
        filtered[:keep] = fft[:keep]
        smooth = np.fft.irfft(filtered, n=n) + values.mean()
        tail = smooth[-12:] if len(smooth) >= 12 else smooth
        if len(tail) == 0:
            return np.repeat(last, horizon)
        trend = float(np.mean(np.diff(smooth[-6:]))) if len(smooth) >= 6 else 0.0
        return np.asarray([tail[i % len(tail)] + trend * (i + 1) for i in range(horizon)], dtype=float)
    return np.repeat(last, horizon)


def _wave_forecast_prediction(train_df: pd.DataFrame | None, pred_df: pd.DataFrame | None, schema: dict, n_pred: int, method: str, fallback: float, window: float = DEFAULT_ROLLING_MEAN_WINDOW) -> np.ndarray | None:
    target = schema.get("target_column")
    time_col = schema.get("time_column")
    if train_df is None or pred_df is None or not target or not time_col:
        return None
    if target not in train_df.columns or time_col not in train_df.columns or time_col not in pred_df.columns:
        return None

    group_cols = [col for col in _group_columns(schema) if col in train_df.columns and col in pred_df.columns]
    train_cols = group_cols + [time_col, target]
    pred_cols = group_cols + [time_col]
    train_work = train_df[train_cols].copy()
    pred_work = pred_df[pred_cols].copy()
    pred_work["__row_pos"] = np.arange(len(pred_work), dtype=int)

    combined_time = pd.concat([train_work[time_col], pred_work[time_col]], ignore_index=True)
    combined_order = apply_time_order(combined_time, schema).reset_index(drop=True)
    train_work["__time_order"] = pd.to_numeric(combined_order.iloc[: len(train_work)], errors="coerce").to_numpy(dtype=float)
    pred_work["__time_order"] = pd.to_numeric(combined_order.iloc[len(train_work) :], errors="coerce").to_numpy(dtype=float)
    train_work["__target"] = pd.to_numeric(train_work[target], errors="coerce")
    train_work = train_work[np.isfinite(train_work["__target"].to_numpy(dtype=float)) & np.isfinite(train_work["__time_order"].to_numpy(dtype=float))].copy()
    if train_work.empty or len(pred_work) != n_pred:
        return None

    global_ordered = train_work.sort_values("__time_order", kind="mergesort")["__target"].to_numpy(dtype=float)
    fallback_value = float(fallback) if np.isfinite(float(fallback)) else float(np.mean(global_ordered))
    out = np.full(n_pred, fallback_value, dtype=float)

    if group_cols:
        train_groups = {
            key if isinstance(key, tuple) else (key,): block.sort_values("__time_order", kind="mergesort")
            for key, block in train_work.groupby(group_cols, dropna=False, sort=False)
        }
        pred_group_iter = pred_work.groupby(group_cols, dropna=False, sort=False)
    else:
        train_groups = {(): train_work.sort_values("__time_order", kind="mergesort")}
        pred_group_iter = [((), pred_work)]

    for raw_key, pred_block in pred_group_iter:
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)
        history = train_groups.get(key)
        ordered_pred = pred_block.sort_values(["__time_order", "__row_pos"], kind="mergesort")
        future_orders = [float(value) for value in ordered_pred["__time_order"].dropna().drop_duplicates().tolist()]
        if not future_orders:
            continue
        if history is None or history.empty:
            history_values = np.asarray([], dtype=float)
        else:
            cutoff = min(future_orders)
            history_before = history[history["__time_order"] < cutoff]
            history_values = history_before["__target"].to_numpy(dtype=float)
        if len(history_values) == 0:
            continue
        forecast = _wave_manual_forecast(history_values, len(future_orders), method, window=window)
        by_order = {order: float(value) for order, value in zip(future_orders, forecast)}
        for _, row in ordered_pred.iterrows():
            order = float(row["__time_order"])
            row_pos = int(row["__row_pos"])
            if np.isfinite(order) and order in by_order:
                out[row_pos] = by_order[order]

    return _finite_prediction(np.clip(out, 0.0, None), n_pred)


def _dependency_available(module_name: str | None) -> bool:
    if not module_name:
        return True
    return importlib.util.find_spec(module_name) is not None


def _category_column(schema: dict, train_df: pd.DataFrame | None, pred_df: pd.DataFrame | None) -> str | None:
    if train_df is None or pred_df is None:
        return None
    blocked = {schema.get("row_id_column"), schema.get("target_column"), schema.get("time_column"), None}
    for col in schema.get("category_columns") or []:
        if col not in blocked and col in train_df.columns and col in pred_df.columns:
            return col
    return None


def _center_columns(schema: dict, train_df: pd.DataFrame | None, pred_df: pd.DataFrame | None) -> list[str]:
    if train_df is None or pred_df is None:
        return []
    return [col for col in _group_columns(schema) if col in train_df.columns and col in pred_df.columns]


def _center_values(df: pd.DataFrame, group_cols: list[str], centers: dict, global_center: float) -> np.ndarray:
    if not group_cols:
        return np.full(len(df), global_center, dtype=float)
    out = []
    for row in df[group_cols].itertuples(index=False, name=None):
        out.append(float(centers.get(tuple(row), global_center)))
    return np.asarray(out, dtype=float)


def _fit_center_map(train_df: pd.DataFrame, y: np.ndarray, group_cols: list[str]) -> tuple[dict, float]:
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    global_center = float(np.mean(y[finite])) if finite.any() else 0.0
    if not group_cols:
        return {}, global_center
    work = train_df[group_cols].copy()
    work["__target"] = y
    means = work.loc[finite].groupby(group_cols, dropna=False)["__target"].mean()
    centers = {key if isinstance(key, tuple) else (key,): float(value) for key, value in means.items()}
    return centers, global_center


def _estimator_for(name: str, random_state: int, params: dict | None = None):
    estimator_params = dict(params or {})
    if name == "ridge":
        defaults = {"alpha": 1.0, "random_state": random_state}
        defaults.update(estimator_params)
        return Ridge(**defaults)
    if name == "elasticnet_small":
        defaults = {"alpha": 0.001, "l1_ratio": 0.15, "max_iter": 3000, "random_state": random_state}
        defaults.update(estimator_params)
        return ElasticNet(**defaults)
    if name == "lasso_small":
        defaults = {"alpha": 0.0005, "max_iter": 3000, "random_state": random_state}
        defaults.update(estimator_params)
        return Lasso(**defaults)
    if name == "huber_regressor":
        defaults = {"max_iter": 300}
        defaults.update(estimator_params)
        return HuberRegressor(**defaults)
    if name == "extratrees_small":
        defaults = {"n_estimators": 80, "max_depth": 9, "min_samples_leaf": 3, "random_state": random_state, "n_jobs": 1}
        defaults.update(estimator_params)
        return ExtraTreesRegressor(**defaults)
    if name == "random_forest_small":
        defaults = {"n_estimators": 80, "max_depth": 9, "min_samples_leaf": 3, "random_state": random_state, "n_jobs": 1}
        defaults.update(estimator_params)
        return RandomForestRegressor(**defaults)
    if name == "gradient_boosting_small":
        defaults = {"n_estimators": 90, "max_depth": 3, "learning_rate": 0.05, "random_state": random_state}
        defaults.update(estimator_params)
        return GradientBoostingRegressor(**defaults)
    if name == "hist_gradient_boosting_small":
        defaults = {"max_iter": 90, "learning_rate": 0.05, "random_state": random_state}
        defaults.update(estimator_params)
        return HistGradientBoostingRegressor(**defaults)
    if name == "hist_gradient_absolute":
        kwargs = dict(max_iter=90, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.1, random_state=random_state)
        kwargs.update(estimator_params)
        try:
            return HistGradientBoostingRegressor(loss="absolute_error", **kwargs)
        except TypeError:
            return HistGradientBoostingRegressor(**kwargs)
    if name == "k_neighbors_small":
        defaults = {"n_neighbors": 7, "weights": "distance"}
        defaults.update(estimator_params)
        return KNeighborsRegressor(**defaults)
    if name in {"xgboost_small", "xgboost_medium"}:
        try:
            from xgboost import XGBRegressor
        except Exception as exc:
            raise ImportError("xgboost is not installed") from exc
        xgb_params = {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "n_jobs": 1,
            "random_state": random_state,
            "verbosity": 0,
        }
        if name == "xgboost_medium":
            xgb_params.update(
                {
                    "n_estimators": 600,
                    "max_depth": 4,
                    "learning_rate": 0.035,
                    "subsample": 0.85,
                    "colsample_bytree": 0.85,
                    "min_child_weight": 8.0,
                    "reg_alpha": 0.0,
                    "reg_lambda": 3.0,
                }
            )
            xgb_params.update(estimator_params)
            return XGBRegressor(**xgb_params)
        xgb_params.update(
            {
                "n_estimators": 300,
                "max_depth": 4,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "min_child_weight": 2.0,
                "reg_lambda": 1.0,
            }
        )
        xgb_params.update(estimator_params)
        return XGBRegressor(
            **xgb_params,
        )
    if name in {"lightgbm_small", "lightgbm_medium"}:
        try:
            from lightgbm import LGBMRegressor
        except Exception as exc:
            raise ImportError("lightgbm is not installed") from exc
        lgbm_params = {
            "objective": "regression",
            "n_jobs": 1,
            "random_state": random_state,
            "verbose": -1,
        }
        if name == "lightgbm_medium":
            lgbm_params.update(
                {
                    "n_estimators": 600,
                    "learning_rate": 0.035,
                    "num_leaves": 63,
                    "min_child_samples": 20,
                    "subsample": 0.85,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.85,
                    "reg_lambda": 3.0,
                }
            )
        else:
            lgbm_params.update(
                {
                    "n_estimators": 300,
                    "learning_rate": 0.03,
                    "num_leaves": 31,
                    "min_child_samples": 30,
                    "subsample": 0.85,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.8,
                    "reg_lambda": 1.0,
                }
            )
        lgbm_params.update(estimator_params)
        return LGBMRegressor(**lgbm_params)
    if name in {"catboost_small", "catboost_medium"}:
        try:
            from catboost import CatBoostRegressor
        except Exception as exc:
            raise ImportError("catboost is not installed") from exc
        cat_params = {
            "loss_function": "RMSE",
            "random_seed": random_state,
            "thread_count": 1,
            "verbose": False,
            "allow_writing_files": False,
        }
        if name == "catboost_medium":
            cat_params.update({"iterations": 600, "learning_rate": 0.035, "depth": 6, "l2_leaf_reg": 3.0})
        else:
            cat_params.update({"iterations": 300, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0})
        cat_params.update(estimator_params)
        return CatBoostRegressor(**cat_params)
    raise KeyError(name)


def get_model_registry(mode: str = "full") -> list[dict]:
    """Return model configurations in priority order."""
    mode = (mode or "full").lower()
    rolling_mean_entries = _rolling_mean_registry_entries(priority_start=4)
    registry = [
        {"name": "global_mean", "tier": 0, "priority": 0, "estimator": None, "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        {"name": "group_mean", "tier": 0, "priority": 1, "estimator": None, "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        {"name": "recent_history_mean", "tier": 0, "priority": 2, "estimator": None, "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        {"name": "latest_observed", "tier": 0, "priority": 3, "estimator": None, "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        *rolling_mean_entries,
        {"name": "fourier_lowpass", "tier": 0, "priority": 4 + len(rolling_mean_entries), "estimator": None, "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        {"name": "ridge", "tier": 1, "priority": 10, "estimator": "ridge", "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        {"name": "elasticnet_small", "tier": 1, "priority": 11, "estimator": "elasticnet_small", "max_rows": 20000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "fast"},
        {"name": "lasso_small", "tier": 1, "priority": 12, "estimator": "lasso_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "fast"},
        {"name": "huber_regressor", "tier": 1, "priority": 13, "estimator": "huber_regressor", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "fast"},
        {"name": "extratrees_small", "tier": 1, "priority": 14, "estimator": "extratrees_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "fast"},
        {"name": "centered_ridge", "tier": 1, "priority": 15, "estimator": "ridge", "model_policy": "group_centered", "max_rows": None, "requires_scaled_features": False, "supports_sparse": True, "time_budget_hint": "fast"},
        {"name": "random_forest_small", "tier": 2, "priority": 20, "estimator": "random_forest_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "gradient_boosting_small", "tier": 2, "priority": 21, "estimator": "gradient_boosting_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "hist_gradient_boosting_small", "tier": 2, "priority": 22, "estimator": "hist_gradient_boosting_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "hist_gradient_absolute", "tier": 2, "priority": 23, "estimator": "hist_gradient_absolute", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "centered_extratrees", "tier": 2, "priority": 24, "estimator": "extratrees_small", "model_policy": "group_centered", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "category_extratrees", "tier": 2, "priority": 25, "estimator": "extratrees_small", "model_policy": "category_specific", "max_rows": 50000, "min_category_rows": 8, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "category_hgb", "tier": 2, "priority": 26, "estimator": "hist_gradient_boosting_small", "model_policy": "category_specific", "max_rows": 50000, "min_category_rows": 12, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
        {"name": "xgboost_small", "tier": 2, "priority": 27, "estimator": "xgboost_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium", "optional_dependency": "xgboost"},
        {"name": "xgboost_medium", "tier": 2, "priority": 28, "estimator": "xgboost_medium", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium", "optional_dependency": "xgboost"},
        {"name": "lightgbm_small", "tier": 2, "priority": 29, "estimator": "lightgbm_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium", "optional_dependency": "lightgbm"},
        {"name": "lightgbm_medium", "tier": 2, "priority": 30, "estimator": "lightgbm_medium", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium", "optional_dependency": "lightgbm"},
        {"name": "catboost_small", "tier": 2, "priority": 31, "estimator": "catboost_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium", "optional_dependency": "catboost"},
        {"name": "catboost_medium", "tier": 2, "priority": 32, "estimator": "catboost_medium", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium", "optional_dependency": "catboost"},
        {"name": "k_neighbors_small", "tier": 2, "priority": 33, "estimator": "k_neighbors_small", "max_rows": 50000, "requires_scaled_features": False, "supports_sparse": False, "time_budget_hint": "medium"},
    ]
    if mode == "minimal":
        keep = {"global_mean", "group_mean", "recent_history_mean", "latest_observed", "fourier_lowpass", "ridge", "extratrees_small" , "xgboost_small", "lightgbm_small"} | {item["name"] for item in rolling_mean_entries}
        return [item for item in registry if item["name"] in keep]
    if mode == "full":
        return registry
    return [item for item in registry if item["tier"] <= 1]


def _metric_for_fold(y_true, y_pred, fold: dict, metric_info: dict, valid_df: pd.DataFrame | None = None) -> dict[str, Any]:
    block_col = metric_info.get("block_column")
    block_values = valid_df[block_col] if block_col and valid_df is not None and block_col in valid_df.columns else None
    diag = block_mae_diagnostics(y_true, y_pred, block_values)
    selected_name = metric_info.get("metric_name") or "mae"
    selected_value = diag.get("block_mae") if selected_name == "block_mae" else diag.get("mae")
    return {
        "metric_name": selected_name,
        "mae": diag.get("mae"),
        "block_mae": diag.get("block_mae"),
        "selected_metric": selected_value,
        "block_diagnostics": diag,
    }


def _baseline_fold_prediction(name: str, validation: dict, schema: dict, global_mean: float, rolling_mean_window: float = DEFAULT_ROLLING_MEAN_WINDOW) -> tuple[np.ndarray | None, str]:
    y_train = np.asarray(validation.get("y_train"), dtype=float)
    finite = y_train[np.isfinite(y_train)]
    fold_mean = float(np.mean(finite)) if finite.size else global_mean
    n_valid = len(validation.get("y_valid", []))
    if name == "global_mean":
        return np.full(n_valid, fold_mean, dtype=float), "fold global mean"
    if name == "group_mean":
        pred = _group_mean_prediction(validation.get("train_df"), validation.get("valid_df"), schema.get("target_column"), _group_columns(schema), fold_mean)
        return pred, "fold group mean"
    if name == "recent_history_mean":
        return _history_prediction(validation.get("valid_df"), n_valid, fold_mean, "target_roll_mean_3"), "fold target_roll_mean_3"
    if name == "latest_observed":
        return _history_prediction(validation.get("valid_df"), n_valid, fold_mean, "target_latest_observed"), "fold target_latest_observed"
    method = _wave_baseline_method(name)
    if method:
        pred = _wave_forecast_prediction(validation.get("train_df"), validation.get("valid_df"), schema, n_valid, method, fold_mean, window=rolling_mean_window)
        note = f"fold {method}"
        if method == "rolling_mean":
            note = f"{note}; window={_window_label(rolling_mean_window)}"
        return pred, note
    return None, "unknown baseline"


def _final_baseline_prediction(name: str, feature_set: dict, schema: dict, global_mean: float, n_pred: int, rolling_mean_window: float = DEFAULT_ROLLING_MEAN_WINDOW) -> tuple[np.ndarray | None, str]:
    if name == "global_mean":
        return np.full(n_pred, global_mean, dtype=float), f"mean={global_mean:.6g}"
    if name == "group_mean":
        pred = _group_mean_prediction(feature_set.get("train_df"), feature_set.get("pred_df"), schema.get("target_column"), _group_columns(schema), global_mean)
        return _finite_prediction(pred, n_pred) if pred is not None else None, "group mean"
    if name == "recent_history_mean":
        return _history_prediction(feature_set.get("pred_df"), n_pred, global_mean, "target_roll_mean_3"), "uses target_roll_mean_3"
    if name == "latest_observed":
        return _history_prediction(feature_set.get("pred_df"), n_pred, global_mean, "target_latest_observed"), "uses target_latest_observed"
    method = _wave_baseline_method(name)
    if method:
        pred = _wave_forecast_prediction(feature_set.get("train_df"), feature_set.get("pred_df"), schema, n_pred, method, global_mean, window=rolling_mean_window)
        note = f"{method}"
        if method == "rolling_mean":
            note = f"{note}; window={_window_label(rolling_mean_window)}"
        return pred, note
    return None, "not a baseline"


def _fit_direct_estimator(config: dict, X_train: np.ndarray, y_train: np.ndarray, X_pred: np.ndarray, random_state: int, n_pred: int) -> tuple[np.ndarray | None, str]:
    estimator = _estimator_for(config["estimator"], random_state, config.get("estimator_params"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(X_train, y_train)
        pred = estimator.predict(np.asarray(X_pred, dtype=float))
    pred = _finite_prediction(pred, n_pred)
    return pred, "trained" if pred is not None else "prediction was non-finite or wrong length"


def _fit_group_centered_estimator(config: dict, X_train_all: np.ndarray, y_all: np.ndarray, X_pred: np.ndarray, train_df: pd.DataFrame | None, pred_df: pd.DataFrame | None, schema: dict, random_state: int, n_pred: int) -> tuple[np.ndarray | None, str]:
    group_cols = _center_columns(schema, train_df, pred_df)
    if not group_cols or train_df is None or pred_df is None:
        return None, "group-centered model requires shared entity/category columns"
    mask = np.isfinite(y_all)
    X_train = X_train_all[mask]
    y_train = y_all[mask]
    train_rows = train_df.loc[mask].copy() if len(train_df) == len(y_all) else None
    if train_rows is None or len(y_train) == 0:
        return None, "group-centered model has no aligned finite training rows"
    centers, global_center = _fit_center_map(train_rows, y_train, group_cols)
    train_center = _center_values(train_rows, group_cols, centers, global_center)
    pred_center = _center_values(pred_df, group_cols, centers, global_center)
    estimator = _estimator_for(config["estimator"], random_state, config.get("estimator_params"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(X_train, y_train - train_center)
        pred = np.asarray(estimator.predict(np.asarray(X_pred, dtype=float)), dtype=float) + pred_center
    pred = _finite_prediction(pred, n_pred)
    return pred, f"group-centered residual model; groups={len(centers)}" if pred is not None else "prediction was non-finite or wrong length"


def _fit_category_specific_estimator(config: dict, X_train_all: np.ndarray, y_all: np.ndarray, X_pred: np.ndarray, train_df: pd.DataFrame | None, pred_df: pd.DataFrame | None, schema: dict, random_state: int, n_pred: int) -> tuple[np.ndarray | None, str]:
    category_col = _category_column(schema, train_df, pred_df)
    if not category_col or train_df is None or pred_df is None:
        return None, "category-specific model requires a shared category column"
    mask = np.isfinite(y_all)
    X_train = X_train_all[mask]
    y_train = y_all[mask]
    train_rows = train_df.loc[mask].copy() if len(train_df) == len(y_all) else None
    if train_rows is None or len(y_train) == 0:
        return None, "category-specific model has no aligned finite training rows"

    min_rows = int(config.get("min_category_rows") or 8)
    fallback = _estimator_for(config["estimator"], random_state, config.get("estimator_params"))
    category_models: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fallback.fit(X_train, y_train)
        categories = train_rows[category_col].astype(str).to_numpy()
        for category in pd.Series(categories).dropna().unique():
            cat_mask = categories == str(category)
            if int(cat_mask.sum()) < min_rows:
                continue
            model = _estimator_for(config["estimator"], random_state, config.get("estimator_params"))
            model.fit(X_train[cat_mask], y_train[cat_mask])
            category_models[str(category)] = model

    pred = np.asarray(fallback.predict(np.asarray(X_pred, dtype=float)), dtype=float)
    pred_categories = pred_df[category_col].astype(str).to_numpy()
    for category, model in category_models.items():
        cat_mask = pred_categories == category
        if cat_mask.any():
            pred[cat_mask] = np.asarray(model.predict(np.asarray(X_pred, dtype=float)[cat_mask]), dtype=float)
    pred = _finite_prediction(pred, n_pred)
    return pred, f"category-specific model; category_models={len(category_models)}" if pred is not None else "prediction was non-finite or wrong length"


def _fit_predict_estimator(config: dict, feature_set: dict, random_state: int, n_pred: int, schema: dict | None = None) -> tuple[np.ndarray | None, str]:
    policy = config.get("model_policy", "direct")
    if policy != "direct" and feature_set.get("prediction_policy") == "recursive_panel_forecast":
        return None, f"{policy} model does not support recursive feature sets"
    y_all = np.asarray(feature_set["y_train"], dtype=float)
    X_all = np.asarray(feature_set["X_train"], dtype=float)
    if X_all.ndim != 2:
        X_all = X_all.reshape(len(y_all), -1)
    X_train, y_train = _finite_training_arrays(feature_set["X_train"], feature_set["y_train"])
    if len(y_train) == 0:
        return None, "no finite training targets"
    if config.get("max_rows") and len(y_train) > int(config["max_rows"]):
        return None, f"row count {len(y_train)} exceeds max_rows={config['max_rows']}"
    if config["name"] == "k_neighbors_small" and len(y_train) < 10:
        return None, "too few rows for k-neighbors"
    try:
        if policy == "group_centered":
            return _fit_group_centered_estimator(config, X_all, y_all, np.asarray(feature_set["X_pred"], dtype=float), feature_set.get("train_df"), feature_set.get("pred_df"), schema or feature_set.get("schema") or {}, random_state, n_pred)
        if policy == "category_specific":
            return _fit_category_specific_estimator(config, X_all, y_all, np.asarray(feature_set["X_pred"], dtype=float), feature_set.get("train_df"), feature_set.get("pred_df"), schema or feature_set.get("schema") or {}, random_state, n_pred)
        if feature_set.get("prediction_policy") == "recursive_panel_forecast":
            estimator = _estimator_for(config["estimator"], random_state, config.get("estimator_params"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator.fit(X_train, y_train)
                pred, recursive_diag = recursive_predict_estimator(estimator, feature_set["recursive_train_df"], feature_set["recursive_pred_df"], feature_set.get("schema") or {}, feature_set["recursive_feature_state"])
            return _finite_prediction(pred, n_pred), f"recursive trained; periods={recursive_diag.get('period_count')}"
        return _fit_direct_estimator(config, X_train, y_train, feature_set["X_pred"], random_state, n_pred)
    except Exception as exc:
        return None, str(exc)


def _score_estimator_folds(config: dict, feature_set: dict, random_state: int, schema: dict, metric_info: dict, prediction_key: str, rolling_mean_window: float = DEFAULT_ROLLING_MEAN_WINDOW) -> tuple[list[dict], list[dict], list[dict]]:
    rows: list[dict] = []
    metric_diags: list[dict] = []
    fold_predictions: list[dict] = []
    for validation in feature_set.get("validation_folds") or []:
        start = time.perf_counter()
        fold = validation.get("fold") or {}
        status = "ok"
        failure = ""
        pred = None
        try:
            if config["tier"] == 0:
                if validation.get("prediction_policy") == "recursive_panel_forecast":
                    raise ValueError("tier-0 baselines are scored on non-recursive panel feature sets")
                pred, note = _baseline_fold_prediction(config["name"], validation, schema, 0.0, rolling_mean_window=rolling_mean_window)
                if pred is None:
                    raise ValueError(note)
            else:
                X_fold, y_fold = _finite_training_arrays(validation["X_train"], validation["y_train"])
                if config.get("max_rows") and len(y_fold) > int(config["max_rows"]):
                    raise ValueError(f"row count {len(y_fold)} exceeds max_rows={config['max_rows']}")
                policy = config.get("model_policy", "direct")
                if policy != "direct" and validation.get("prediction_policy") == "recursive_panel_forecast":
                    raise ValueError(f"{policy} model does not support recursive feature sets")
                if policy == "group_centered":
                    pred, note = _fit_group_centered_estimator(config, np.asarray(validation["X_train"], dtype=float), np.asarray(validation["y_train"], dtype=float), np.asarray(validation["X_valid"], dtype=float), validation.get("train_df"), validation.get("valid_df"), schema, random_state, len(validation["y_valid"]))
                    if pred is None:
                        raise ValueError(note)
                elif policy == "category_specific":
                    pred, note = _fit_category_specific_estimator(config, np.asarray(validation["X_train"], dtype=float), np.asarray(validation["y_train"], dtype=float), np.asarray(validation["X_valid"], dtype=float), validation.get("train_df"), validation.get("valid_df"), schema, random_state, len(validation["y_valid"]))
                    if pred is None:
                        raise ValueError(note)
                else:
                    estimator = _estimator_for(config["estimator"], random_state, config.get("estimator_params"))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        estimator.fit(X_fold, y_fold)
                        if validation.get("prediction_policy") == "recursive_panel_forecast":
                            pred, recursive_diag = recursive_predict_estimator(
                                estimator,
                                validation["recursive_train_df"],
                                validation["recursive_pred_df"],
                                schema,
                                validation["recursive_feature_state"],
                            )
                            diagnostics = validation.setdefault("diagnostics", {})
                            diagnostics["recursive_panel_forecast"] = recursive_diag
                        else:
                            pred = estimator.predict(np.asarray(validation["X_valid"], dtype=float))
            if pred is None or len(pred) != len(validation["y_valid"]):
                raise ValueError("invalid validation prediction")
            metric = _metric_for_fold(validation["y_valid"], pred, fold, metric_info, validation.get("valid_df"))
            fold_predictions.append(
                {
                    "prediction_key": prediction_key,
                    "fold_id": fold.get("fold_id"),
                    "fold": copy.deepcopy(fold),
                    "model": config["name"],
                    "feature_set": feature_set.get("feature_set_name"),
                    "y_true": np.asarray(validation["y_valid"], dtype=float),
                    "y_pred": np.asarray(pred, dtype=float),
                    "valid_df": validation.get("valid_df"),
                    "n_train_rows": len(validation.get("y_train", [])),
                    "panel_history_enabled": validation.get("feature_mode_actual") in {"basic_plus_panel_history", "recursive_panel_forecast"},
                    "is_primary_fold": bool(fold.get("is_primary", True)),
                }
            )
            metric_diags.append(
                {
                    "fold_id": fold.get("fold_id"),
                    "feature_set": feature_set.get("feature_set_name"),
                    "model_name": config["name"],
                    "block_diagnostics": metric.pop("block_diagnostics"),
                }
            )
        except Exception as exc:
            status = "failed"
            failure = str(exc)
            metric = {"metric_name": metric_info.get("metric_name", "mae"), "mae": None, "block_mae": None, "selected_metric": None}
        diagnostics = validation.get("diagnostics") or {}
        rows.append(
            {
                "validation_strategy": fold.get("strategy"),
                "fold_id": fold.get("fold_id"),
                "is_primary_fold": bool(fold.get("is_primary", True)),
                "feature_set": feature_set.get("feature_set_name"),
                "model_name": config["name"],
                "model_tier": config["tier"],
                "metric_name": metric.get("metric_name"),
                "mae": metric.get("mae"),
                "block_mae": metric.get("block_mae"),
                "selected_metric": metric.get("selected_metric"),
                "n_train_rows": len(validation.get("y_train", [])),
                "n_valid_rows": len(validation.get("y_valid", [])),
                "n_features": len(validation.get("feature_names") or []),
                "panel_history_enabled": validation.get("feature_mode_actual") in {"basic_plus_panel_history", "recursive_panel_forecast"},
                "prediction_policy": validation.get("prediction_policy") or "direct",
                "leakage_safety_status": diagnostics.get("leakage_safety_status", "not_applicable"),
                "fit_status": status,
                "failure_reason": failure,
                "runtime_seconds": round(time.perf_counter() - start, 4),
            }
        )
    return rows, metric_diags, fold_predictions


def _aggregate_scores(validation_rows: list[dict], prediction_key: str) -> dict[str, Any]:
    primary = [row for row in validation_rows if row.get("is_primary_fold") and row.get("fit_status") == "ok" and row.get("selected_metric") is not None]
    values = [float(row["selected_metric"]) for row in primary if np.isfinite(float(row["selected_metric"]))]
    if not values:
        return {"prediction_key": prediction_key, "mean_score": None, "std_score": None, "n_primary_folds": 0}
    return {
        "prediction_key": prediction_key,
        "mean_score": float(np.mean(values)),
        "std_score": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "n_primary_folds": len(values),
    }


TUNABLE_ESTIMATORS = {
    "ridge",
    "elasticnet_small",
    "lasso_small",
    "huber_regressor",
    "extratrees_small",
    "random_forest_small",
    "gradient_boosting_small",
    "hist_gradient_boosting_small",
    "hist_gradient_absolute",
    "k_neighbors_small",
    "xgboost_small",
    "xgboost_medium",
    "lightgbm_small",
    "lightgbm_medium",
    "catboost_small",
    "catboost_medium",
}


def _optuna_module():
    try:
        import optuna
    except Exception:
        return None
    return optuna


def _suggest_estimator_params(trial, estimator_name: str) -> dict:
    if estimator_name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 0.01, 50.0, log=True)}
    if estimator_name == "elasticnet_small":
        return {
            "alpha": trial.suggest_float("alpha", 1e-5, 0.1, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.8),
            "max_iter": 4000,
        }
    if estimator_name == "lasso_small":
        return {"alpha": trial.suggest_float("alpha", 1e-5, 0.05, log=True), "max_iter": 4000}
    if estimator_name == "huber_regressor":
        return {
            "epsilon": trial.suggest_float("epsilon", 1.05, 2.0),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
            "max_iter": 400,
        }
    if estimator_name in {"extratrees_small", "random_forest_small"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180),
            "max_depth": trial.suggest_int("max_depth", 4, 18),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        }
    if estimator_name == "gradient_boosting_small":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 180),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    if estimator_name in {"hist_gradient_boosting_small", "hist_gradient_absolute"}:
        return {
            "max_iter": trial.suggest_int("max_iter", 50, 180),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 60),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 2.0, log=True),
        }
    if estimator_name == "k_neighbors_small":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 15),
            "weights": trial.suggest_categorical("weights", ["distance", "uniform"]),
        }
    if estimator_name in {"xgboost_small", "xgboost_medium"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 120, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 8.0, log=True),
        }
    if estimator_name in {"lightgbm_small", "lightgbm_medium"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 700),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 8.0, log=True),
        }
    if estimator_name in {"catboost_small", "catboost_medium"}:
        return {
            "iterations": trial.suggest_int("iterations", 150, 700),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 8.0, log=True),
        }
    return {}


def _can_tune_candidate(config: dict, feature_set: dict) -> bool:
    if int(config.get("tier", 0)) < 1:
        return False
    if config.get("estimator") not in TUNABLE_ESTIMATORS:
        return False
    return feature_set.get("prediction_policy") != "recursive_panel_forecast"


def _tunable_summary_rows(validation_summary_rows: list[dict], predictions: dict[str, np.ndarray], candidate_contexts: dict[str, dict], n_pred: int, top_k: int) -> list[dict]:
    rows = []
    for row in _candidate_summary_rows(validation_summary_rows, predictions, n_pred):
        key = row.get("prediction_key")
        context = candidate_contexts.get(key)
        if not context or not _can_tune_candidate(context["config"], context["feature_set"]):
            continue
        rows.append(row)
        if len(rows) >= top_k:
            break
    return rows


def _study_best_params(study, optuna) -> tuple[dict | None, float | None, int]:
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None and np.isfinite(float(trial.value))
    ]
    if not completed:
        return None, None, 0
    best = min(completed, key=lambda trial: float(trial.value))
    return dict(best.params), float(best.value), len(completed)


def _build_tuned_candidates(
    candidate_contexts: dict[str, dict],
    predictions: dict[str, np.ndarray],
    validation_summary_rows: list[dict],
    schema: dict,
    metric_info: dict,
    random_state: int,
    n_pred: int,
    top_k_candidates: int,
    n_trials: int,
    timeout_seconds: int,
) -> tuple[list[dict], list[dict]]:
    optuna = _optuna_module()
    if optuna is None:
        return [], [{"model": "optuna_tuning", "feature_set": "", "prediction_key": "", "tier": "", "priority": "", "status": "skipped", "note": "optuna is not installed", "validation_mae": None}]
    if top_k_candidates <= 0 or n_trials <= 0 or timeout_seconds <= 0:
        return [], []

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    selected_rows = _tunable_summary_rows(validation_summary_rows, predictions, candidate_contexts, n_pred, top_k_candidates)
    tuned_candidates: list[dict] = []
    tuning_diagnostics: list[dict] = []

    for row in selected_rows:
        base_key = row["prediction_key"]
        context = candidate_contexts[base_key]
        base_config = context["config"]
        feature_set = context["feature_set"]
        feature_name = context["feature_name"]
        estimator_name = base_config["estimator"]
        tuned_name = f"{base_config['name']}_tuned"
        tuned_key = f"{tuned_name}__{feature_name}"

        def objective(trial):
            trial_config = copy.deepcopy(base_config)
            trial_config["estimator_params"] = _suggest_estimator_params(trial, estimator_name)
            fold_rows, _, _ = _score_estimator_folds(trial_config, feature_set, random_state, schema, metric_info, f"{tuned_key}__trial_{trial.number}")
            summary = _aggregate_scores(fold_rows, tuned_key)
            score = summary.get("mean_score")
            if score is None:
                raise optuna.TrialPruned()
            return float(score)

        try:
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state), pruner=optuna.pruners.MedianPruner(n_warmup_steps=1))
            study.optimize(objective, n_trials=int(n_trials), timeout=float(timeout_seconds), show_progress_bar=False, gc_after_trial=True, catch=(Exception,))
            best_params, best_score, completed_trials = _study_best_params(study, optuna)
        except Exception as exc:
            tuning_diagnostics.append({"model": tuned_name, "feature_set": feature_name, "prediction_key": "", "tier": base_config.get("tier"), "priority": base_config.get("priority"), "status": "failed", "note": f"optuna tuning failed for {base_key}: {exc}", "validation_mae": None})
            continue

        if not best_params:
            tuning_diagnostics.append({"model": tuned_name, "feature_set": feature_name, "prediction_key": "", "tier": base_config.get("tier"), "priority": base_config.get("priority"), "status": "skipped", "note": f"no completed optuna trials for {base_key}", "validation_mae": None})
            continue

        tuned_config = copy.deepcopy(base_config)
        tuned_config.update({"name": tuned_name, "priority": int(base_config.get("priority", 0)) + 100, "estimator_params": best_params, "tuned_from": base_config["name"]})
        fold_rows, metric_details, fold_prediction_rows = _score_estimator_folds(tuned_config, feature_set, random_state, schema, metric_info, tuned_key)
        summary = _aggregate_scores(fold_rows, tuned_key)
        pred, note = _fit_predict_estimator(tuned_config, feature_set, random_state, n_pred, schema=schema)
        if pred is None or summary.get("mean_score") is None:
            tuning_diagnostics.append({"model": tuned_name, "feature_set": feature_name, "prediction_key": "", "tier": tuned_config.get("tier"), "priority": tuned_config.get("priority"), "status": "failed", "note": f"best optuna params could not produce a scored final prediction: {note}", "validation_mae": None, "optuna_best_score": best_score, "optuna_trials": completed_trials})
            continue

        summary.update(
            {
                "model": tuned_name,
                "feature_set": feature_name,
                "tier": tuned_config["tier"],
                "priority": tuned_config["priority"],
                "feature_count": len(feature_set.get("feature_names") or []),
                "tuned_from": base_config["name"],
                "estimator_params": best_params,
                "optuna_best_score": best_score,
                "optuna_trials": completed_trials,
            }
        )
        tuned_candidates.append(
            {
                "prediction_key": tuned_key,
                "prediction": pred,
                "summary": summary,
                "validation_rows": fold_rows,
                "metric_details": metric_details,
                "fold_predictions": fold_prediction_rows,
                "diagnostic": {
                    "model": tuned_name,
                    "feature_set": feature_name,
                    "prediction_key": tuned_key,
                    "tier": tuned_config["tier"],
                    "priority": tuned_config["priority"],
                    "status": "ok",
                    "note": f"tuned_from={base_config['name']}; optuna_trials={completed_trials}; best_params={best_params}",
                    "validation_mae": summary.get("mean_score") if metric_info.get("metric_name") == "mae" else None,
                    "selected_metric_mean": summary.get("mean_score"),
                    "selected_metric_std": summary.get("std_score"),
                    "n_primary_folds": summary.get("n_primary_folds"),
                    "tuned_from": base_config["name"],
                    "estimator_params": best_params,
                    "optuna_best_score": best_score,
                    "optuna_trials": completed_trials,
                },
            }
        )
    return tuned_candidates, tuning_diagnostics


# Tunable hyperparameter: default number of members blended per ensemble recipe.
DEFAULT_ENSEMBLE_MAX_MEMBERS = 5

ENSEMBLE_RECIPE_REGISTRY = [
    {"name": "inverse_score_weighted_top5", "priority": 0, "selector": "top_score", "weighting": "inverse_score"},
    {"name": "diverse_rank_weighted_blend", "priority": 1, "selector": "diverse", "weighting": "rank"},
]


def _row_int(row: dict, key: str, default: int) -> int:
    try:
        return int(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _row_score(row: dict) -> float | None:
    try:
        value = float(row.get("mean_score"))
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _model_family(model_name: str) -> str:
    # Tuned variants share their base model's family so diversity selection does
    # not treat e.g. `ridge` and `ridge_tuned` as different families.
    name = model_name[:-6] if model_name.endswith("_tuned") else model_name
    # Tier-0 baselines share one family: they are all simple non-ML estimates
    # and we do not want a blend filled by several near-baseline members.
    if name in {"global_mean", "group_mean", "recent_history_mean", "latest_observed", "fourier_lowpass"} or name.startswith("rolling_mean"):
        return "baseline"
    # Estimator families. Bagging and boosting trees stay distinct because their
    # predictions decorrelate, but all gradient-boosting variants (including
    # xgboost and the per-category hist-GB) collapse into one boosting family.
    if name in {"ridge", "centered_ridge", "elasticnet_small", "lasso_small", "huber_regressor"}:
        return "linear"
    if name in {"extratrees_small", "centered_extratrees", "random_forest_small", "category_extratrees"}:
        return "bagging_trees"
    if name in {"gradient_boosting_small", "hist_gradient_boosting_small", "hist_gradient_absolute", "category_hgb",
                "xgboost_small", "xgboost_medium", "lightgbm_small", "lightgbm_medium", "catboost_small", "catboost_medium"}:
        return "boosting_trees"
    if name == "k_neighbors_small":
        return "neighbors"
    return "other"


def _model_variant_group(row: dict) -> str:
    name = str(row.get("tuned_from") or row.get("model") or "")
    if name.endswith("_tuned"):
        name = name[:-6]
    if name.startswith("rolling_mean"):
        return "rolling_mean"
    if name in {"centered_ridge"}:
        return "ridge"
    if name in {"centered_extratrees", "category_extratrees"}:
        return "extratrees_small"
    if name in {"category_hgb", "hist_gradient_absolute"}:
        return "hist_gradient_boosting_small"
    if name in {"xgboost_small", "xgboost_medium"}:
        return "xgboost"
    if name in {"lightgbm_small", "lightgbm_medium"}:
        return "lightgbm"
    if name in {"catboost_small", "catboost_medium"}:
        return "catboost"
    return name


def _deduplicate_model_variants(rows: list[dict]) -> list[dict]:
    selected: list[dict] = []
    seen_groups: set[str] = set()
    for row in rows:
        group = _model_variant_group(row)
        if group in seen_groups:
            continue
        selected.append(row)
        seen_groups.add(group)
    return selected


def _candidate_summary_rows(validation_summary_rows: list[dict], predictions: dict[str, np.ndarray], n_pred: int) -> list[dict]:
    rows: list[dict] = []
    for row in validation_summary_rows:
        key = row.get("prediction_key")
        score = _row_score(row)
        if score is None or key not in predictions or str(row.get("feature_set")) == "ensemble":
            continue
        if _finite_prediction(predictions[key], n_pred) is None:
            continue
        item = dict(row)
        item["_score"] = score
        rows.append(item)
    return sorted(rows, key=lambda item: (float(item["_score"]), _row_int(item, "tier", 99), _row_int(item, "priority", 999)))


def _inverse_score_weights(scores: list[float]) -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    positive = arr[np.isfinite(arr) & (arr > 0)]
    floor = max(float(np.min(positive)) * 0.1, 1e-12) if positive.size else 1.0
    raw = 1.0 / np.maximum(arr, floor)
    return raw / raw.sum()


def _rank_weights(n_items: int) -> np.ndarray:
    raw = np.asarray([1.0 / (rank + 1) for rank in range(n_items)], dtype=float)
    return raw / raw.sum()


def _select_diverse_members(rows: list[dict], max_members: int) -> list[dict]:
    selected: list[dict] = []
    used_families: set[str] = set()
    for row in rows:
        family = _model_family(str(row.get("model", "")))
        if family in used_families:
            continue
        selected.append(row)
        used_families.add(family)
        if len(selected) >= max_members:
            break
    return selected


def _blend_prediction(member_keys: list[str], weights: np.ndarray, predictions: dict[str, np.ndarray], n_pred: int) -> np.ndarray | None:
    member_predictions = [_finite_prediction(predictions[key], n_pred) for key in member_keys]
    if any(pred is None for pred in member_predictions):
        return None
    return _finite_prediction(np.average(np.vstack(member_predictions), axis=0, weights=weights), n_pred)


def _score_ensemble_folds(recipe_name: str, prediction_key: str, member_keys: list[str], weights: np.ndarray, fold_predictions: list[dict], metric_info: dict) -> tuple[list[dict], list[dict]]:
    by_key: dict[str, dict[Any, dict]] = {}
    for row in fold_predictions:
        by_key.setdefault(row["prediction_key"], {})[row.get("fold_id")] = row
    if not member_keys or any(key not in by_key for key in member_keys):
        return [], []

    common_fold_ids = set(by_key[member_keys[0]])
    for key in member_keys[1:]:
        common_fold_ids &= set(by_key[key])

    rows: list[dict] = []
    metric_diags: list[dict] = []
    for fold_id in sorted(common_fold_ids, key=lambda value: str(value)):
        records = [by_key[key][fold_id] for key in member_keys]
        y_true = np.asarray(records[0]["y_true"], dtype=float)
        member_fold_preds: list[np.ndarray] = []
        compatible = True
        for record in records:
            record_y = np.asarray(record["y_true"], dtype=float)
            pred = _finite_prediction(record["y_pred"], len(y_true))
            if pred is None or len(record_y) != len(y_true) or not np.allclose(record_y, y_true, equal_nan=True):
                compatible = False
                break
            member_fold_preds.append(pred)
        if not compatible:
            continue

        fold = records[0].get("fold") or {"fold_id": fold_id}
        pred = np.average(np.vstack(member_fold_preds), axis=0, weights=weights)
        metric = _metric_for_fold(y_true, pred, fold, metric_info, records[0].get("valid_df"))
        metric_diags.append(
            {
                "fold_id": fold.get("fold_id"),
                "feature_set": "ensemble",
                "model_name": recipe_name,
                "block_diagnostics": metric.pop("block_diagnostics"),
            }
        )
        rows.append(
            {
                "validation_strategy": fold.get("strategy"),
                "fold_id": fold.get("fold_id"),
                "is_primary_fold": bool(fold.get("is_primary", True)),
                "feature_set": "ensemble",
                "model_name": recipe_name,
                "model_tier": 3,
                "metric_name": metric.get("metric_name"),
                "mae": metric.get("mae"),
                "block_mae": metric.get("block_mae"),
                "selected_metric": metric.get("selected_metric"),
                "n_train_rows": max(int(record.get("n_train_rows") or 0) for record in records),
                "n_valid_rows": len(y_true),
                "n_features": len(member_keys),
                "panel_history_enabled": any(bool(record.get("panel_history_enabled")) for record in records),
                "prediction_policy": "ensemble",
                "leakage_safety_status": "fold_safe_ensemble",
                "fit_status": "ok",
                "failure_reason": "",
                "runtime_seconds": 0.0,
            }
        )
    return rows, metric_diags


def _build_ensemble_candidates(predictions: dict[str, np.ndarray], validation_summary_rows: list[dict], fold_predictions: list[dict], metric_info: dict, n_pred: int, ensemble_max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS) -> list[dict]:
    base_rows = _deduplicate_model_variants(_candidate_summary_rows(validation_summary_rows, predictions, n_pred))
    if len(base_rows) < 2 or not fold_predictions:
        return []

    candidates: list[dict] = []
    for recipe in ENSEMBLE_RECIPE_REGISTRY:
        # A recipe may still pin its own size; otherwise use the tunable default.
        max_members = int(recipe.get("max_members") or ensemble_max_members)
        members = base_rows[:max_members] if recipe["selector"] == "top_score" else _select_diverse_members(base_rows, max_members)
        if len(members) < 2:
            continue
        member_keys = [row["prediction_key"] for row in members]
        weights = _inverse_score_weights([float(row["_score"]) for row in members]) if recipe["weighting"] == "inverse_score" else _rank_weights(len(members))
        pred = _blend_prediction(member_keys, weights, predictions, n_pred)
        if pred is None:
            continue
        prediction_key = f"{recipe['name']}__ensemble"
        fold_rows, metric_diags = _score_ensemble_folds(recipe["name"], prediction_key, member_keys, weights, fold_predictions, metric_info)
        summary = _aggregate_scores(fold_rows, prediction_key)
        if summary.get("mean_score") is None:
            continue
        summary.update(
            {
                "model": recipe["name"],
                "feature_set": "ensemble",
                "tier": 3,
                "priority": int(recipe["priority"]),
                "feature_count": len(member_keys),
                "ensemble_members": member_keys,
                "ensemble_weights": [float(weight) for weight in weights],
            }
        )
        candidates.append(
            {
                "prediction_key": prediction_key,
                "prediction": pred,
                "summary": summary,
                "validation_rows": fold_rows,
                "metric_details": metric_diags,
                "diagnostic": {
                    "model": recipe["name"],
                    "feature_set": "ensemble",
                    "prediction_key": prediction_key,
                    "tier": 3,
                    "priority": int(recipe["priority"]),
                    "status": "ok",
                    "note": f"members={member_keys}; weights={[round(float(weight), 6) for weight in weights]}",
                    "validation_mae": summary.get("mean_score") if metric_info.get("metric_name") == "mae" else None,
                    "selected_metric_mean": summary.get("mean_score"),
                    "selected_metric_std": summary.get("std_score"),
                    "n_primary_folds": summary.get("n_primary_folds"),
                    "ensemble_members": member_keys,
                    "ensemble_weights": [float(weight) for weight in weights],
                },
            }
        )
    return candidates


def _select_prediction(predictions: dict[str, np.ndarray], diagnostics: list[dict], validation_summary_rows: list[dict], n_pred: int) -> tuple[str, np.ndarray, bool]:
    scored = [row for row in validation_summary_rows if row.get("mean_score") is not None and row.get("prediction_key") in predictions]
    if scored:
        scored = sorted(scored, key=lambda row: (float(row["mean_score"]), int(row.get("tier", 99)), int(row.get("feature_count", 10**9))))
        best_score = float(scored[0]["mean_score"])
        tolerance = max(0.001, abs(best_score) * 0.001)
        tied = [row for row in scored if abs(float(row["mean_score"]) - best_score) <= tolerance]
        chosen = sorted(tied, key=lambda row: (int(row.get("tier", 99)), int(row.get("feature_count", 10**9)), int(row.get("priority", 999))))[0]
        return chosen["prediction_key"], predictions[chosen["prediction_key"]], len(tied) > 1

    preferred = [key for key in predictions if key.startswith("ridge__basic_plus_panel_history") or key.startswith("extratrees_small__basic_plus_panel_history")]
    if len(preferred) >= 2:
        key = "fast_model_ensemble__basic_plus_panel_history"
        predictions[key] = np.mean([predictions[item] for item in preferred[:3]], axis=0)
        return key, predictions[key], False
    for name in ["ridge", "extratrees_small", "latest_observed", "recent_history_mean", "group_mean", "global_mean"]:
        matches = [key for key in predictions if key.startswith(f"{name}__")]
        if matches:
            return matches[0], predictions[matches[0]], False
    return "zero_fallback", np.zeros(n_pred, dtype=float), False


def train_model_zoo(
    feature_sets: list[dict],
    validation_plan: dict | None,
    schema: dict,
    mode: str = "full",
    time_budget_seconds: int | None = None,
    random_state: int = 42,
    metric_info: dict | None = None,
    tuning_mode: str = "on",
    tuning_top_k_candidates: int = 5,
    tuning_n_trials: int = 8,
    tuning_timeout_seconds: int = 60,
    rolling_mean_window: float = DEFAULT_ROLLING_MEAN_WINDOW,
    ensemble_max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
) -> dict:
    """Train priority-scheduled models and select by primary validation metric."""
    if not feature_sets:
        raise ValueError("At least one feature set is required.")
    metric_info = metric_info or {"metric_name": "mae", "block_column": None}
    budget = TimeBudget(time_budget_seconds)
    registry = sorted(get_model_registry(mode), key=lambda item: (item["tier"], item["priority"]))
    first = feature_sets[0]
    n_pred = int(first["X_pred"].shape[0])
    y = np.asarray(first["y_train"], dtype=float)
    finite_y = y[np.isfinite(y)]
    global_mean = float(np.mean(finite_y)) if finite_y.size else 0.0
    predictions: dict[str, np.ndarray] = {}
    diagnostics: list[dict[str, Any]] = []
    validation_results: list[dict[str, Any]] = []
    validation_metric_details: list[dict[str, Any]] = []
    validation_summary_rows: list[dict[str, Any]] = []
    fold_predictions: list[dict[str, Any]] = []
    candidate_contexts: dict[str, dict[str, Any]] = {}

    # Feature-agnostic baselines ignore the feature matrix, so scoring them on
    # every feature set just duplicates identical rows. Score them once, on a
    # single anchor feature set (prefer "basic"; fall back to the first set).
    _fs_names = [fs.get("feature_set_name", "features") for fs in feature_sets]
    baseline_anchor = "basic" if "basic" in _fs_names else (_fs_names[0] if _fs_names else None)
    FEATURE_AGNOSTIC_BASELINES = {"global_mean", "group_mean"}

    for config in registry:
        if config["tier"] >= 2 and budget.should_stop_optional(buffer_seconds=300):
            diagnostics.append({"model": config["name"], "feature_set": "", "tier": config["tier"], "priority": config["priority"], "status": "skipped", "note": "optional model skipped near time limit", "validation_mae": None})
            continue
        optional_dependency = config.get("optional_dependency")
        if optional_dependency and not _dependency_available(optional_dependency):
            for feature_set in feature_sets:
                diagnostics.append(
                    {
                        "model": config["name"],
                        "feature_set": feature_set.get("feature_set_name", "features"),
                        "prediction_key": "",
                        "tier": config["tier"],
                        "priority": config["priority"],
                        "status": "skipped",
                        "note": f"optional dependency {optional_dependency} is not installed",
                        "validation_mae": None,
                    }
                )
            continue
        for feature_set in feature_sets:
            feature_name = feature_set.get("feature_set_name", "features")
            prediction_key = f"{config['name']}__{feature_name}"
            if feature_set.get("prediction_policy") == "recursive_panel_forecast" and config["tier"] == 0:
                diagnostics.append({"model": config["name"], "feature_set": feature_name, "tier": config["tier"], "priority": config["priority"], "status": "skipped", "note": "recursive panel forecast is only scored for learned estimators", "validation_mae": None})
                continue
            if config["tier"] == 0 and config["name"] in {"recent_history_mean", "latest_observed"} and feature_name != "basic_plus_panel_history":
                diagnostics.append({"model": config["name"], "feature_set": feature_name, "tier": config["tier"], "priority": config["priority"], "status": "skipped", "note": "requires panel history features", "validation_mae": None})
                continue
            if config["name"] in FEATURE_AGNOSTIC_BASELINES and feature_name != baseline_anchor:
                diagnostics.append({"model": config["name"], "feature_set": feature_name, "tier": config["tier"], "priority": config["priority"], "status": "skipped", "note": "feature-agnostic baseline scored once on the anchor feature set", "validation_mae": None})
                continue

            config_rolling_mean_window = float(config.get("rolling_mean_window", rolling_mean_window))
            fold_rows, fold_metric_details, fold_prediction_rows = _score_estimator_folds(config, feature_set, random_state, schema, metric_info, prediction_key, rolling_mean_window=config_rolling_mean_window)
            validation_results.extend(fold_rows)
            validation_metric_details.extend(fold_metric_details)
            fold_predictions.extend(fold_prediction_rows)
            summary = _aggregate_scores(fold_rows, prediction_key)
            summary.update({"model": config["name"], "feature_set": feature_name, "tier": config["tier"], "priority": config["priority"], "feature_count": len(feature_set.get("feature_names") or [])})
            validation_summary_rows.append(summary)

            if config["tier"] == 0:
                pred, note = _final_baseline_prediction(config["name"], feature_set, schema, global_mean, n_pred, rolling_mean_window=config_rolling_mean_window)
            else:
                pred, note = _fit_predict_estimator(config, feature_set, random_state, n_pred, schema=schema)
            status = "ok" if pred is not None else "skipped" if "exceeds" in note or "requires" in note or "unavailable" in note else "failed"
            if pred is not None:
                predictions[prediction_key] = pred
                candidate_contexts[prediction_key] = {"config": copy.deepcopy(config), "feature_set": feature_set, "feature_name": feature_name}
            diagnostics.append(
                {
                    "model": config["name"],
                    "feature_set": feature_name,
                    "prediction_key": prediction_key if pred is not None else "",
                    "tier": config["tier"],
                    "priority": config["priority"],
                    "status": status,
                    "note": note,
                    "validation_mae": summary.get("mean_score") if metric_info.get("metric_name") == "mae" else None,
                    "selected_metric_mean": summary.get("mean_score"),
                    "selected_metric_std": summary.get("std_score"),
                    "n_primary_folds": summary.get("n_primary_folds"),
                }
            )
        budget.mark(config["name"])

    tuning_mode = (tuning_mode or "off").lower()
    if tuning_mode == "on" and validation_plan and validation_plan.get("primary_fold_ids"):
        if budget.should_stop_optional(buffer_seconds=max(60, int(tuning_timeout_seconds))):
            diagnostics.append({"model": "optuna_tuning", "feature_set": "", "prediction_key": "", "tier": "", "priority": "", "status": "skipped", "note": "optuna tuning skipped near time limit", "validation_mae": None})
        else:
            tuned_candidates, tuning_diagnostics = _build_tuned_candidates(
                candidate_contexts,
                predictions,
                validation_summary_rows,
                schema,
                metric_info,
                random_state,
                n_pred,
                top_k_candidates=int(tuning_top_k_candidates),
                n_trials=int(tuning_n_trials),
                timeout_seconds=int(tuning_timeout_seconds),
            )
            diagnostics.extend(tuning_diagnostics)
            for tuned in tuned_candidates:
                predictions[tuned["prediction_key"]] = tuned["prediction"]
                validation_results.extend(tuned["validation_rows"])
                validation_metric_details.extend(tuned["metric_details"])
                validation_summary_rows.append(tuned["summary"])
                fold_predictions.extend(tuned["fold_predictions"])
                diagnostics.append(tuned["diagnostic"])
            if tuned_candidates:
                budget.mark("optuna_tuning")
    elif tuning_mode == "on":
        diagnostics.append({"model": "optuna_tuning", "feature_set": "", "prediction_key": "", "tier": "", "priority": "", "status": "skipped", "note": "optuna tuning requires primary validation folds", "validation_mae": None})

    for ensemble in _build_ensemble_candidates(predictions, validation_summary_rows, fold_predictions, metric_info, n_pred, ensemble_max_members=ensemble_max_members):
        predictions[ensemble["prediction_key"]] = ensemble["prediction"]
        validation_results.extend(ensemble["validation_rows"])
        validation_metric_details.extend(ensemble["metric_details"])
        validation_summary_rows.append(ensemble["summary"])
        diagnostics.append(ensemble["diagnostic"])

    if not predictions:
        predictions["global_mean__fallback"] = np.full(n_pred, global_mean, dtype=float)
        diagnostics.append({"model": "global_mean", "feature_set": "fallback", "prediction_key": "global_mean__fallback", "tier": 0, "priority": 999, "status": "ok", "note": "fallback after all models failed", "validation_mae": None})

    selected_key, selected_prediction, tie_breaker = _select_prediction(predictions, diagnostics, validation_summary_rows, n_pred)
    selected_model = selected_key.split("__", 1)[0]
    selected_feature_set = selected_key.split("__", 1)[1] if "__" in selected_key else ""
    selected_score = next((row.get("mean_score") for row in validation_summary_rows if row.get("prediction_key") == selected_key), None)
    fallback_score = next((row.get("mean_score") for row in validation_summary_rows if row.get("prediction_key", "").startswith("global_mean__")), None)
    for row in diagnostics:
        row["selected"] = row.get("prediction_key") == selected_key
    diagnostics.append(
        {
            "model": selected_model,
            "feature_set": selected_feature_set,
            "prediction_key": selected_key,
            "tier": "",
            "priority": "",
            "status": "selected",
            "note": f"selected_prediction={selected_key}",
            "validation_mae": selected_score if metric_info.get("metric_name") == "mae" else None,
            "selected_metric_mean": selected_score,
            "selected": True,
        }
    )

    primary_fold_ids = (validation_plan or {}).get("primary_fold_ids") or []
    diagnostic_fold_ids = (validation_plan or {}).get("diagnostic_fold_ids") or []
    validation_summary = {
        "selected_strategy": (validation_plan or {}).get("strategy"),
        "selected_metric": metric_info.get("metric_name", "mae"),
        "selected_feature_set": selected_feature_set,
        "selected_model": selected_model,
        "selected_prediction_key": selected_key,
        "selected_score": selected_score,
        "fallback_score": fallback_score,
        "n_primary_folds": len(primary_fold_ids),
        "n_diagnostic_folds": len(diagnostic_fold_ids),
        "tie_breaker_applied": tie_breaker,
        "warnings": (validation_plan or {}).get("warnings") or [],
    }
    metric_diagnostics = {
        "metric_info": metric_info,
        "fold_metric_details": validation_metric_details,
    }
    return {
        "models": [row["prediction_key"] for row in diagnostics if row.get("prediction_key")],
        "predictions": predictions,
        "diagnostics": diagnostics,
        "validation_results": validation_results,
        "validation_results_summary": validation_summary,
        "validation_metric_diagnostics": metric_diagnostics,
        "selected_model": selected_model,
        "selected_prediction": selected_prediction,
        "selected_prediction_key": selected_key,
        "selected_feature_set": selected_feature_set,
        "feature_count": len(first.get("feature_names") or []),
        "model_mode": mode,
        "tuning": {"mode": tuning_mode, "top_k_candidates": tuning_top_k_candidates, "n_trials": tuning_n_trials, "timeout_seconds": tuning_timeout_seconds},
        "validation_strategy": (validation_plan or {}).get("strategy"),
        "time_budget": {"max_seconds": time_budget_seconds, "marks": budget.marks},
    }


def train_minimal_model_zoo(
    X_train,
    y_train,
    X_pred,
    schema,
    feature_names,
    random_state: int = 42,
    train_df=None,
    pred_df=None,
):
    """Backward-compatible wrapper around the priority-scheduled zoo."""
    feature_set = {
        "feature_set_name": "basic",
        "X_train": np.asarray(X_train, dtype=float),
        "y_train": np.asarray(y_train, dtype=float),
        "X_pred": np.asarray(X_pred, dtype=float),
        "feature_names": feature_names,
        "train_df": train_df,
        "pred_df": pred_df,
        "validation_folds": [],
        "validation": None,
    }
    return train_model_zoo([feature_set], validation_plan=None, schema=schema, mode="minimal", random_state=random_state)
