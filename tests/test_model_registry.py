from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import get_model_registry
from src.models import train_model_zoo
from src.models import _candidate_summary_rows
from src.models import _deduplicate_model_variants
from src.models import _select_diverse_members


def _names(mode: str) -> set[str]:
    return {item["name"] for item in get_model_registry(mode)}


def test_quick_mode_uses_tier_zero_and_one_only():
    registry = get_model_registry("quick")
    assert registry
    assert all(item["tier"] <= 1 for item in registry)
    assert {"global_mean", "group_mean", "rolling_mean", "rolling_mean_w4", "rolling_mean_w6", "rolling_mean_w8p5", "fourier_lowpass", "ridge", "extratrees_small", "centered_ridge"}.issubset(_names("quick"))


def test_full_mode_includes_tier_two_models():
    registry = get_model_registry("full")
    assert any(item["tier"] == 2 for item in registry)
    assert "random_forest_small" in _names("full")
    assert "gradient_boosting_small" in _names("full")
    assert "xgboost_small" in _names("full")
    assert "xgboost_medium" in _names("full")
    assert {"hist_gradient_absolute", "centered_extratrees", "category_extratrees", "category_hgb"}.issubset(_names("full"))


def test_minimal_mode_is_small_but_has_fallbacks():
    names = _names("minimal")
    assert {"global_mean", "group_mean", "rolling_mean_w6", "ridge", "extratrees_small"}.issubset(names)
    assert "random_forest_small" not in names


def test_linear_robust_models_support_medium_sized_folds():
    registry = {item["name"]: item for item in get_model_registry("quick")}
    for name in ["lasso_small", "huber_regressor"]:
        max_rows = registry[name]["max_rows"]
        assert max_rows is None or max_rows >= 30000


def test_ensemble_candidate_pool_includes_tier_zero_models():
    rows = [
        {"prediction_key": "rolling_mean_w8p5__basic", "model": "rolling_mean_w8p5", "feature_set": "basic", "tier": 0, "priority": 7, "mean_score": 0.88},
        {"prediction_key": "ridge__basic", "model": "ridge", "feature_set": "basic", "tier": 1, "priority": 10, "mean_score": 0.93},
        {"prediction_key": "some_blend__ensemble", "model": "some_blend", "feature_set": "ensemble", "tier": 3, "priority": 0, "mean_score": 0.87},
    ]
    predictions = {
        "rolling_mean_w8p5__basic": np.asarray([1.0, 1.0]),
        "ridge__basic": np.asarray([2.0, 2.0]),
        "some_blend__ensemble": np.asarray([3.0, 3.0]),
    }

    candidates = _candidate_summary_rows(rows, predictions, n_pred=2)
    keys = [row["prediction_key"] for row in candidates]

    assert keys == ["rolling_mean_w8p5__basic", "ridge__basic"]


def test_ensemble_candidate_pool_keeps_best_model_variant_only():
    rows = [
        {"prediction_key": "extratrees_small_tuned__basic_plus_panel_history", "model": "extratrees_small_tuned", "tuned_from": "extratrees_small", "feature_set": "basic_plus_panel_history", "_score": 0.86},
        {"prediction_key": "extratrees_small__recursive_panel_forecast", "model": "extratrees_small", "feature_set": "recursive_panel_forecast", "_score": 0.87},
        {"prediction_key": "extratrees_small__basic", "model": "extratrees_small", "feature_set": "basic", "_score": 0.90},
        {"prediction_key": "rolling_mean_w8p5__basic", "model": "rolling_mean_w8p5", "feature_set": "basic", "_score": 0.88},
        {"prediction_key": "rolling_mean_w6__basic", "model": "rolling_mean_w6", "feature_set": "basic", "_score": 0.91},
        {"prediction_key": "ridge__basic", "model": "ridge", "feature_set": "basic", "_score": 0.93},
    ]

    keys = [row["prediction_key"] for row in _deduplicate_model_variants(rows)]

    assert keys == [
        "extratrees_small_tuned__basic_plus_panel_history",
        "rolling_mean_w8p5__basic",
        "ridge__basic",
    ]


def test_wave_baselines_score_panel_folds():
    train_df = pd.DataFrame(
        {
            "period": list(range(10)),
            "jurisdiction": ["aa"] * 10,
            "category": ["all"] * 10,
            "y": np.arange(10, dtype=float),
        }
    )
    pred_df = pd.DataFrame(
        {
            "period": [10, 11],
            "jurisdiction": ["aa", "aa"],
            "category": ["all", "all"],
        }
    )
    x = np.arange(10, dtype=float).reshape(-1, 1)
    feature_set = {
        "feature_set_name": "basic",
        "X_train": x,
        "y_train": train_df["y"].to_numpy(dtype=float),
        "X_pred": np.asarray([[10.0], [11.0]]),
        "feature_names": ["period"],
        "validation_folds": [
            {
                "fold": {"fold_id": "fold0", "strategy": "unit", "is_primary": True},
                "X_train": x[:8],
                "y_train": train_df.loc[:7, "y"].to_numpy(dtype=float),
                "X_valid": x[8:],
                "y_valid": train_df.loc[8:, "y"].to_numpy(dtype=float),
                "feature_names": ["period"],
                "train_df": train_df.iloc[:8].copy(),
                "valid_df": train_df.iloc[8:].copy(),
            }
        ],
        "train_df": train_df,
        "pred_df": pred_df,
    }
    schema = {
        "target_column": "y",
        "time_column": "period",
        "entity_columns": ["jurisdiction"],
        "category_columns": ["category"],
    }

    result = train_model_zoo(
        [feature_set],
        validation_plan={"strategy": "unit", "primary_fold_ids": ["fold0"]},
        schema=schema,
        mode="quick",
        random_state=0,
        tuning_mode="off",
    )

    key = "rolling_mean__basic"
    assert key in result["predictions"]
    assert np.allclose(result["predictions"][key], [6.5, 6.5])
    assert "rolling_mean_w4__basic" in result["predictions"]
    assert np.allclose(result["predictions"]["rolling_mean_w4__basic"], [7.5, 7.5])
    assert "rolling_mean_w6__basic" in result["predictions"]
    assert np.allclose(result["predictions"]["rolling_mean_w6__basic"], [6.5, 6.5])
    assert "rolling_mean_w8p5__basic" in result["predictions"]
    rows = [row for row in result["validation_results"] if row.get("model_name") == "rolling_mean"]
    assert rows and rows[0]["fit_status"] == "ok" and rows[0]["selected_metric"] is not None
    tuned_rows = [row for row in result["validation_results"] if row.get("model_name") in {"rolling_mean_w4", "rolling_mean_w6", "rolling_mean_w8p5"}]
    assert {row["model_name"] for row in tuned_rows} == {"rolling_mean_w4", "rolling_mean_w6", "rolling_mean_w8p5"}


def test_registry_has_no_heavy_model_names():
    # lightgbm / catboost are allowed gradient-boosting libraries (optional deps);
    # only GPU/deep-learning and AutoML frameworks remain disallowed.
    forbidden = {"torch", "tensorflow", "automl"}
    all_names = " ".join(sorted(_names("full"))).lower()
    for token in forbidden:
        assert token not in all_names


def test_optional_dependency_models_skip_when_missing(monkeypatch):
    def unavailable(module_name):
        return module_name != "xgboost"

    monkeypatch.setattr("src.models._dependency_available", unavailable)
    feature_set = {
        "feature_set_name": "basic",
        "X_train": np.asarray([[0.0], [1.0], [2.0]]),
        "y_train": np.asarray([0.0, 1.0, 2.0]),
        "X_pred": np.asarray([[3.0]]),
        "feature_names": ["x"],
        "validation_folds": [],
        "train_df": None,
        "pred_df": None,
    }
    result = train_model_zoo([feature_set], validation_plan=None, schema={}, mode="full", random_state=0, tuning_mode="off")
    rows = [row for row in result["diagnostics"] if row.get("model") in {"xgboost_small", "xgboost_medium"}]
    assert rows
    assert all(row["status"] == "skipped" for row in rows)
    assert "not installed" in rows[0]["note"]


def test_ensemble_candidates_are_added_and_scored():
    x = np.column_stack([np.linspace(0.0, 1.0, 24), np.linspace(1.0, 0.0, 24)])
    y = 2.0 * x[:, 0] - 0.5 * x[:, 1] + np.sin(x[:, 0] * 3.0) * 0.05
    feature_set = {
        "feature_set_name": "basic",
        "X_train": x,
        "y_train": y,
        "X_pred": np.asarray([[0.15, 0.85], [0.45, 0.55], [0.75, 0.25]]),
        "feature_names": ["trend", "reverse_trend"],
        "validation_folds": [
            {
                "fold": {"fold_id": 0, "strategy": "unit", "is_primary": True},
                "X_train": x[:18],
                "y_train": y[:18],
                "X_valid": x[18:],
                "y_valid": y[18:],
                "feature_names": ["trend", "reverse_trend"],
            }
        ],
        "train_df": None,
        "pred_df": None,
    }

    result = train_model_zoo([feature_set], validation_plan={"strategy": "unit", "primary_fold_ids": [0]}, schema={}, mode="quick", random_state=0, tuning_mode="off")
    assert "inverse_score_weighted_top5__ensemble" in result["predictions"]
    assert "diverse_rank_weighted_blend__ensemble" in result["predictions"]
    assert result["predictions"]["inverse_score_weighted_top5__ensemble"].shape == (3,)
    assert result["predictions"]["diverse_rank_weighted_blend__ensemble"].shape == (3,)

    ensemble_rows = [row for row in result["validation_results"] if row.get("feature_set") == "ensemble"]
    assert {row["model_name"] for row in ensemble_rows} == {"inverse_score_weighted_top5", "diverse_rank_weighted_blend"}
    assert all(row["fit_status"] == "ok" and row["selected_metric"] is not None for row in ensemble_rows)


def test_diverse_ensemble_keeps_one_member_per_model_family():
    rows = [
        {"prediction_key": "extratrees_small_tuned__basic_plus_panel_history", "model": "extratrees_small_tuned", "feature_set": "basic_plus_panel_history", "_score": 0.86},
        {"prediction_key": "ridge_tuned__basic_plus_panel_history", "model": "ridge_tuned", "feature_set": "basic_plus_panel_history", "_score": 0.90},
        {"prediction_key": "extratrees_small__recursive_panel_forecast", "model": "extratrees_small", "feature_set": "recursive_panel_forecast", "_score": 0.91},
        {"prediction_key": "lasso_small__recursive_panel_forecast", "model": "lasso_small", "feature_set": "recursive_panel_forecast", "_score": 0.92},
        {"prediction_key": "centered_ridge_tuned__basic", "model": "centered_ridge_tuned", "feature_set": "basic", "_score": 0.93},
        {"prediction_key": "xgboost_small__basic", "model": "xgboost_small", "feature_set": "basic", "_score": 0.94},
    ]

    members = _select_diverse_members(rows, max_members=5)
    keys = [row["prediction_key"] for row in members]

    assert keys == [
        "extratrees_small_tuned__basic_plus_panel_history",
        "ridge_tuned__basic_plus_panel_history",
        "xgboost_small__basic",
    ]
    assert "extratrees_small__recursive_panel_forecast" not in keys


def test_optuna_tuned_candidates_are_added_before_ensembles():
    pytest.importorskip("optuna")
    x = np.column_stack([np.linspace(0.0, 1.0, 20), np.linspace(1.0, 0.0, 20)])
    y = 1.5 * x[:, 0] + 0.25 * x[:, 1]
    feature_set = {
        "feature_set_name": "basic",
        "X_train": x,
        "y_train": y,
        "X_pred": np.asarray([[0.2, 0.8], [0.8, 0.2]]),
        "feature_names": ["trend", "reverse_trend"],
        "validation_folds": [
            {
                "fold": {"fold_id": 0, "strategy": "unit", "is_primary": True},
                "X_train": x[:15],
                "y_train": y[:15],
                "X_valid": x[15:],
                "y_valid": y[15:],
                "feature_names": ["trend", "reverse_trend"],
            }
        ],
        "train_df": None,
        "pred_df": None,
    }

    result = train_model_zoo(
        [feature_set],
        validation_plan={"strategy": "unit", "primary_fold_ids": [0]},
        schema={},
        mode="minimal",
        random_state=0,
        tuning_mode="on",
        tuning_top_k_candidates=2,
        tuning_n_trials=2,
        tuning_timeout_seconds=10,
    )
    tuned_keys = [key for key in result["predictions"] if "_tuned__basic" in key]
    assert tuned_keys
    assert any(row.get("model", "").endswith("_tuned") and row.get("status") == "ok" for row in result["diagnostics"])
    assert result["tuning"] == {"mode": "on", "top_k_candidates": 2, "n_trials": 2, "timeout_seconds": 10}
