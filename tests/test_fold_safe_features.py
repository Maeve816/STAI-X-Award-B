from __future__ import annotations

import pandas as pd

from src.features import build_fold_features
from src.models import _select_prediction


def _schema():
    return {
        "time_column": "period",
        "target_column": "y",
        "row_id_column": "row_id",
        "entity_columns": ["entity"],
        "category_columns": [],
        "feature_columns": ["period", "entity", "x"],
        "numeric_feature_columns": ["period", "x"],
        "categorical_feature_columns": ["entity"],
        "text_columns": [],
        "path_columns": [],
    }


def _train_df():
    return pd.DataFrame(
        {
            "row_id": [f"r{i}" for i in range(8)],
            "period": [1, 2, 3, 4, 1, 2, 3, 4],
            "entity": ["a"] * 4 + ["b"] * 4,
            "x": [0.1, 0.2, 0.3, 0.4, 1.1, 1.2, 1.3, 1.4],
            "y": [10.0, 12.0, 99.0, 101.0, 2.0, 3.0, 88.0, 89.0],
        }
    )


def test_build_fold_features_uses_train_history_only_for_valid_rows():
    df = _train_df()
    fold = {
        "fold_id": "safe",
        "strategy": "time_last_block",
        "train_indices": [0, 1, 4, 5],
        "valid_indices": [2, 3, 6, 7],
        "is_primary": True,
    }
    result = build_fold_features(df, _schema(), fold, "basic_plus_panel_history", enable_panel_history=True)
    assert result["diagnostics"]["validation_target_used"] is False
    assert result["diagnostics"]["leakage_safety_status"] == "pass"
    assert result["feature_mode_actual"] == "basic_plus_panel_history"
    assert len(result["y_valid"]) == 4


def test_selection_tie_breaker_prefers_lower_tier_model():
    predictions = {
        "global_mean__basic": [1.0, 1.0],
        "ridge__basic": [1.0, 1.0],
    }
    summary_rows = [
        {"prediction_key": "ridge__basic", "mean_score": 1.0001, "tier": 1, "feature_count": 4, "priority": 10},
        {"prediction_key": "global_mean__basic", "mean_score": 1.0, "tier": 0, "feature_count": 4, "priority": 0},
    ]
    selected_key, _, tie_breaker = _select_prediction(predictions, [], summary_rows, 2)
    assert selected_key == "global_mean__basic"
    assert tie_breaker is True
