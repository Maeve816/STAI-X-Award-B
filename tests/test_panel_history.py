from __future__ import annotations

import pandas as pd

from src.panel_history import (
    audit_lag_feature_safety,
    build_fold_safe_lag_features,
    build_prediction_history_features,
    build_training_lag_features,
    detect_panel_capability,
)


def _schema():
    return {
        "time_column": "period",
        "target_column": "y",
        "entity_columns": ["entity"],
        "category_columns": ["category"],
    }


def _train_df():
    return pd.DataFrame(
        {
            "period": [1, 2, 3, 4, 1, 2, 3, 4],
            "entity": ["a"] * 4 + ["b"] * 4,
            "category": ["x"] * 8,
            "y": [10.0, 12.0, 15.0, 19.0, 3.0, 4.0, 6.0, 9.0],
        }
    )


def test_training_lags_use_past_rows_only():
    features, diagnostics = build_training_lag_features(_train_df(), _schema(), lags=[1, 2], windows=[3])
    assert diagnostics["validation_target_used"] is False
    assert pd.isna(features.loc[0, "target_lag_1"])
    assert features.loc[1, "target_lag_1"] == 10.0
    assert features.loc[2, "target_lag_1"] == 12.0
    assert features.loc[2, "target_lag_2"] == 10.0


def test_training_lags_use_schema_time_mapping():
    df = pd.DataFrame(
        {
            "period": ["a1", "m5", "z9"],
            "entity": ["a", "a", "a"],
            "category": ["x", "x", "x"],
            "y": [2.0, 3.0, 1.0],
        }
    )
    schema = _schema()
    schema["time_resolution"] = {
        "source": "mapping_file",
        "order_map": {"z9": 1.0, "a1": 2.0, "m5": 3.0},
        "confidence": 1.0,
    }
    features, diagnostics = build_training_lag_features(df, schema, lags=[1], windows=[3])
    assert diagnostics["time_resolution"]["source"] == "mapping_file"
    assert features.loc[0, "target_lag_1"] == 1.0
    assert features.loc[1, "target_lag_1"] == 2.0


def test_prediction_history_uses_training_history_only():
    train = _train_df()
    pred = pd.DataFrame({"period": [5, 5], "entity": ["a", "c"], "category": ["x", "x"], "y": [999.0, 999.0]})
    features, diagnostics = build_prediction_history_features(train, pred, _schema(), lags=[1, 2], windows=[3])
    assert diagnostics["validation_target_used"] is False
    assert features.loc[0, "target_latest_observed"] == 19.0
    assert features.loc[0, "target_lag_2"] == 15.0
    assert pd.isna(features.loc[1, "target_latest_observed"])


def test_fold_safe_valid_rows_do_not_use_valid_targets():
    train = _train_df()
    train_features, valid_features, diagnostics = build_fold_safe_lag_features(
        train,
        _schema(),
        fold_train_indices=[0, 1, 4, 5],
        fold_valid_indices=[2, 3, 6, 7],
        lags=[1, 2],
        windows=[3],
    )
    assert not train_features.empty
    assert diagnostics["validation_target_used"] is False
    assert valid_features.loc[2, "target_latest_observed"] == 12.0
    assert valid_features.loc[3, "target_latest_observed"] == 12.0
    assert audit_lag_feature_safety(diagnostics)["status"] == "pass"


def test_detect_panel_capability_requires_group_time_target():
    assert detect_panel_capability(_schema())["enabled"] is True
    disabled = detect_panel_capability({"time_column": "period", "target_column": "y", "entity_columns": [], "category_columns": []})
    assert disabled["enabled"] is False
