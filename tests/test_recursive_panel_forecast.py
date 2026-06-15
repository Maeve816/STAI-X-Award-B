from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import build_recursive_panel_forecast_features, recursive_predict_estimator
from src.panel_history import build_training_cross_category_features
from src.models import train_model_zoo
from src.validation import build_validation_plan


def _schema():
    return {
        "time_column": "period",
        "target_column": "y",
        "row_id_column": "row_id",
        "entity_columns": ["entity"],
        "category_columns": ["category"],
        "feature_columns": ["period", "entity", "category", "x"],
        "numeric_feature_columns": ["period", "x"],
        "categorical_feature_columns": ["entity", "category"],
        "text_columns": [],
        "path_columns": [],
    }


def _train_df(periods: int = 14) -> pd.DataFrame:
    rows = []
    for period in range(periods):
        for entity in ["a", "b"]:
            rows.append(
                {
                    "row_id": f"{period}_{entity}",
                    "period": period,
                    "entity": entity,
                    "category": "x",
                    "x": float(period),
                    "y": float(period + (10 if entity == "a" else 20)),
                }
            )
    return pd.DataFrame(rows)


class LatestPlusOne:
    def __init__(self, latest_idx: int):
        self.latest_idx = latest_idx

    def predict(self, X):
        return np.asarray(X)[:, self.latest_idx] + 1.0


def test_recursive_prediction_feeds_prior_period_predictions():
    train = pd.DataFrame(
        {
            "row_id": ["r0", "r1"],
            "period": [0, 1],
            "entity": ["a", "a"],
            "category": ["x", "x"],
            "x": [0.0, 1.0],
            "y": [10.0, 11.0],
        }
    )
    pred = pd.DataFrame(
        {
            "row_id": ["r2", "r3"],
            "period": [2, 3],
            "entity": ["a", "a"],
            "category": ["x", "x"],
            "x": [1.0, 2.0],
        }
    )
    feature_set = build_recursive_panel_forecast_features(train, pred, _schema())
    latest_idx = next(i for i, name in enumerate(feature_set["feature_names"]) if name == "target_latest_observed")
    pred_values, diag = recursive_predict_estimator(
        LatestPlusOne(latest_idx),
        feature_set["recursive_train_df"],
        feature_set["recursive_pred_df"],
        _schema(),
        feature_set["recursive_feature_state"],
    )
    assert pred_values.tolist() == [12.0, 13.0]
    assert diag["validation_target_used"] is False
    assert diag["period_count"] == 2


def test_recursive_prediction_feeds_cross_category_predictions():
    train = pd.DataFrame(
        {
            "row_id": ["r0", "r1", "r2", "r3"],
            "period": [0, 0, 1, 1],
            "entity": ["a", "a", "a", "a"],
            "category": ["x", "y", "x", "y"],
            "x": [0.0, 0.0, 1.0, 1.0],
            "y": [10.0, 100.0, 11.0, 101.0],
        }
    )
    pred = pd.DataFrame(
        {
            "row_id": ["r4", "r5", "r6", "r7"],
            "period": [2, 2, 3, 3],
            "entity": ["a", "a", "a", "a"],
            "category": ["x", "y", "x", "y"],
            "x": [2.0, 2.0, 3.0, 3.0],
        }
    )
    feature_set = build_recursive_panel_forecast_features(train, pred, _schema())
    x_cross_idx = next(i for i, name in enumerate(feature_set["feature_names"]) if name == "cc_x_lag_1")
    y_cross_idx = next(i for i, name in enumerate(feature_set["feature_names"]) if name == "cc_y_lag_1")

    class CrossEcho:
        def predict(self, X):
            X = np.asarray(X)
            return X[:, x_cross_idx] + X[:, y_cross_idx]

    pred_values, diag = recursive_predict_estimator(
        CrossEcho(),
        feature_set["recursive_train_df"],
        feature_set["recursive_pred_df"],
        _schema(),
        feature_set["recursive_feature_state"],
    )
    assert pred_values.tolist() == [112.0, 112.0, 224.0, 224.0]
    assert diag["validation_target_used"] is False
    assert diag["period_count"] == 2
    assert all(item["cross_category_feature_count"] > 0 for item in diag["periods"])


def test_training_cross_category_features_do_not_use_same_period_targets():
    train = pd.DataFrame(
        {
            "row_id": ["r0", "r1", "r2", "r3"],
            "period": [0, 0, 1, 1],
            "entity": ["a", "a", "a", "a"],
            "category": ["x", "y", "x", "y"],
            "x": [0.0, 0.0, 1.0, 1.0],
            "y": [10.0, 100.0, 11.0, 101.0],
        }
    )
    features, diag = build_training_cross_category_features(train, _schema())
    assert diag["validation_target_used"] is False
    period_one = train["period"].eq(1)
    assert features.loc[period_one, "cc_x_lag_1"].tolist() == [10.0, 10.0]
    assert features.loc[period_one, "cc_y_lag_1"].tolist() == [100.0, 100.0]


def test_model_zoo_scores_recursive_panel_feature_set():
    df = _train_df(14)
    pred = pd.DataFrame(
        {
            "row_id": ["p_a", "p_b"],
            "period": [14, 14],
            "entity": ["a", "b"],
            "category": ["x", "x"],
            "x": [14.0, 14.0],
        }
    )
    plan = build_validation_plan(df, _schema(), max_folds=2, min_train_periods=6, include_diagnostic_folds=False)
    feature_set = build_recursive_panel_forecast_features(df, pred, _schema(), fold_info=plan)
    result = train_model_zoo([feature_set], plan, _schema(), mode="minimal", random_state=0, tuning_mode="off")
    keys = result["predictions"].keys()
    assert any(key.endswith("__recursive_panel_forecast") for key in keys)
    assert result["validation_results_summary"]["n_primary_folds"] == len(plan["primary_fold_ids"])
