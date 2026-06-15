from __future__ import annotations

import pandas as pd

from src.validation import build_validation_plan, detect_validation_capability, infer_prediction_horizon_periods


def _schema(time_col="period", entity_cols=None, category_cols=None):
    return {
        "time_column": time_col,
        "target_column": "y",
        "row_id_column": "row_id",
        "entity_columns": entity_cols or [],
        "category_columns": category_cols or [],
    }


def _panel(periods: int = 20) -> pd.DataFrame:
    rows = []
    for period in range(periods):
        for entity in ["a", "b", "c"]:
            rows.append({"row_id": f"{period}_{entity}", "period": period, "entity": entity, "y": float(period)})
    return pd.DataFrame(rows)


def test_many_periods_use_time_multi_origin():
    df = _panel(18)
    plan = build_validation_plan(df, _schema(entity_cols=["entity"]), max_folds=3)
    assert detect_validation_capability(df, _schema(entity_cols=["entity"]))["recommended_primary"] == "time_multi_origin"
    assert plan["strategy"] == "time_multi_origin"
    assert len(plan["primary_fold_ids"]) >= 2


def test_time_multi_origin_can_align_to_prediction_horizon():
    df = _panel(30)
    plan = build_validation_plan(
        df,
        _schema(entity_cols=["entity"]),
        max_folds=5,
        min_train_periods=6,
        validation_horizon_periods=4,
        include_diagnostic_folds=False,
    )
    assert plan["strategy"] == "time_multi_origin"
    assert len(plan["primary_fold_ids"]) == 5
    assert plan["validation_horizon_periods"] == 4
    assert all(len(fold["valid_periods"]) == 4 for fold in plan["folds"])


def test_prediction_horizon_infers_unique_prediction_periods():
    pred = pd.DataFrame({"period": ["p3", "p1", "p2", "p1"], "row_id": ["a", "b", "c", "d"]})
    schema = _schema(entity_cols=["entity"])
    schema["time_resolution"] = {
        "source": "mapping_file",
        "order_map": {"p1": 1.0, "p2": 2.0, "p3": 3.0},
        "confidence": 1.0,
    }
    assert infer_prediction_horizon_periods(pred, schema) == 3


def test_few_periods_use_time_last_block():
    df = _panel(7)
    plan = build_validation_plan(df, _schema(entity_cols=["entity"]))
    assert plan["strategy"] == "time_last_block"
    assert len(plan["primary_fold_ids"]) == 1


def test_time_folds_use_schema_time_mapping():
    df = pd.DataFrame(
        {
            "row_id": [f"r{i}" for i in range(5)],
            "period": ["z9", "a1", "m5", "b2", "q7"],
            "entity": ["a"] * 5,
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    schema = _schema(entity_cols=["entity"])
    schema["time_resolution"] = {
        "source": "mapping_file",
        "order_map": {"z9": 1.0, "a1": 2.0, "m5": 3.0, "b2": 4.0, "q7": 5.0},
        "confidence": 1.0,
    }
    plan = build_validation_plan(df, schema, holdout_fraction=0.2, min_train_periods=3, include_diagnostic_folds=False)
    assert plan["strategy"] == "time_last_block"
    assert plan["holdout_periods"] == ["q7"]
    assert plan["time_resolution"]["source"] == "mapping_file"


def test_no_time_with_groups_uses_group_holdout():
    df = pd.DataFrame(
        {
            "row_id": [f"r{i}" for i in range(80)],
            "entity": [f"g{i % 8}" for i in range(80)],
            "x": range(80),
            "y": [float(i % 5) for i in range(80)],
        }
    )
    plan = build_validation_plan(df, _schema(time_col=None, entity_cols=["entity"]), max_folds=2)
    assert plan["strategy"] == "group_holdout"
    assert plan["primary_fold_ids"]


def test_plain_tabular_uses_random_holdout():
    df = pd.DataFrame({"row_id": [f"r{i}" for i in range(80)], "x": range(80), "y": [float(i) for i in range(80)]})
    plan = build_validation_plan(df, _schema(time_col=None), max_folds=2)
    assert plan["strategy"] == "random_holdout"
    assert plan["primary_fold_ids"] == ["random_holdout_0"]
