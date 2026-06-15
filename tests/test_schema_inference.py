"""Tests for generic schema inference."""

from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from src.schema_inference import infer_schema


def test_schema_inference_synthetic_renamed_panel(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "future").mkdir()
    pd.DataFrame(
        {
            "sample_id": [1, 2, 3, 4],
            "period_key": [1, 1, 2, 2],
            "site_id": ["a", "b", "a", "b"],
            "segment_type": ["x", "x", "y", "y"],
            "score_value": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(data_dir / "train" / "targets.csv", index=False)
    pd.DataFrame(
        {
            "sample_id": [5, 6],
            "period_key": [3, 3],
            "site_id": ["a", "b"],
            "segment_type": ["x", "y"],
            "numeric_feature": [10.0, 11.0],
        }
    ).to_csv(data_dir / "future" / "features.csv", index=False)
    pd.DataFrame({"sample_id": [5, 6], "score_value": [0.0, 0.0]}).to_csv(data_dir / "sample_submission.csv", index=False)
    parsed = {
        "train_file": "train/targets.csv",
        "validation_file": "future/features.csv",
        "sample_submission_file": "sample_submission.csv",
        "target_column": "score_value",
        "row_id_column": "sample_id",
        "time_column_hints": ["period_key"],
        "entity_column_hints": ["site_id"],
        "category_column_hints": ["segment_type"],
    }
    schema = infer_schema(data_dir, parsed)
    assert schema["row_id_column"] == "sample_id"
    assert schema["target_column"] == "score_value"
    assert schema["time_column"] == "period_key"
    assert "site_id" in schema["entity_columns"]
    assert "segment_type" in schema["category_columns"]
    assert schema["sample_submission_path"] == "sample_submission.csv"


def test_schema_inference_ignores_nonexistent_parsed_target(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "val").mkdir()
    pd.DataFrame(
        {
            "period_id": ["p1", "p2"],
            "jurisdiction": ["AA", "AA"],
            "rate_per_10000_ed_visits": [1.0, 2.0],
        }
    ).to_csv(data_dir / "train" / "dose_sys_train.csv", index=False)
    pd.DataFrame(
        {
            "period_id": ["p3"],
            "jurisdiction": ["AA"],
            "feature": [3.0],
        }
    ).to_csv(data_dir / "val" / "covariates.csv", index=False)
    pd.DataFrame(
        {
            "row_id": [1],
            "period_id": ["p3"],
            "jurisdiction": ["AA"],
            "rate_per_10000_ed_visits": [0.0],
        }
    ).to_csv(data_dir / "sample_submission.csv", index=False)

    schema = infer_schema(
        data_dir,
        {
            "sample_submission_file": "sample_submission.csv",
            "train_file": "train/dose_sys_train.csv",
            "validation_file": "val/covariates.csv",
            "target_column": "hidden",
            "row_id_column": "row_id",
        },
    )

    assert schema["target_column"] == "rate_per_10000_ed_visits"


def test_schema_inference_canonicalizes_hint_case(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "val").mkdir()
    pd.DataFrame(
        {
            "period_id": ["p1", "p2"],
            "jurisdiction": ["AA", "BB"],
            "segment_type": ["x", "y"],
            "score_value": [1.0, 2.0],
        }
    ).to_csv(data_dir / "train" / "targets.csv", index=False)
    pd.DataFrame(
        {
            "period_id": ["p3"],
            "jurisdiction": ["AA"],
            "segment_type": ["x"],
            "feature": [3.0],
        }
    ).to_csv(data_dir / "val" / "features.csv", index=False)
    pd.DataFrame(
        {
            "row_id": [1],
            "period_id": ["p3"],
            "jurisdiction": ["AA"],
            "segment_type": ["x"],
            "score_value": [0.0],
        }
    ).to_csv(data_dir / "sample_submission.csv", index=False)

    schema = infer_schema(
        data_dir,
        {
            "sample_submission_file": "sample_submission.csv",
            "train_file": "train/targets.csv",
            "validation_file": "val/features.csv",
            "target_column": "score_value",
            "row_id_column": "row_id",
            "time_column_hints": ["PERIOD_ID"],
            "entity_column_hints": ["JURISDICTION"],
            "category_column_hints": ["SEGMENT_TYPE"],
        },
    )

    assert schema["time_column"] == "period_id"
    assert "jurisdiction" in schema["entity_columns"]
    assert "segment_type" in schema["category_columns"]


def test_schema_inference_detects_period_id_map_json(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "train").mkdir(parents=True)
    (data_dir / "val").mkdir()
    pd.DataFrame(
        {
            "period_id": ["z9", "a1", "m5"],
            "jurisdiction": ["AA", "AA", "AA"],
            "score_value": [1.0, 2.0, 3.0],
        }
    ).to_csv(data_dir / "train" / "targets.csv", index=False)
    pd.DataFrame({"period_id": ["q7"], "jurisdiction": ["AA"], "feature": [1.0]}).to_csv(data_dir / "val" / "features.csv", index=False)
    pd.DataFrame({"row_id": [1], "period_id": ["q7"], "jurisdiction": ["AA"], "score_value": [0.0]}).to_csv(data_dir / "sample_submission.csv", index=False)
    with (data_dir / "period_id_map.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "2020-01-31": "z9",
                "2020-02-29": "a1",
                "2020-03-31": "m5",
                "2020-04-30": "q7",
            },
            handle,
        )

    schema = infer_schema(
        data_dir,
        {
            "sample_submission_file": "sample_submission.csv",
            "train_file": "train/targets.csv",
            "validation_file": "val/features.csv",
            "target_column": "score_value",
            "row_id_column": "row_id",
            "time_column_hints": ["period_id"],
            "entity_column_hints": ["jurisdiction"],
        },
    )

    resolution = schema["time_resolution"]
    assert resolution["source"] == "mapping_file"
    assert resolution["mapping_file"] == "period_id_map.json"
    assert resolution["order_map"]["z9"] < resolution["order_map"]["a1"] < resolution["order_map"]["m5"] < resolution["order_map"]["q7"]
    assert resolution["date_map"]["z9"] == "2020-01-31"
