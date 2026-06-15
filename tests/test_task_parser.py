"""Tests for DATA_DESCRIPTION parsing."""

from __future__ import annotations

from pathlib import Path

from src.task_parser import parse_data_description


def test_parse_synthetic_description(tmp_path: Path) -> None:
    path = tmp_path / "DATA_DESCRIPTION.md"
    path.write_text(
        """
# Data
Training file: `train/main.csv`
Validation file: `test/features.csv`
Sample submission file: `sample_submission.csv`
Target column: `target_value`
Row ID column: `row_id`
The submission.csv must have columns `row_id`, `target_value`.
Metric: MAE.
Possible time column: `period_key`
Possible entity column: `site_id`
Possible category column: `segment_type`
""",
        encoding="utf-8",
    )
    parsed = parse_data_description(path)
    assert parsed["train_file"] == "train/main.csv"
    assert parsed["validation_file"] == "test/features.csv"
    assert parsed["sample_submission_file"] == "sample_submission.csv"
    assert parsed["target_column"] == "target_value"
    assert parsed["row_id_column"] == "row_id"
    assert parsed["submission_columns"] == ["row_id", "target_value"]
    assert parsed["metric"] == "MAE"


def test_parse_task_a_local_template() -> None:
    template = Path(__file__).resolve().parents[1] / "templates" / "data_description_task_a_local.md"
    parsed = parse_data_description(template)
    assert parsed["train_file"] == "train/dose_sys_train.csv"
    assert parsed["validation_file"] == "val/covariates.csv"
    assert parsed["sample_submission_file"] == "sample_submission.csv"
    assert parsed["target_column"] == "rate_per_10000_ed_visits"
    assert parsed["row_id_column"] == "row_id"


def test_hidden_target_word_is_not_treated_as_column(tmp_path: Path) -> None:
    path = tmp_path / "DATA_DESCRIPTION.md"
    path.write_text(
        """
# Data
The validation target is hidden.
The sample submission columns are: row_id, period_id, jurisdiction, rate_per_10000_ed_visits.
""",
        encoding="utf-8",
    )

    parsed = parse_data_description(path)

    assert parsed["target_column"] == "rate_per_10000_ed_visits"
    assert parsed["target_column"] != "hidden"
