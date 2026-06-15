"""Smoke tests for synthetic stress dataset generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.synthetic_data import generate_synthetic_case, get_synthetic_cases
from src.task_parser import parse_data_description
from src.schema_inference import infer_schema


def _case(case_id: str):
    return next(case for case in get_synthetic_cases() if case.case_id == case_id)


def test_generator_creates_baseline_case(tmp_path: Path) -> None:
    case_dir = generate_synthetic_case(_case("case_00_baseline_task_like_synthetic"), tmp_path, seed=42)
    assert (case_dir / "train" / "target.csv").exists()
    assert (case_dir / "train" / "covariates.csv").exists()
    assert (case_dir / "val" / "covariates.csv").exists()
    assert (case_dir / "sample_submission.csv").exists()
    sample = pd.read_csv(case_dir / "sample_submission.csv")
    assert list(sample.columns)[0] == "row_id"
    assert "rate_per_10000_ed_visits" in sample.columns


def test_generator_creates_renamed_columns_case(tmp_path: Path) -> None:
    case_dir = generate_synthetic_case(_case("case_01_renamed_columns"), tmp_path, seed=42)
    assert (case_dir / "training_outcomes.csv").exists()
    assert (case_dir / "example_submission.csv").exists()
    parsed = parse_data_description(case_dir / "DATA_DESCRIPTION.md")
    assert parsed["target_column"] == "incident_rate"
    assert parsed["row_id_column"] == "case_id"
    schema = infer_schema(case_dir, parsed)
    assert schema["row_id_column"] == "case_id"
    assert schema["target_column"] == "incident_rate"
