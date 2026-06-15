"""Smoke tests for stress-runner helpers."""

from __future__ import annotations

from src.synthetic_data import plan_records


def test_stress_plan_contains_required_cases() -> None:
    records = plan_records()
    case_ids = {record["case_id"] for record in records}
    assert len(records) >= 11
    assert "case_01_renamed_columns" in case_ids
    assert "case_09_vague_or_misleading_description" in case_ids
    for record in records:
        assert record["expected_row_id"]
        assert record["expected_target"]
        assert record["must_pass"] is True
