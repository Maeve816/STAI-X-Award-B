from __future__ import annotations

import pytest

from src.metrics import block_mae, infer_metric_from_schema, mae


def test_mae_ignores_nonfinite_pairs():
    assert mae([1.0, 2.0, 3.0], [1.5, float("nan"), 2.0]) == pytest.approx(0.75)


def test_block_mae_averages_blocks_equally():
    y_true = [0.0, 10.0, 0.0, 100.0]
    y_pred = [0.0, 0.0, 0.0, 0.0]
    blocks = ["a", "a", "b", "b"]
    assert mae(y_true, y_pred) == pytest.approx(27.5)
    assert block_mae(y_true, y_pred, blocks) == pytest.approx(27.5)


def test_block_mae_can_differ_from_row_weighted_mae():
    y_true = [0.0, 0.0, 100.0]
    y_pred = [10.0, 10.0, 0.0]
    blocks = ["large", "large", "small"]
    assert mae(y_true, y_pred) == pytest.approx(40.0)
    assert block_mae(y_true, y_pred, blocks) == pytest.approx(55.0)


def test_metric_inference_uses_block_description():
    schema = {"category_columns": ["segment"], "time_column": "period"}
    parsed = {"raw_text_excerpt": "Use block-averaged MAE with equal category contribution."}
    info = infer_metric_from_schema(schema, parsed)
    assert info["metric_name"] == "block_mae"
    assert info["block_column"] == "segment"
