"""Smoke tests for Award B scaffold imports."""

from __future__ import annotations

import importlib


MODULES = [
    "src.award_b_agent",
    "src.task_parser",
    "src.data_inspector",
    "src.schema_inference",
    "src.time_resolution",
    "src.validation",
    "src.features",
    "src.models",
    "src.metrics",
    "src.submission",
    "src.reporting",
    "src.reviewer_checklist",
    "src.utils",
    "src.synthetic_data",
]


def test_smoke_imports() -> None:
    for module_name in MODULES:
        importlib.import_module(module_name)
