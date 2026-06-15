# Award B Workspace Cleanup - 2026-05-20

## Purpose

Clean local Award B run artifacts out of the active workspace while preserving them in a local-only archive.

## Archive Location

Archived artifacts were moved to:

```text
award_b_workspace/archive/2026-05-20_cleanup_step8_outputs/
```

This archive is ignored by git except for `archive/README.md`.

## Moved to Archive

- `award_b_workspace/reports/*` except `.gitkeep`
- `award_b_workspace/stress_tests/generated/*` except `.gitkeep`
- `award_b_workspace/stress_tests/outputs/*` except `.gitkeep`
- `award_b_workspace/stress_tests/reports/*` except `.gitkeep`
- `award_b_workspace/.pytest_cache/`
- `award_b_workspace/.matplotlib_cache/`
- Award B `__pycache__/` directories
- post-validation checker outputs created during this cleanup

## Active Directories After Cleanup

These directories now retain only their placeholders or source/config files:

- `award_b_workspace/reports/`
- `award_b_workspace/stress_tests/generated/`
- `award_b_workspace/stress_tests/outputs/`
- `award_b_workspace/stress_tests/reports/`
- `award_b_workspace/data/`

Validation during this cleanup temporarily regenerated pytest, Matplotlib, and workflow-checker caches/reports. Those were archived under `cache/post_validation/` and `reports/post_cleanup_validation/`.

## Requirements Review

The Award B runtime requirements were reviewed against current imports in `src/`, `scripts/`, and `tests/`.

Current dependency policy:

- Runtime and local validation dependencies live in `award_b_workspace/requirements.txt`.
- The list remains CPU-only and lightweight.
- `pyarrow` is included because the pipeline advertises CSV/Parquet support.
- `pytest` is included because the workspace now has an active test suite and the local Award B environment uses it.
- No PyTorch, TensorFlow, LightGBM, XGBoost, CatBoost, GPU, or AutoML dependency is required.

## Validation Notes

After cleanup, generated outputs are no longer present in active report directories. Re-run validation commands to regenerate local reports when needed:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe -m pytest award_b_workspace\tests
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_official_style_synthetic_demo.py
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
```
