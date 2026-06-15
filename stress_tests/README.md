# Award B Synthetic Stress Tests

This directory stores configuration and ignored local outputs for synthetic hidden-dataset stress tests.

Tracked files:

- `configs/synthetic_stress_test_plan.json`
- this README
- `.gitkeep` placeholders

Ignored local artifacts:

- generated synthetic datasets under `generated/`
- per-case pipeline outputs under `outputs/`
- aggregate CSV, JSON, and PDF reports under `reports/`

Run from the repository root with the Award B minimal environment:

```powershell
.\.venvs\award_b_minimal\Scripts\python.exe award_b_workspace\scripts\run_synthetic_stress_tests.py --generate --quick
```

These datasets are fully synthetic and must not be placed in `award_b_workspace/data/`.
