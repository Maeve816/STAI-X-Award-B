# Stage 07 — Modeling and Selection

## Purpose

Train a small CPU-friendly model zoo and select a robust final prediction.

## Inputs

- One or more feature sets.
- Target vector.
- Inferred entity/category columns for group baselines.
- Validation plan and optional validation feature matrices.
- Optional time budget.

## Outputs

- Model diagnostics.
- Model selection metadata.
- Selected model name.
- Selected feature set.
- Selected prediction vector.

## Main Code

- `src/models.py`

## Required Behavior

- Always attempt a global mean baseline when finite targets exist.
- Use group mean when inferred entity/category columns are available on both train and prediction data.
- Use explicit priority tiers.
- Tier 0 always includes global mean, group mean when possible, and panel-history baselines when panel history exists.
- Tier 1 includes fast default sklearn models such as Ridge, small regularized linear models, Huber when stable, and small ExtraTrees.
- Tier 2 includes modest optional CPU models such as small random forest, small gradient boosting, HistGradientBoosting, and k-neighbors only when data size and time allow.
- Run models in priority order and continue if one model fails.
- Select by validation MAE when safe validation scores are available.
- Select by `block_mae` only when the description or schema inference marks it as the primary metric.
- Use only primary validation folds for selection; diagnostic group/random folds must not override time-primary folds.
- Record per-fold and aggregate validation results.
- If validation scores are within the configured tolerance, prefer lower-tier/simpler models.
- If validation scores are unavailable, use a conservative fast-model ensemble or fallback baseline.

## Forbidden Behavior

- Do not add neural networks.
- Do not add heavy gradient-boosting libraries by default.
- Do not add external AutoML frameworks.
- Do not run large grid searches.
- Do not require GPU.

## Success Criteria

- A finite prediction vector of the sample submission length is produced.
- Diagnostics explain which models ran, failed, or were skipped.
- `model_diagnostics.csv` includes tier, feature set, status, selected metric when available, and selection flag.
- `validation_results.csv` and `validation_results_summary.json` explain the primary validation decision.
- `model_selection.json` records selected model, selected feature set, model mode, and validation strategy.

## Fallback

If model training fails, use global mean, group mean, or panel-history baseline when available. If no finite target values exist, use a conservative numeric fallback and report the failure.

## Update Notes

When modifying this stage, also update:

- `config/workflow_manifest.json` if artifacts or modules change.
- relevant tests/checkers.
- report context if the output shown in `report.pdf` changes.
