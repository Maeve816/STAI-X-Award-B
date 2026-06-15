# Model Zoo and Selection

## Overview

Step 7 expands Award B modeling modestly while keeping the pipeline CPU-friendly and dependency-light. The model zoo is priority scheduled so valid baseline predictions are produced first, and optional models run only when data size and time budget allow.

## Modes

- `minimal`: Tier 0 baselines plus Ridge and small ExtraTrees.
- `quick`: Tier 0 and Tier 1 for explicit short local runs.
- `full`: Tier 0, Tier 1, and Tier 2 when time permits. This is the default.

`--quick` maps to `--model-mode quick`.

## Priority Tiers

Tier 0 always runs when possible:

- global mean;
- group mean when grouping columns are available;
- recent history mean when panel history exists;
- latest observed value when panel history exists.

Tier 1 contains fast default models:

- Ridge;
- small ElasticNet;
- small Lasso;
- HuberRegressor when stable;
- small ExtraTrees.

Tier 2 is optional:

- small random forest;
- small gradient boosting;
- small HistGradientBoosting;
- small/medium XGBoost when the optional `xgboost` dependency is installed;
- small k-neighbors for small datasets.

## Time Budget

The `TimeBudget` helper tracks elapsed and remaining time. Tier 2 models are skipped when the optional budget is near exhaustion, leaving time for submission validation and report generation.

## Selection Policy

If safe validation scores are available, the pipeline selects by the primary validation metric. The primary metric is usually MAE; it becomes block MAE only when the description or inferred schema indicates an equal-weighted block/category metric.

When time-aware validation is available, group and random folds are diagnostic only. They are reported but do not override the primary time folds. If validation scores are effectively tied, the pipeline prefers lower-tier and simpler models. If validation is unavailable, it uses a conservative fast-model ensemble when possible, otherwise the strongest baseline.

Every model writes diagnostics including feature set, tier, status, selected validation metric when available, selected flag, and skip/failure reason. Per-fold results are written to `validation_results.csv`.

## Dependency Policy

The model zoo uses scikit-learn only. It does not use neural networks, GPU assumptions, PyTorch, TensorFlow, LightGBM, XGBoost, CatBoost, AutoML frameworks, or external data.

## Fallback

If all learned models fail, the pipeline falls back to global mean, group mean, safe panel-history baseline, or a finite numeric placeholder, and documents the fallback in the report.
