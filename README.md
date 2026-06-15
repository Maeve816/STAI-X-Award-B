# STAI-X Award B Autonomous Analysis Pipeline

This workspace contains a CPU-friendly autonomous data-analysis pipeline for STAI-X Award B. The pipeline is built to run on hidden, structurally varied tabular or panel datasets: it reads the supplied data description, infers the schema, builds safe feature sets, evaluates model candidates with fold-aware validation, writes `submission.csv`, and renders a report bundle.

The design goal is robust automated analysis under schema drift, not task-specific hardcoding.

## Official Run

In the final evaluation setting, organizers populate `data/` and provide `data/DATA_DESCRIPTION.md`. If a task includes an external time-order mapping file, we recommend placing it in the same `data/` folder too, for example `period_id_map.json`, a calendar lookup, or another period/date mapping file. The pipeline can use these files to recover the true chronological order when period IDs are encoded or unordered.

The required root outputs are:

```text
submission.csv
report.pdf
```

Run from the Award B workspace root:

```bash
PYTHONPATH=. python3 scripts/run_award_b.py --data-dir data --output-dir .
```

The same command is what the agent should execute after receiving the official prompt:

```text
Do the data analysis.
```

## Quick Start

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Inspect CLI options:

```bash
PYTHONPATH=. python3 scripts/run_award_b.py --help
```

Run a normal local pipeline:

```bash
PYTHONPATH=. python3 scripts/run_award_b.py \
  --data-dir data \
  --output-dir . \
  --model-mode full
```

Run a faster debug pass:

```bash
PYTHONPATH=. python3 scripts/run_award_b.py \
  --data-dir data \
  --output-dir . \
  --quick \
  --tuning-mode off
```

## Current Architecture

The main entry point is [scripts/run_award_b.py](scripts/run_award_b.py). It calls `run_award_b_analysis()` in [src/award_b_agent.py](src/award_b_agent.py), which orchestrates the full workflow:

```text
DATA_DESCRIPTION.md + data files
    -> task parsing
    -> schema inference
    -> validation planning
    -> feature set construction
    -> model registry search
    -> optional Optuna tuning
    -> ensemble candidate generation
    -> validation-aware selection
    -> submission and report writing
```

Core modules:

```text
src/task_parser.py        # extracts useful instructions from DATA_DESCRIPTION.md
src/schema_inference.py   # infers train/prediction/sample files and columns
src/data_inspector.py     # summarizes shapes, dtypes, missingness, feature hints
src/validation.py         # builds time/group/random/no-validation plans
src/features.py           # builds feature set candidates and fold-safe matrices
src/panel_history.py      # leakage-safe target history and cross-category history
src/models.py             # model registry, tuning, ensemble, selection
src/metrics.py            # MAE and block-aware MAE diagnostics
src/submission.py         # writes and validates submission.csv
src/reporting.py          # writes report.md, report.pdf, and context artifacts
```

## Feature System

The current feature layer builds a small set of feature set candidates and lets validation/model selection decide which prediction path wins.

Implemented feature sets:

- `basic`
  - numeric columns with median imputation;
  - categorical columns with one-hot encoding;
  - text length/count features;
  - time-derived numeric features.
- `basic_plus_panel_history`
  - basic features plus leakage-safe target history when panel structure exists;
  - lag, rolling, latest-observed, recent-delta, and related history features;
  - validation folds are rebuilt using fold-train history only.
- `recursive_panel_forecast`
  - panel-history features used period by period;
  - predictions are fed back into the history state for later future periods;
  - cross-category history features are included when available.

Backward-compatible feature builders are retained in [src/features.py](src/features.py), but the pipeline consumes `available_feature_sets` and scores model/feature-set combinations rather than relying on one fixed feature function.

## Validation Design

Validation is built in [src/validation.py](src/validation.py). The default `--validation-strategy auto` chooses the strongest feasible plan from:

- `time_multi_origin`
- `time_expanding_window`
- `time_last_block`
- `group_holdout`
- `random_holdout`
- `none`

For forecasting-style data, validation aligns the holdout horizon to the prediction horizon when possible. When panel-history features are involved, validation matrices are rebuilt fold by fold so validation targets are not used as history.

Metrics:

- default primary metric: `mae`;
- optional forced metric: `--metric mae` or `--metric block_mae`;
- block/category diagnostics are reported when category columns exist or the description suggests equal-block evaluation.

## Model Registry

Model candidates live in [src/models.py](src/models.py). The registry is priority scheduled by mode:

- `minimal`: fallbacks, wave baselines, ridge/extratrees, and small optional boosters when available.
- `quick`: tier 0 and tier 1 candidates.
- `full`: all fixed candidates, optional boosters, tuning, and ensembles.

Important baseline candidates:

- `global_mean`
- `group_mean`
- `recent_history_mean`
- `latest_observed`
- `rolling_mean_w4`
- `rolling_mean`
- `rolling_mean_w6`
- `rolling_mean_w8p5`
- `fourier_lowpass`

`rolling_mean` is kept as the backward-compatible window-6 name. `rolling_mean_w6` is the explicit window-6 alias. `rolling_mean_w8p5` uses a fractional weighted tail window rather than truncating to 8.

Core learned candidates:

- `ridge`
- `centered_ridge`
- `elasticnet_small`
- `lasso_small`
- `huber_regressor`
- `extratrees_small`
- `random_forest_small`
- `gradient_boosting_small`
- `hist_gradient_boosting_small`
- `hist_gradient_absolute`
- `centered_extratrees`
- `category_extratrees`
- `category_hgb`
- `k_neighbors_small`

Optional gradient-boosting libraries:

- `xgboost_small`, `xgboost_medium`
- `lightgbm_small`, `lightgbm_medium`
- `catboost_small`, `catboost_medium`

These models are tagged with `optional_dependency` and are skipped cleanly if the package is unavailable.

## Optuna Tuning

Optuna tuning is integrated as a second candidate-generation layer. It does not overwrite fixed models.

Default CLI behavior:

```text
--tuning-mode on
--tuning-top-k-candidates 5
--tuning-trials 8
--tuning-timeout-sec 60
```

When tuning is on and primary validation folds exist:

1. fixed candidates are scored first;
2. the top fixed learned candidates are selected;
3. each selected candidate gets a small Optuna search;
4. tuned models are added as normal candidates named like `*_tuned__feature_set`;
5. final selection compares fixed models, tuned models, and ensembles together.

Disable tuning for fast debugging:

```bash
--tuning-mode off
```

## Ensemble Design

Ensembles are generated after fixed and tuned candidates are available. They are also ordinary candidates with their own fold scores.

Implemented recipes:

- `inverse_score_weighted_top5__ensemble`
  - chooses the best-scoring candidates;
  - gives lower-validation-error members higher weights.
- `diverse_rank_weighted_blend__ensemble`
  - chooses candidates from different model families where possible;
  - uses rank-based weights to avoid overconcentrating on one family.

Ensemble scoring is fold-safe: the pipeline blends each member's validation-fold predictions and recomputes the metric against the fold targets. The final selector therefore compares ensemble candidates and single-model candidates on the same validation surface.

## Selection Logic

The final selector uses primary validation folds when available. It sorts candidates by:

1. selected metric mean;
2. model tier;
3. feature count;
4. priority.

If validation is unavailable, conservative fallbacks are used. The pipeline always tries to produce a finite prediction vector of the same length as the sample submission.

## CLI Reference

Common options:

```text
--data-dir                    Directory containing evaluation data.
--output-dir                  Directory for outputs.
--description                 Optional DATA_DESCRIPTION.md override.
--quick                       Use quick mode defaults.
--model-mode                  minimal | quick | full.
--validation-strategy         auto | time_multi_origin | time_expanding_window |
                              time_last_block | group_holdout | random_holdout | none.
--max-validation-folds        Maximum validation folds to build.
--holdout-fraction            Holdout fraction for row/group/time validation.
--disable-diagnostic-folds    Skip diagnostic folds when time folds are primary.
--metric                      auto | mae | block_mae.
--enable-panel-history        Enable safe panel history features.
--disable-panel-history       Disable panel history features.
--time-budget-min             Optional model-search time budget.
--tuning-mode                 on | off.
--tuning-top-k-candidates     Number of fixed candidates to tune.
--tuning-trials               Optuna trials per tuned candidate.
--tuning-timeout-sec          Optuna timeout per tuned candidate.
--random-state                Random seed.
```

## Outputs

Official root outputs:

```text
submission.csv
report.pdf
```

## Testing

Run the full test suite:

```bash
PYTHONPATH=. python3 -m pytest
```

Current focused coverage includes:

- schema inference under renamed columns and alternate file layouts;
- validation strategy selection;
- fold-safe panel-history feature construction;
- recursive panel forecasting;
- model registry, optional dependency skipping, Optuna tuned candidates, rolling baselines, and ensemble candidates;
- report generation smoke tests;
- synthetic stress runner smoke tests.

## Repository Structure

```text
CLAUDE.md                 # official agent instructions
README.md                 # this architecture and usage guide
requirements.txt          # CPU-friendly dependencies plus optional GBM libraries
pyproject.toml            # pytest configuration and project metadata
data/                     # populated by organizers or local tests
scripts/                  # CLI entry points and checks
src/                      # pipeline implementation
tests/                    # pytest suite
docs/                     # design notes and stage summaries
agent_instructions/       # stage-specific agent instructions
config/                   # workflow manifest
templates/                # report and notebook templates
stress_tests/             # synthetic hidden-dataset stress framework
```

## Data Policy

- Do not commit official evaluation data.
- Do not copy hidden labels into `data/`.
- Do not add task-specific constants or column-name hardcoding.
- Do not rely on external data.
- Generated root outputs such as `submission.csv`, `report.pdf`, and `report.md` are local artifacts and should not be treated as source.

## Design Principles

- Prefer valid outputs and robust fallbacks over fragile score chasing.
- Keep target-history features fold-safe.
- Treat feature sets, tuned models, and ensembles as comparable validation-scored candidates.
- Keep model search CPU-friendly and time-budget aware.
- Preserve backward-compatible names where downstream diagnostics or tests may depend on them.

## Known Tradeoffs

- The pipeline is deliberately conservative compared with heavy AutoML.
- Optional boosters can increase runtime when installed and enabled.
- Optuna tuning is shallow by default: useful for quick improvements, not exhaustive search.
- Recursive panel forecasting is available only when the inferred schema supports panel history safely.
- Report formatting is functional and structured, but intentionally lightweight.

## Final Submission Checklist

- `data/` contains only files provided for the current run.
- `CLAUDE.md`, `README.md`, `requirements.txt`, `scripts/`, `src/`, and `tests/` are present.
- No official data or generated evaluation outputs are committed.
- `PYTHONPATH=. python3 -m pytest` passes.
- `PYTHONPATH=. python3 scripts/run_award_b.py --data-dir data --output-dir .` writes a valid `submission.csv` and `report.pdf`.
- The final repository is tagged as required by the competition instructions.
