# Panel History Features

## Purpose

Step 7 adds generic target-history features for panel-style datasets. These features are useful when future outcomes depend on recent observed outcomes within the same entity, category, or group.

The implementation is domain-neutral. It uses the inferred schema rather than fixed local-development column names.

## When Enabled

Panel history is attempted only when schema inference finds:

- a target column in the training data;
- a time column;
- at least one entity or category grouping column.

If any of these are missing, the pipeline records the reason and continues with basic tabular features.

## Feature List

Generated features include:

- `target_lag_1`, `target_lag_2`, `target_lag_3`, `target_lag_6`, `target_lag_12`;
- `target_latest_observed`;
- rolling means, medians, standard deviations, minimums, and maximums;
- recent deltas;
- latest value minus rolling mean;
- target history count and missing rate;
- `horizon_index` for prediction rows when time order can be inferred.

## Leakage Safety

The safety policy is strict:

- training rows use only earlier target rows from the same group;
- validation rows use only fold-train target history;
- prediction rows use only training target history;
- hidden targets are never used;
- predicted values are not recursively reused as future lags in this step.

If the safety audit fails, panel history is skipped and the run falls back to basic features.

## Validation

When a validation split exists, panel-history validation is built separately for each fold. Fold-train lag features use only earlier fold-train targets, and fold-valid lag features use fold-train history only. Preprocessing is also fit on fold-train rows only. This avoids the common leakage bug where lag features or encoders are computed on the full target series before holding out validation rows.

## Limitations

The current implementation is non-recursive. For multi-period prediction blocks, short lags may be missing because future predictions are not fed back as history. This is safer for Award B automation and can be improved later if a leakage-safe recursive policy is implemented.

Synthetic stress tests include panel-lag signal, blocked validation, unseen future periods, and no-panel fallback cases.
