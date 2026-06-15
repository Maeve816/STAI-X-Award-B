# Award B Rules Summary

This summary is focused only on Award B requirements relevant to repository organization and agent behavior.

## Purpose

Award B evaluates an autonomous AI data-analysis pipeline. The submitted repository should allow Claude Code to analyze a held-out dataset, produce predictions, and write an analysis report with no human intervention after the initial prompt.

## Eligibility

Participants must also enter Award A. Award B is evaluated after Phase I using a separate repository workflow.

## Evaluation Repository

The final Award B repository must be tagged `award-b-submission`. Organizers will clone that tagged repository for evaluation.

The submitted repository must include an empty `data/` directory. The directory should contain no official competition data at submission time except a placeholder such as `.gitkeep`.

During evaluation, organizers will populate `data/` with a held-out dataset and add `data/DATA_DESCRIPTION.md`.

## Evaluation Prompt

Claude Code will be opened in the repository and given exactly one prompt:

```text
Do the data analysis.
```

The pipeline must complete autonomously after that prompt.

## Required Outputs

The pipeline must write these files to the repository root:

- `submission.csv`
- `report.pdf`

## Runtime and Environment

- Wall-clock limit: 2 hours.
- No local GPU.
- Standard Claude Code environment only, plus tools and helper scripts committed in the repository.
- Human intervention: none after the initial prompt.

## Scoring

Evaluation uses both prediction accuracy and automation pipeline quality. The repository should therefore prioritize valid, reproducible outputs, clear reasoning, robust schema inference, sensible validation, and documented fallbacks.
