"""Run the STAI-X Award B stage 1-3 pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _resolve_cli_path(raw_path: str, workspace_root: Path) -> Path:
    """Resolve paths passed from either repo root or workspace root."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    cwd_candidate = path.resolve()
    if cwd_candidate.exists() or path.parent != Path("."):
        if cwd_candidate.exists() or path.parent.resolve().exists():
            return cwd_candidate
    if path.parts and path.parts[0] == workspace_root.name:
        return (workspace_root.parent / path).resolve()
    return (workspace_root / path).resolve()


def main() -> int:
    workspace_root = Path(__file__).resolve().parents[1]
    if str(workspace_root) not in sys.path:
        sys.path.insert(0, str(workspace_root))
    from src.award_b_agent import run_award_b_analysis

    parser = argparse.ArgumentParser(description="Run the STAI-X Award B analysis pipeline.")
    parser.add_argument("--data-dir", required=True, help="Directory containing evaluation data.")
    parser.add_argument("--output-dir", required=True, help="Directory for scaffold outputs.")
    parser.add_argument("--description", default=None, help="Optional DATA_DESCRIPTION.md path override.")
    parser.add_argument("--quick", action="store_true", help="Use quick mode defaults.")
    parser.add_argument("--model-mode", choices=["minimal", "quick", "full"], default="full", help="Model zoo priority mode.")
    parser.add_argument(
        "--validation-strategy",
        choices=["auto", "time_multi_origin", "time_expanding_window", "time_last_block", "group_holdout", "random_holdout", "none"],
        default="auto",
        help="Validation strategy. Auto prefers time-aware folds when possible.",
    )
    parser.add_argument("--max-validation-folds", type=int, default=5, help="Maximum validation folds to build.")
    parser.add_argument("--holdout-fraction", type=float, default=0.2, help="Fraction of time periods or rows to hold out.")
    parser.add_argument("--disable-diagnostic-folds", action="store_true", help="Skip diagnostic group/random folds when time folds are primary.")
    parser.add_argument("--metric", choices=["auto", "mae", "block_mae"], default="auto", help="Primary validation metric.")
    panel_group = parser.add_mutually_exclusive_group()
    panel_group.add_argument("--enable-panel-history", dest="enable_panel_history", action="store_true", help="Enable leakage-safe panel history features.")
    panel_group.add_argument("--disable-panel-history", dest="enable_panel_history", action="store_false", help="Disable panel history features.")
    parser.set_defaults(enable_panel_history=True)
    parser.add_argument("--time-budget-min", type=float, default=None, help="Optional model-search time budget in minutes.")
    parser.add_argument("--tuning-mode", choices=["on", "off"], default="on", help="Enable optional Optuna tuning after fixed model candidates.")
    parser.add_argument("--tuning-top-k-candidates", type=int, default=5, help="Number of top fixed candidates to tune.")
    parser.add_argument("--tuning-trials", type=int, default=8, help="Optuna trials per tuned candidate.")
    parser.add_argument("--tuning-timeout-sec", type=int, default=60, help="Optuna timeout in seconds per tuned candidate.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--invoke-chatgpt-subagent-test", action="store_true", help="Run simulated local reviewer checklist.")
    args = parser.parse_args()

    data_dir = _resolve_cli_path(args.data_dir, workspace_root)
    output_dir = _resolve_cli_path(args.output_dir, workspace_root)
    description = _resolve_cli_path(args.description, workspace_root) if args.description else data_dir / "DATA_DESCRIPTION.md"

    model_mode = "quick" if args.quick else args.model_mode

    print("STAI-X Award B runner")
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Description path: {description}")
    print(f"Quick mode: {args.quick}")
    print(f"Model mode: {model_mode}")
    print(f"Panel history enabled: {args.enable_panel_history}")
    print(f"Validation strategy: {args.validation_strategy}")
    print(f"Validation metric: {args.metric}")
    print(f"Tuning mode: {args.tuning_mode}")

    try:
        summary = run_award_b_analysis(
            data_dir=data_dir,
            output_dir=output_dir,
            description_path=description if description.exists() else None,
            quick=args.quick,
            random_state=args.random_state,
            invoke_chatgpt_subagent_test=args.invoke_chatgpt_subagent_test,
            model_mode=model_mode,
            enable_panel_history=args.enable_panel_history,
            time_budget_min=args.time_budget_min,
            validation_strategy=args.validation_strategy,
            max_validation_folds=args.max_validation_folds,
            holdout_fraction=args.holdout_fraction,
            disable_diagnostic_folds=args.disable_diagnostic_folds,
            metric=args.metric,
            tuning_mode=args.tuning_mode,
            tuning_top_k_candidates=args.tuning_top_k_candidates,
            tuning_n_trials=args.tuning_trials,
            tuning_timeout_seconds=args.tuning_timeout_sec,
        )
    except Exception as exc:
        print(f"Fatal Award B pipeline error: {exc}", file=sys.stderr)
        return 1

    print("Award B run completed.")
    print(f"Selected model: {summary.get('selected_model')}")
    print(f"Submission: {summary.get('submission_path')}")
    print(f"Report PDF: {summary.get('report_pdf_path')}")
    print(f"Submission valid: {summary.get('submission_validation', {}).get('ok')}")
    if summary.get("reviewer_result"):
        print(f"Reviewer: {summary['reviewer_result'].get('status')} at {summary['reviewer_result'].get('path')}")
    return 0 if summary.get("submission_validation", {}).get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
