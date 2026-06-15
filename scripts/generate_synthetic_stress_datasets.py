"""Generate synthetic hidden-dataset stress cases for Award B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.synthetic_data import generate_all_synthetic_datasets, write_plan  # noqa: E402


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    repo_root = WORKSPACE_ROOT.parent
    repo_candidate = repo_root / path
    if repo_candidate.exists() or path.parts[:1] == ("award_b_workspace",):
        return repo_candidate
    return WORKSPACE_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Award B synthetic stress datasets.")
    parser.add_argument("--output-dir", default="award_b_workspace/stress_tests/generated", help="Output directory for generated datasets.")
    parser.add_argument("--plan-path", default="award_b_workspace/stress_tests/configs/synthetic_stress_test_plan.json", help="Path for the generated/updated plan JSON.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    output_dir = _resolve(args.output_dir)
    plan_path = _resolve(args.plan_path)
    paths = generate_all_synthetic_datasets(output_dir, seed=args.seed)
    write_plan(plan_path)

    print(f"Generated {len(paths)} synthetic stress datasets.")
    print(f"Output directory: {output_dir}")
    print(f"Plan path: {plan_path}")
    for path in paths:
        print(f" - {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
