"""Check generated Award B report quality."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.report_quality import check_report_quality  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Award B report artifacts.")
    parser.add_argument("--pdf", required=True, help="Report PDF path.")
    parser.add_argument("--markdown", help="Report markdown path.")
    parser.add_argument("--context", help="Report context JSON path.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    result = check_report_quality(args.pdf, args.markdown, args.context)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Report quality status: {result['status']}")
        for warning in result.get("warnings", []):
            print(f"Warning: {warning}")
        for error in result.get("errors", []):
            print(f"Error: {error}")

    return 0 if result["status"] in {"pass", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
