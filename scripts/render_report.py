"""Render an Award B report PDF from markdown or report_context.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.reporting import render_pdf_report, write_markdown_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Render an Award B report PDF.")
    parser.add_argument("--markdown", help="Input markdown path.")
    parser.add_argument("--context", help="Input report_context.json path.")
    parser.add_argument("--pdf", required=True, help="Output PDF path.")
    args = parser.parse_args()

    if not args.markdown and not args.context:
        parser.error("Provide --markdown or --context.")

    try:
        context = None
        markdown_path: Path
        if args.context:
            context_path = Path(args.context)
            context = json.loads(context_path.read_text(encoding="utf-8"))
            markdown_path = Path(args.markdown) if args.markdown else Path(args.pdf).with_suffix(".md")
            write_markdown_report(context, markdown_path)
        else:
            markdown_path = Path(args.markdown)
            if not markdown_path.exists():
                raise FileNotFoundError(f"Markdown file not found: {markdown_path}")
        render_pdf_report(markdown_path, Path(args.pdf), context=context)
    except Exception as exc:
        print(f"Report rendering failed: {exc}")
        return 1

    print(f"Wrote PDF report: {args.pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
