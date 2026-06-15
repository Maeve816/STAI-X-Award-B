"""Print the Award B notebook first-cell markdown template."""

from __future__ import annotations

from pathlib import Path


def main() -> int:
    template_path = Path(__file__).resolve().parents[1] / "templates" / "award_b_first_notebook_cell.md"
    print(template_path.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
