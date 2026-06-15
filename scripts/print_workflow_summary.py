"""Print a compact summary of the Award B workflow manifest."""

from __future__ import annotations

import json
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "config" / "workflow_manifest.json"


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"Workflow version: {manifest.get('workflow_version')}")
    print("Required official outputs: " + ", ".join(manifest.get("official_required_outputs") or []))
    print(f"Default command: {manifest.get('default_command')}")
    print("")
    print("Stages:")
    for stage in manifest.get("stages", []):
        print(f"- {stage.get('id')}: {stage.get('name')} [{stage.get('status')}]")
        print(f"  instruction: {stage.get('instruction')}")
        print(f"  primary_code: {', '.join(stage.get('primary_code') or [])}")
        print(f"  outputs: {', '.join(stage.get('outputs') or [])}")
        print(f"  fallback: {stage.get('fallback')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
