#!/usr/bin/env python3
"""Export the built-in Automation Blueprints for /docs/api/automation-blueprints-index.json."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def build_index() -> list:
    # Importing the cron package starts loading the scheduler and its runtime dependencies.
    catalog = runpy.run_path(str(REPO_ROOT / "cron" / "blueprint_catalog.py"))
    return [catalog["blueprint_catalog_entry"](item) for item in catalog["CATALOG"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "apps/docs/public/api")
    output = parser.parse_args().output_dir / "automation-blueprints-index.json"
    index = build_index()
    if not index:
        raise SystemExit("No automation blueprints to publish")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(index)} blueprints to {output}")
