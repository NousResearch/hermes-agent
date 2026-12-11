#!/usr/bin/env python3
"""Fork check: CodeQL scope may grow, never shrink.

Lesson learned (hermes-4gent): tests and evals stay scanned; never narrow
paths or drop languages to get a green run. This script compares the
``languages`` matrix and ``paths-ignore`` lists in
``.github/workflows/codeql.yml`` against the committed baseline in
``.github/scripts/codeql-scope-baseline.json`` and fails when scope shrinks:

- a baseline language missing from the matrix, or
- a ``paths-ignore`` entry that is not in the baseline (newly excluded paths).

Expanding scope (adding languages, removing paths-ignore entries) passes.
Update the baseline deliberately in the same commit when a scope change is
intended and reviewed.

Exit 0 on pass, 1 on violations or a missing baseline/workflow.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "codeql.yml"
BASELINE = ROOT / ".github" / "scripts" / "codeql-scope-baseline.json"

LANGUAGE_RE = re.compile(r"^\s*-\s*language:\s*(\S+)\s*$")


def current_scope(workflow: Path) -> tuple[set[str], set[str]]:
    languages: set[str] = set()
    paths_ignore: set[str] = set()
    in_paths_ignore = False
    ignore_indent = 0
    for line in workflow.read_text(encoding="utf-8").splitlines():
        match = LANGUAGE_RE.match(line)
        if match:
            languages.add(match.group(1))
        stripped = line.strip()
        if stripped.startswith("paths-ignore:"):
            in_paths_ignore = True
            ignore_indent = len(line) - len(line.lstrip())
            continue
        if in_paths_ignore:
            if stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            if stripped.startswith("-") and indent > ignore_indent:
                paths_ignore.add(stripped[1:].strip().strip("'\""))
                continue
            if stripped:
                in_paths_ignore = False
    return languages, paths_ignore


def main() -> int:
    if not WORKFLOW.is_file():
        print(f"ci_codeql_scope: {WORKFLOW} missing")
        return 1
    if not BASELINE.is_file():
        print(f"ci_codeql_scope: baseline {BASELINE} missing; create it deliberately")
        return 1
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    base_languages = set(baseline.get("languages", []))
    base_ignores = set(baseline.get("paths-ignore", []))
    languages, paths_ignore = current_scope(WORKFLOW)
    problems = []
    dropped = sorted(base_languages - languages)
    if dropped:
        problems.append(f"languages dropped from the CodeQL matrix: {', '.join(dropped)}")
    added_ignores = sorted(paths_ignore - base_ignores)
    if added_ignores:
        problems.append(
            "new paths-ignore entries reduce scanned scope: " + ", ".join(added_ignores)
        )
    if problems:
        for problem in problems:
            print(f"ci_codeql_scope: {problem}")
        return 1
    print(
        f"ci_codeql_scope: ok ({len(languages)} languages, "
        f"{len(paths_ignore)} paths-ignore entries, none shrinking)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
