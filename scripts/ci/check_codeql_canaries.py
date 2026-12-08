#!/usr/bin/env python3
"""Check a CodeQL scan against the detection canaries in ``.github/codeql/canaries``.

Each canary case carries one marker: ``EXPECT ALERT`` (some query must report it) or
``EXPECT CLEAN`` (no query may). A case owns the lines from its marker to the next marker in
the same file. This script reads the SARIF a canary scan wrote and fails when a case gives
the wrong result, so a query, model or exclusion that stopped working is noticed by the scan
that broke it, not by whoever next relies on it.

    python scripts/ci/check_codeql_canaries.py --language python  <sarif file or directory>
    python scripts/ci/check_codeql_canaries.py --language rust --variant=-windows <sarif>

Marker options, in parentheses and separated by ``;`` (``.github/codeql/canaries/README.md``):
a query id, ``sink: <path>`` when the result is reported in another file, and ``only: <name>``
when the case is expected only in the scan variant of that name.

Exit codes: 0 = every case as expected, 1 = a case is wrong, 2 = nothing to check (no cases
for the language, or no SARIF): the check never passes by having checked nothing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CANARY_DIR = ".github/codeql/canaries"
# The Actions canary is copied here for the scan: CodeQL reads workflows from nowhere else.
WORKFLOW_DIR = ".github/workflows"

# A marker ends in ":" or "." (or the line), which keeps prose such as "``EXPECT ALERT``
# functions must be flagged" from counting as one.
_MARKER = re.compile(r"(?<![`\w])EXPECT (ALERT|CLEAN)(?: \(([^)]*)\))?(?=[:.]|\s*(?:\"\"\")?\s*$)")  # NOSONAR -- marker grammar is deliberate; inputs are repo-local canary files
_QUERY_ID = re.compile(r"^[a-z]+/[\w./-]+$")


@dataclass
class Case:
    path: str
    line: int
    end: int
    expect_alert: bool
    query: str | None = None
    sink: str | None = None
    only: str | None = None
    hits: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.path}:{self.line}"


def parse_cases(path: Path, shown_as: str) -> list[Case]:
    cases: list[Case] = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for number, text in enumerate(lines, start=1):
        match = _MARKER.search(text)
        if not match:
            continue
        case = Case(shown_as, number, len(lines), match.group(1) == "ALERT")
        for option in filter(None, (part.strip() for part in (match.group(2) or "").split(";"))):
            if option.startswith("sink:"):
                case.sink = option[5:].strip()
            elif option.startswith("only:"):
                case.only = option[5:].strip().lower()
            elif _QUERY_ID.match(option):
                case.query = option
            else:
                raise ValueError(f"{shown_as}:{number}: unknown marker option {option!r}")
        if cases:
            cases[-1].end = number - 1
        cases.append(case)
    return cases


def load_cases(root: Path, language: str) -> list[Case]:
    directory = root / CANARY_DIR / language
    cases: list[Case] = []
    if not directory.is_dir():
        return cases
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        if path.suffix in {".md", ".toml", ".lock"}:
            continue
        cases.extend(parse_cases(path, path.relative_to(root).as_posix()))
    return cases


def _location(node: dict) -> tuple[str, int]:
    physical = node.get("physicalLocation", {})
    return (physical.get("artifactLocation", {}).get("uri", ""),
            physical.get("region", {}).get("startLine", 1))


def load_results(sarif: Path) -> list[dict]:
    files = sorted(sarif.rglob("*.sarif")) if sarif.is_dir() else [sarif]
    results: list[dict] = []
    for file in files:
        for run in json.loads(file.read_text(encoding="utf-8-sig")).get("runs", []):
            results.extend(run.get("results", []))
    if not files:
        raise FileNotFoundError(f"no .sarif file under {sarif}")
    return results


def _canonical(uri: str, language: str) -> str:
    """Map the copied Actions canary back to the file it was copied from."""
    if language == "actions" and uri.startswith(WORKFLOW_DIR + "/"):
        name = uri[len(WORKFLOW_DIR) + 1:]
        if (REPO / CANARY_DIR / language / name).is_file():
            return f"{CANARY_DIR}/{language}/{name}"
    return uri


def _path_locations(result: dict) -> list[tuple[str, int]]:
    found = [_location(item) for item in result.get("relatedLocations", [])]
    for flow in result.get("codeFlows", []):
        for thread in flow.get("threadFlows", []):
            found.extend(_location(step.get("location", {})) for step in thread.get("locations", []))
    return found


def assign(cases: list[Case], results: list[dict], language: str) -> None:
    for result in results:
        rule = result.get("ruleId", "?")
        locations = result.get("locations") or [{}]
        uri, line = _location(locations[0])
        uri = _canonical(uri, language)
        for case in cases:
            if case.sink:
                # Reported elsewhere: count it when its path passes through this case.
                if uri == case.sink and any(
                    _canonical(u, language) == case.path and case.line <= n <= case.end
                    for u, n in _path_locations(result)
                ):
                    case.hits.append(rule)
            elif uri == case.path and case.line <= line <= case.end:
                case.hits.append(rule)


def judge(cases: list[Case], variant: str) -> list[str]:
    wrong: list[str] = []
    for case in cases:
        expected = case.expect_alert and (case.only is None or case.only == variant)
        if not expected:
            if case.hits:
                wrong.append(f"{case.label}: expected clean, reported by {', '.join(sorted(set(case.hits)))}")
        elif case.query:
            if case.query not in case.hits:
                seen = f" (reported by {', '.join(sorted(set(case.hits)))})" if case.hits else ""
                wrong.append(f"{case.label}: expected {case.query}, not reported{seen}")
        elif not case.hits:
            wrong.append(f"{case.label}: expected an alert, none reported")
    return wrong


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sarif", type=Path, help="SARIF file, or a directory holding them")
    parser.add_argument("--language", required=True, help="CodeQL language, as in the workflow matrix")
    parser.add_argument("--variant", default="", help="scan variant, e.g. --variant=-windows; matches `only:`")
    parser.add_argument("--root", type=Path, default=REPO, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.root, args.language)
        results = load_results(args.sarif)
    except (OSError, ValueError) as exc:
        print(f"::error::CodeQL canaries: {exc}")
        return 2
    if not cases:
        print(f"::error::CodeQL canaries: no cases under {CANARY_DIR}/{args.language}")
        return 2

    assign(cases, results, args.language)
    wrong = judge(cases, args.variant.strip("-").lower())
    expected_alerts = sum(1 for case in cases if case.expect_alert)
    print(f"CodeQL canaries ({args.language}{args.variant}): {len(cases)} cases, "
          f"{expected_alerts} expect an alert, {len(wrong)} wrong")
    for line in wrong:
        print(f"::error::CodeQL canary {line}")
    if wrong:
        print("A query, model, suite or path exclusion no longer behaves as the canaries describe. "
              f"See {CANARY_DIR}/README.md.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
