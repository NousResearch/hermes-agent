#!/usr/bin/env python3
"""Python quality report: standing debt, or the new findings of a diff. Never changes the checkout.

    python3 scripts/quality_ratchet.py --json              # every finding in the tree; exit 0
    python3 scripts/quality_ratchet.py --base SHA --json   # new findings only; exit 1 on a new error

``--json`` prints one object and nothing else on stdout::

    {"files": 1234, "findings": [{"file", "line", "rule", "severity", "remediation", ...}]}

``severity`` is ``error`` (a new one fails) or ``warning`` (advisory). ``remediation`` is
``mechanical`` when a tool may set ``line`` to the finding's ``replacement`` unattended, else ``review``.
Exit 2 means the scan itself failed and there is no report. ``--base`` compares from the merge-base of that
revision and HEAD, so a branch behind main is judged on its own changes; in CI the merge commit's first
parent is that base. A diff scan caches what it measured of the base under the git directory.

Rules, scopes and waivers are the code-health ratchet's (``scripts/code_health/config.py``), and CI
already enforces them on pull requests through ``scripts/check --only health``.
"""

from __future__ import annotations

import sys

if sys.version_info < (3, 11):  # noqa: UP036 -- else an older python3 on PATH exits 1, "new errors"
    print("scripts/quality_ratchet.py needs Python 3.11+", file=sys.stderr)
    raise SystemExit(2)

import argparse
import json
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.dont_write_bytecode = True  # read-only; the scan's worker processes run this file too


def _summary(report: dict) -> str:
    counts = Counter((f["severity"], f["rule"], f["remediation"]) for f in report["findings"])
    rows = [f"{severity:<8} {rule:<19} {count:>6}  {remediation}"
            for (severity, rule, remediation), count in sorted(counts.items())]
    return "\n".join([*rows, f"{len(report['findings'])} findings, {report['files']} Python files in scope"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", metavar="SHA", help="report only what the working tree adds since it forked from this revision")
    parser.add_argument("--json", action="store_true", help="print the JSON report (default: counts per rule)")
    args = parser.parse_args(argv)
    try:
        from scripts.code_health.quality import diff_scan, full_scan

        report = full_scan(REPO) if args.base is None else diff_scan(REPO, args.base)
        print(json.dumps(report, indent=1) if args.json else _summary(report), flush=True)
    except Exception:  # health: allow BLE001 -- exit 1 means "new errors", so any crash must become exit 2
        traceback.print_exc()
        return 2
    return int(args.base is not None and any(f["severity"] == "error" for f in report["findings"]))


if __name__ == "__main__":
    raise SystemExit(main())
