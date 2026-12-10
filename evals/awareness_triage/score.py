"""Score awareness-triage results: precision and recall of "needs now", plus the confusion matrix.

  python3 -m evals.awareness_triage.score evals/awareness_triage/cases/core.json results.json

A result file is what ``run.py`` writes: ``{"model", "cost_usd", "calls", "verdicts": {case_id: {"verdict",
"reason"}}}``. A case the run has no verdict for counts as "digest" (what production does when triage
skips an item). Stdlib only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

LABELS = ("needs_now", "digest", "ignore")


def load_cases(path: Path) -> list[dict[str, Any]]:
    """The cases, each with its pinned ``now`` (its own, else the file's)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != 1:
        raise SystemExit(f"{path}: unsupported schema {doc.get('schema')!r}")
    return [{**case, "now": case.get("now") or doc["now"]} for case in doc["cases"]]


def _language(case: dict[str, Any]) -> str:
    category = str(case.get("category", ""))
    return "zh" if "(zh)" in category else "singlish" if "Singlish" in category else "en"


def score(cases: list[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any]:
    verdicts = result.get("verdicts", {})
    confusion: Counter = Counter()
    failures = []
    by: dict[str, Counter] = {}
    for case in cases:
        got = str((verdicts.get(case["id"]) or {}).get("verdict") or "digest")
        confusion[(case["expected"], got)] += 1
        for group in (f"app:{case['app']}", f"lang:{_language(case)}"):
            by.setdefault(group, Counter())["right" if got == case["expected"] else "wrong"] += 1
        if got != case["expected"]:
            failures.append({"id": case["id"], "expected": case["expected"], "got": got,
                             "reason": (verdicts.get(case["id"]) or {}).get("reason", "")})
    tp = confusion[("needs_now", "needs_now")]
    predicted = sum(n for (exp, got), n in confusion.items() if got == "needs_now")
    actual = sum(n for (exp, got), n in confusion.items() if exp == "needs_now")
    return {
        "model": result.get("model"), "cases": len(cases), "calls": result.get("calls"),
        "cost_usd": result.get("cost_usd"),
        "needs_now_precision": round(tp / predicted, 3) if predicted else None,
        "needs_now_recall": round(tp / actual, 3) if actual else None,
        "accuracy": round(sum(n for (exp, got), n in confusion.items() if exp == got) / len(cases), 3),
        "false_wakes": predicted - tp,
        "confusion": {f"{exp}->{got}": n for (exp, got), n in sorted(confusion.items())},
        "by_group": {group: dict(counts) for group, counts in sorted(by.items())},
        "failures": failures,
    }


def render(report: dict[str, Any]) -> str:
    lines = [f"model {report['model']}: {report['cases']} cases, {report['calls']} triage calls, "
             f"${report['cost_usd']:.4f}" if report.get("cost_usd") is not None else f"model {report['model']}",
             f"needs_now precision {report['needs_now_precision']}  recall {report['needs_now_recall']}  "
             f"accuracy {report['accuracy']}  false wakes {report['false_wakes']}",
             "confusion (expected->got): " + ", ".join(f"{k} {v}" for k, v in report["confusion"].items()),
             "by group: " + ", ".join(f"{g} {c.get('right', 0)}/{c.get('right', 0) + c.get('wrong', 0)}"
                                      for g, c in report["by_group"].items())]
    lines += [f"  MISS {f['id']}: expected {f['expected']}, got {f['got']} ({f['reason']})" for f in report["failures"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args(argv)
    cases = load_cases(args.cases)
    for path in args.results:
        print(render(score(cases, json.loads(path.read_text(encoding="utf-8")))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
