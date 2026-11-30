#!/usr/bin/env python3
"""Fail closed when a prompt-skill update regresses its measured review gains.

Compare two runs produced by flaw-recall.py and flaw-overfire.py. Both runs must
use the same ordered case corpus. Recall gives a partial catch half credit, as
in the prereg. Over-fire is the share of findings the real fix did not touch.
Response characters measure how much a reader must read.

Usage:
    python3 scripts/prompt_update_gate.py \
        --baseline-run OLD_RUN --baseline-arm a \
        --candidate-run NEW_RUN --candidate-arm a

The command prints a JSON report and exits 0 only when the update may proceed.
Missing or inconsistent measurements are errors, not permission to update.
"""

import argparse
import json
from pathlib import Path


class UpdateGateError(ValueError):
    """Measurements are absent or cannot support a comparison."""


def _load_json(path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise UpdateGateError(f"cannot read {path}: {exc}") from exc


def _scores_path(run, arm):
    return run / ("scores.json" if arm == "a" else f"scores_{arm}.json")


def _responses_path(run, arm):
    return run / ("responses" if arm == "a" else f"responses_{arm}")


def _common_corpus(baseline_run, candidate_run):
    baseline = _load_json(baseline_run / "corpus.json")
    candidate = _load_json(candidate_run / "corpus.json")
    try:
        baseline_cases = [case["commit"] for case in baseline["cases"]]
        candidate_cases = [case["commit"] for case in candidate["cases"]]
    except (KeyError, TypeError) as exc:
        raise UpdateGateError("corpus.json must contain a cases list with commit ids") from exc
    if not baseline_cases:
        raise UpdateGateError("baseline corpus is empty")
    if baseline_cases != candidate_cases:
        raise UpdateGateError("baseline and candidate used different case corpora")
    return len(baseline_cases)


def _measure(run, arm, cases):
    scores = _load_json(_scores_path(run, arm))
    if not isinstance(scores, list) or len(scores) != cases:
        raise UpdateGateError(f"{_scores_path(run, arm)} must score every corpus case")
    weights = {"caught": 1.0, "partial": 0.5, "missed": 0.0}
    try:
        recall_points = sum(weights[row["verdict"]] for row in scores)
    except (KeyError, TypeError) as exc:
        raise UpdateGateError("scores contain an unknown or missing verdict") from exc

    overfire = _load_json(run / "overfire.json")
    try:
        arm_result = overfire[arm]
        findings = int(arm_result["findings"])
        touched = int(arm_result["touched"])
    except (KeyError, TypeError, ValueError) as exc:
        raise UpdateGateError(f"overfire.json has no valid totals for arm {arm}") from exc
    if findings < 0 or touched < 0 or touched > findings:
        raise UpdateGateError(f"overfire totals are invalid for arm {arm}")

    response_dir = _responses_path(run, arm)
    try:
        response_chars = sum(len(path.read_text(encoding="utf-8-sig"))
                             for path in response_dir.glob("*.md"))
    except OSError as exc:
        raise UpdateGateError(f"cannot read responses in {response_dir}: {exc}") from exc
    if response_chars == 0:
        raise UpdateGateError(f"no measured response text in {response_dir}")

    return {
        "recall_pct": round(recall_points / cases * 100, 1),
        "recall_points": recall_points,
        "overfire_pct": round((findings - touched) / findings * 100, 1) if findings else 0.0,
        "findings": findings,
        "touched": touched,
        "response_chars": response_chars,
    }


def evaluate_update(baseline_run, baseline_arm, candidate_run, candidate_arm):
    """Return an allow/block report for a candidate prompt-skill update."""
    baseline_run = Path(baseline_run)
    candidate_run = Path(candidate_run)
    cases = _common_corpus(baseline_run, candidate_run)
    baseline = _measure(baseline_run, baseline_arm, cases)
    candidate = _measure(candidate_run, candidate_arm, cases)
    reasons = []
    if candidate["recall_points"] < baseline["recall_points"]:
        reasons.append("blocking-bug recall regressed")
    if candidate["touched"] < baseline["touched"]:
        reasons.append("true findings regressed")
    candidate_untouched = candidate["findings"] - candidate["touched"]
    baseline_untouched = baseline["findings"] - baseline["touched"]
    if candidate_untouched * baseline["findings"] > baseline_untouched * candidate["findings"]:
        reasons.append("over-fire rate rose")
    return {
        "allowed": not reasons,
        "reasons": reasons,
        "cases": cases,
        "baseline": baseline,
        "candidate": candidate,
        "reading_reduction": round(
            baseline["response_chars"] / candidate["response_chars"], 1
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", required=True, type=Path)
    parser.add_argument("--baseline-arm", default="a")
    parser.add_argument("--candidate-run", required=True, type=Path)
    parser.add_argument("--candidate-arm", default="a")
    args = parser.parse_args(argv)
    try:
        report = evaluate_update(args.baseline_run, args.baseline_arm,
                                 args.candidate_run, args.candidate_arm)
    except UpdateGateError as exc:
        print(json.dumps({"allowed": False, "error": str(exc)}))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
