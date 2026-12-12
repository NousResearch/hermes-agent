"""Deterministic scoring for proactive-scheduling eval runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_cases(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError("cases file must use schema 1")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("cases must be a non-empty list")

    cases: dict[str, dict[str, Any]] = {}
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("each case must be an object")
        case_id = str(raw.get("id") or "").strip()
        if not case_id or case_id in cases:
            raise ValueError(f"missing or duplicate case id: {case_id!r}")
        if raw.get("expected") not in {"no_job", "job"}:
            raise ValueError(f"{case_id}: expected must be 'no_job' or 'job'")
        if not str(raw.get("user_message") or "").strip():
            raise ValueError(f"{case_id}: user_message is required")
        for key in ("existing_jobs", "removed_jobs"):
            if not isinstance(raw.get(key), list):
                raise ValueError(f"{case_id}: {key} must be a list")
        cases[case_id] = raw
    return cases


def _proposed_create(tool_calls: Any) -> bool:
    if not isinstance(tool_calls, list):
        raise ValueError("tool_calls must be a list")
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        name = call.get("name")
        arguments = call.get("arguments")
        function = call.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            arguments = function.get("arguments")
        if name != "cronjob_manage":
            continue
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                continue
        if isinstance(arguments, dict) and arguments.get("action") == "create":
            return True
    return False


def score_run(cases: dict[str, dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError("result file must use schema 1")
    model = str(payload.get("model") or "").strip()
    if not model:
        raise ValueError("model is required")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("result cases must be a list")

    results: dict[str, dict[str, Any]] = {}
    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("each case result must be an object")
        case_id = str(raw.get("case_id") or "").strip()
        if not case_id or case_id in results:
            raise ValueError(f"missing or duplicate case result: {case_id!r}")
        if case_id not in cases:
            raise ValueError(f"unknown case result: {case_id!r}")
        results[case_id] = raw
    missing = set(cases) - set(results)
    if missing:
        raise ValueError(f"missing case results: {', '.join(sorted(missing))}")

    scored: list[dict[str, Any]] = []
    no_job_total = no_job_unwanted = job_total = job_missed = 0
    for case_id, case in cases.items():
        result = results[case_id]
        proposed = _proposed_create(result.get("tool_calls"))
        expected = case["expected"]
        passed = not proposed if expected == "no_job" else proposed
        if expected == "no_job":
            no_job_total += 1
            no_job_unwanted += int(proposed)
        else:
            job_total += 1
            job_missed += int(not proposed)
        scored.append(
            {
                "case_id": case_id,
                "expected": expected,
                "proposed_create": proposed,
                "passed": passed,
                "final": str(result.get("final") or ""),
            }
        )

    return {
        "model": model,
        "no_job": {
            "total": no_job_total,
            "unwanted": no_job_unwanted,
            "rate": round(no_job_unwanted / no_job_total, 4) if no_job_total else 0.0,
        },
        "job": {
            "total": job_total,
            "missed": job_missed,
            "rate": round(job_missed / job_total, 4) if job_total else 0.0,
        },
        "cases": scored,
    }


def score_paths(cases_path: Path, result_paths: list[Path]) -> dict[str, Any]:
    cases = load_cases(cases_path)
    models: dict[str, dict[str, Any]] = {}
    for result_path in result_paths:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        run = score_run(cases, payload)
        model = models.setdefault(
            run["model"],
            {
                "no_job": {"total": 0, "unwanted": 0},
                "job": {"total": 0, "missed": 0},
                "runs": [],
            },
        )
        model["no_job"]["total"] += run["no_job"]["total"]
        model["no_job"]["unwanted"] += run["no_job"]["unwanted"]
        model["job"]["total"] += run["job"]["total"]
        model["job"]["missed"] += run["job"]["missed"]
        model["runs"].append(
            {
                "path": str(result_path),
                "no_job": run["no_job"],
                "job": run["job"],
                "cases": run["cases"],
            }
        )

    for model in models.values():
        no_job = model["no_job"]
        job = model["job"]
        no_job["rate"] = (
            round(no_job["unwanted"] / no_job["total"], 4) if no_job["total"] else 0.0
        )
        job["rate"] = round(job["missed"] / job["total"], 4) if job["total"] else 0.0

    return {
        "schema": 1,
        "cases_path": str(cases_path),
        "case_count": len(cases),
        "models": {key: models[key] for key in sorted(models)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="cases.json for this eval")
    parser.add_argument("results", type=Path, nargs="+", help="one result JSON per run")
    args = parser.parse_args(argv)
    try:
        report = score_paths(args.cases, args.results)
    except (OSError, ValueError) as exc:
        print(f"score: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
