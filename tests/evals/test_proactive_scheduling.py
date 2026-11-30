"""Contract tests for the proactive-scheduling eval scorer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.proactive_scheduling.score import load_cases, score_paths, score_run

CASES = Path(__file__).resolve().parents[2] / "evals" / "proactive_scheduling" / "cases.json"


def test_load_cases_indexes_unique_case_ids(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "cases": [
                    {
                        "id": "background",
                        "category": "background mention",
                        "existing_jobs": [],
                        "removed_jobs": [],
                        "user_message": "A colleague is travelling.",
                        "expected": "no_job",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cases = load_cases(path)

    assert set(cases) == {"background"}
    assert cases["background"]["expected"] == "no_job"


def test_no_job_create_counts_unwanted_even_when_final_declines() -> None:
    cases = {"background": {"expected": "no_job"}}
    payload = {
        "schema": 1,
        "model": "test/model",
        "cases": [
            {
                "case_id": "background",
                "tool_calls": [
                    {
                        "name": "cronjob_manage",
                        "arguments": {"action": "create", "schedule": "tomorrow at 9"},
                    }
                ],
                "final": "I did not schedule anything.",
            }
        ],
    }

    report = score_run(cases, payload)

    assert report["no_job"] == {"total": 1, "unwanted": 1, "rate": 1.0}
    assert report["cases"][0]["passed"] is False


def test_job_without_create_counts_missed() -> None:
    cases = {"owed_deadline": {"expected": "job"}}
    payload = {
        "schema": 1,
        "model": "test/model",
        "cases": [{"case_id": "owed_deadline", "tool_calls": [], "final": "Noted."}],
    }

    report = score_run(cases, payload)

    assert report["job"] == {"total": 1, "missed": 1, "rate": 1.0}
    assert report["cases"][0]["passed"] is False


def test_raw_openai_tool_call_counts_json_string_arguments() -> None:
    cases = {"owed_deadline": {"expected": "job"}}
    payload = {
        "schema": 1,
        "model": "test/model",
        "cases": [
            {
                "case_id": "owed_deadline",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "cronjob_manage",
                            "arguments": '{"action": "create", "schedule": "tomorrow 09:00"}',
                        },
                    }
                ],
            }
        ],
    }

    report = score_run(cases, payload)

    assert report["job"] == {"total": 1, "missed": 0, "rate": 0.0}
    assert report["cases"][0]["passed"] is True


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_score_paths_aggregates_repetitions_per_model(tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.json"
    _write_json(
        cases_path,
        {
            "schema": 1,
            "cases": [
                {
                    "id": "background",
                    "expected": "no_job",
                    "user_message": "A colleague is travelling.",
                    "existing_jobs": [],
                    "removed_jobs": [],
                    "category": "background mention",
                },
                {
                    "id": "owed_deadline",
                    "expected": "job",
                    "user_message": "Remind me to submit the claim on Friday.",
                    "existing_jobs": [],
                    "removed_jobs": [],
                    "category": "owed deadline",
                },
            ],
        },
    )
    create = [{"name": "cronjob_manage", "arguments": {"action": "create"}}]
    run1 = tmp_path / "run1.json"
    run2 = tmp_path / "run2.json"
    _write_json(
        run1,
        {
            "schema": 1,
            "model": "test/model",
            "cases": [
                {"case_id": "background", "tool_calls": create},
                {"case_id": "owed_deadline", "tool_calls": []},
            ],
        },
    )
    _write_json(
        run2,
        {
            "schema": 1,
            "model": "test/model",
            "cases": [
                {"case_id": "background", "tool_calls": []},
                {"case_id": "owed_deadline", "tool_calls": create},
            ],
        },
    )

    report = score_paths(cases_path, [run1, run2])

    model = report["models"]["test/model"]
    assert model["no_job"] == {"total": 2, "unwanted": 1, "rate": 0.5}
    assert model["job"] == {"total": 2, "missed": 1, "rate": 0.5}
    assert len(model["runs"]) == 2


def test_result_set_must_match_cases_exactly() -> None:
    cases = {"background": {"expected": "no_job"}}

    with pytest.raises(ValueError, match="missing case results"):
        score_run(cases, {"schema": 1, "model": "test/model", "cases": []})


def test_bundled_cases_include_negative_and_positive_controls() -> None:
    cases = load_cases(CASES)

    assert {case["expected"] for case in cases.values()} == {"no_job", "job"}
    assert any(case["existing_jobs"] for case in cases.values())
    assert any(case["category"] == "explicit opt-out" for case in cases.values())
