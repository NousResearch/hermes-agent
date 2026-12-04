"""Behaviour tests for scripts/ci/check_ci_budgets.py and scripts/ci/ci_budgets.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ci import check_ci_budgets


def test_real_budget_config_is_valid_and_passes_recent_main_timings(tmp_path):
    budgets = check_ci_budgets.load_budgets(check_ci_budgets.DEFAULT_BUDGETS)
    # Representative successful job execution times from live main run 47334292046 (queue excluded),
    # including GitHub's caller-prefixed reusable-workflow job names.
    timings = {
        "jobs": [
            {"name": "Detect affected areas", "workflow_name": "", "conclusion": "success", "duration_s": 5.0},
            {"name": "Python lints / Python lints", "workflow_name": "Lint (ruff + ty)", "conclusion": "success", "duration_s": 25.0},
            {"name": "Repository guards / Repository guards", "workflow_name": "Repository guards", "conclusion": "success", "duration_s": 65.0},
            {"name": "JS & TS checks / JS & TS checks (1/2)", "workflow_name": "JS Tests", "conclusion": "success", "duration_s": 81.0},
            {"name": "JS & TS checks (2/2)", "workflow_name": "JS Tests", "conclusion": "success", "duration_s": 103.0},
            {"name": "Python tests / Run tests (5/6)", "workflow_name": "Tests", "conclusion": "success", "duration_s": 273.0},
            {"name": "OS-specific tests / Windows-only tests (arm64)", "workflow_name": "OS-specific tests", "conclusion": "success", "duration_s": 333.0, "queue_s": 600.0},
            {"name": "OS-specific tests / macOS-only tests", "workflow_name": "OS-specific tests", "conclusion": "skipped", "duration_s": 9999.0},
            {"name": "Python lints / Python lints", "workflow_name": "Lint (ruff + ty)", "conclusion": "failure", "duration_s": 999.0},
        ]
    }
    timings_path = tmp_path / "ci-timings.json"
    timings_path.write_text(json.dumps(timings), encoding="utf-8")
    status_path = tmp_path / "review-status.json"
    summary_path = tmp_path / "summary.md"

    rc = check_ci_budgets.main([
        "--timings", str(timings_path),
        "--summary-out", str(summary_path),
        "--review-status-out", str(status_path),
        "--strict",
    ])
    assert rc == 0
    assert len(budgets) >= 10
    assert "All 7 budgeted job(s) within execution budget." in summary_path.read_text(encoding="utf-8")
    raw_status = status_path.read_text(encoding="utf-8")
    assert raw_status.startswith("review_status=")
    parsed = json.loads(raw_status.removeprefix("review_status="))
    assert parsed[0]["source"] == "ci budgets"
    assert parsed[0]["results"][0]["kind"] == "debug"


def test_budget_breach_emits_warning_and_fails_in_strict_mode(tmp_path):
    timings = {
        "jobs": [
            {"name": "Python lints / Python lints", "workflow_name": "Lint (ruff + ty)", "conclusion": "success", "duration_s": 145.0},
            {"name": "JS & TS checks / JS & TS checks (1/2)", "workflow_name": "JS Tests", "conclusion": "success", "duration_s": 260.0},
            {"name": "Repository guards / Repository guards", "workflow_name": "Repository guards", "conclusion": "success", "duration_s": 60.0},
        ]
    }
    timings_path = tmp_path / "ci-timings.json"
    timings_path.write_text(json.dumps(timings), encoding="utf-8")
    status_path = tmp_path / "review-status.json"
    summary_path = tmp_path / "summary.md"

    # Advisory mode exits 0 while publishing a warning status and OVER BUDGET table rows.
    assert check_ci_budgets.main([
        "--timings", str(timings_path),
        "--summary-out", str(summary_path),
        "--review-status-out", str(status_path),
    ]) == 0
    summary = summary_path.read_text(encoding="utf-8")
    assert "2 of 3 budgeted job(s) exceeded execution budget." in summary
    assert "OVER BUDGET" in summary
    parsed = json.loads(status_path.read_text(encoding="utf-8").removeprefix("review_status="))
    assert parsed[0]["results"][0]["kind"] == "warning"
    assert "Python lints" in parsed[0]["results"][0]["detail"]
    assert "JS & TS checks (1/2)" in parsed[0]["results"][0]["detail"]

    # Strict mode exits 1 on the same breach.
    assert check_ci_budgets.main(["--timings", str(timings_path), "--strict"]) == 1


def test_load_budgets_rejects_malformed_entries(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"budgets": [{"pattern": "Python lints", "max_s": -5}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="positive max_s"):
        check_ci_budgets.load_budgets(bad)
