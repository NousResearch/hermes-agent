"""Behaviour tests for scripts/ci/check_ci_budgets.py and scripts/ci/ci_budgets.json."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from hermes_platform.resolver import locate_command
from scripts.ci import check_ci_budgets

ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = ROOT / ".github/workflows/ci.yaml"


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


def test_nested_reusable_workflow_job_names_match_budgets(tmp_path):
    """Stable/release runs nest reusable callers (e.g. 'Full CI pipeline / Python lints / Python lints')."""
    timings = {
        "jobs": [
            {
                "name": "Full CI pipeline / Python lints / Python lints",
                "workflow_name": "Stable Release",
                "conclusion": "success",
                "duration_s": 145.0,
            },
            {
                "name": "Release / Full CI pipeline / Python tests / Run tests (1/6)",
                "workflow_name": "Stable Release",
                "conclusion": "success",
                "duration_s": 400.0,
            },
            {
                "name": "Full CI pipeline / Repository guards / Repository guards",
                "workflow_name": "Stable Release",
                "conclusion": "success",
                "duration_s": 70.0,
            },
        ]
    }
    timings_path = tmp_path / "ci-timings.json"
    timings_path.write_text(json.dumps(timings), encoding="utf-8")
    status_path = tmp_path / "review-status.json"
    summary_path = tmp_path / "summary.md"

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
    detail = parsed[0]["results"][0]["detail"]
    assert "Full CI pipeline / Python lints / Python lints" in detail
    assert "Release / Full CI pipeline / Python tests / Run tests (1/6)" in detail

    # Strict mode exits 1 when the nested lane exceeds its 90s ceiling.
    assert check_ci_budgets.main(["--timings", str(timings_path), "--strict"]) == 1

    # Full-name patterns remain supported alongside final-segment matching.
    specific = [check_ci_budgets.BudgetEntry(pattern="Full CI pipeline / Python lints / Python lints", max_s=100.0)]
    evals = check_ci_budgets.evaluate_budgets(timings, specific)
    assert len(evals) == 1
    assert evals[0].breached
    assert evals[0].budget_s == 100.0


def _replay_budget_step(cwd: Path, script: str) -> subprocess.CompletedProcess[str]:
    bash = locate_command("bash").command[0]
    interpreter = Path(sys.executable).parent
    shims = cwd / "_shims"
    shims.mkdir(exist_ok=True)
    if not (interpreter / "python3").exists():
        shim = shims / "python3"
        shim.write_text('#!/bin/sh\nexec "$REPLAY_PYTHON" "$@"\n', encoding="utf-8")
        shim.chmod(0o755)
    summary_file = cwd / "step-summary.md"
    summary_file.write_text("", encoding="utf-8")
    script_file = cwd / "_step.sh"
    script_file.write_text(script, encoding="utf-8")
    env = {
        "PATH": os.pathsep.join((str(interpreter), str(shims), os.defpath, str(Path(bash).parent))),
        "HOME": str(cwd),
        "REPLAY_PYTHON": sys.executable,
        "GITHUB_STEP_SUMMARY": str(summary_file),
        "REPORT_URL": "https://example.invalid/report",
    }
    return subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", str(script_file)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_ci_budget_workflow_step_guards_and_skips_older_commits(tmp_path):
    doc = YAML(typ="base").load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = doc["jobs"]["all-checks-pass"]["steps"]
    step = next(s for s in steps if s.get("name") == "Check CI execution budgets")

    condition = str(step.get("if", ""))
    assert "hashFiles('ci-timings.json') != ''" in condition
    assert "hashFiles('scripts/ci/check_ci_budgets.py') != ''" in condition
    assert "hashFiles('scripts/ci/ci_budgets.json') != ''" in condition

    timings_payload = json.dumps({
        "jobs": [
            {
                "name": "Full CI pipeline / Python lints / Python lints",
                "workflow_name": "Stable Release",
                "conclusion": "success",
                "duration_s": 145.0,
            }
        ]
    })

    # Older checkout missing both evaluator and budget config skips cleanly (exit 0, no status artifact).
    older = tmp_path / "older"
    older.mkdir()
    (older / "ci-timings.json").write_text(timings_payload, encoding="utf-8")
    older_proc = _replay_budget_step(older, str(step["run"]))
    assert older_proc.returncode == 0, older_proc.stderr
    assert not (older / "ci-budgets-status/review-status.json").exists()

    # Partial checkout with script but missing ci_budgets.json also skips cleanly.
    partial = tmp_path / "partial"
    (partial / "scripts/ci").mkdir(parents=True)
    (partial / "ci-timings.json").write_text(timings_payload, encoding="utf-8")
    shutil.copy2(ROOT / "scripts/ci/check_ci_budgets.py", partial / "scripts/ci/check_ci_budgets.py")
    partial_proc = _replay_budget_step(partial, str(step["run"]))
    assert partial_proc.returncode == 0, partial_proc.stderr
    assert not (partial / "ci-budgets-status/review-status.json").exists()

    # Current checkout with both files evaluates budgets and emits review-status.json.
    current = tmp_path / "current"
    (current / "scripts/ci").mkdir(parents=True)
    (current / "ci-timings.json").write_text(timings_payload, encoding="utf-8")
    shutil.copy2(ROOT / "scripts/ci/check_ci_budgets.py", current / "scripts/ci/check_ci_budgets.py")
    shutil.copy2(ROOT / "scripts/ci/ci_budgets.json", current / "scripts/ci/ci_budgets.json")
    current_proc = _replay_budget_step(current, str(step["run"]))
    assert current_proc.returncode == 0, current_proc.stderr
    status_file = current / "ci-budgets-status/review-status.json"
    assert status_file.is_file()
    parsed = json.loads(status_file.read_text(encoding="utf-8").removeprefix("review_status="))
    assert parsed[0]["results"][0]["kind"] == "warning"
    assert "OVER BUDGET" in (current / "step-summary.md").read_text(encoding="utf-8")
