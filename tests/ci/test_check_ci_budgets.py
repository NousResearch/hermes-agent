"""Behaviour tests for scripts/ci/check_ci_budgets.py and scripts/ci/ci_budgets.json."""

from __future__ import annotations

import fnmatch
import itertools
import json
import os
import re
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
_EXPR_RE = re.compile(r"\$\{\{\s*([^}]+?)\s*\}\}")
# Jobs in ci.yaml / its reusable workflows intentionally exempt from per-lane execution budgets
# (the aggregator job running the budget check itself, plus heavy conditional/release E2E lanes).
EXEMPT_CI_JOBS: tuple[str, ...] = (
    "All required checks pass (v2)",
    "e2e (*/*)",
    "e2e-upgrade-plan",
    "e2e-upgrade (*)",
    "Windows install + update E2E",
    "Windows E2E (real processes)",
    "Desktop core E2E (Linux, */*)",
    "Desktop install/update E2E (Linux, *)",
    # Playwright/Chromium fixture layout lane (js-tests.yml): bounded by its own
    # 15-minute job timeout, like the E2E lanes above.
    "Desktop UI fixture layout checks",
)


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
            {"name": "JS & TS checks / JS & TS checks (1/2)", "workflow_name": "JS Tests", "conclusion": "success", "duration_s": 320.0},
            {"name": "Repository guards / Repository guards", "workflow_name": "Repository guards", "conclusion": "success", "duration_s": 60.0},
            {"name": "Desktop core E2E / Desktop core E2E (Linux)", "workflow_name": "Desktop E2E", "conclusion": "success", "duration_s": 412.0},
        ]
    }
    timings_path = tmp_path / "ci-timings.json"
    timings_path.write_text(json.dumps(timings), encoding="utf-8")
    status_path = tmp_path / "review-status.json"
    summary_path = tmp_path / "summary.md"

    # Advisory mode exits 0 while publishing a warning status, OVER BUDGET rows, and coverage gaps.
    assert check_ci_budgets.main([
        "--timings", str(timings_path),
        "--summary-out", str(summary_path),
        "--review-status-out", str(status_path),
    ]) == 0
    summary = summary_path.read_text(encoding="utf-8")
    assert "2 of 3 budgeted job(s) exceeded execution budget." in summary
    assert "OVER BUDGET" in summary
    assert "Unbudgeted successful lanes (1):" in summary
    assert "`Desktop core E2E / Desktop core E2E (Linux)` (6m52s)" in summary
    assert "Unmatched budget patterns (" in summary
    assert "`Catalog tests`" in summary
    parsed = json.loads(status_path.read_text(encoding="utf-8").removeprefix("review_status="))
    assert parsed[0]["results"][0]["kind"] == "warning"
    assert "Python lints" in parsed[0]["results"][0]["detail"]
    assert "JS & TS checks (1/2)" in parsed[0]["results"][0]["detail"]

    # Strict mode exits 1 on the same breach.
    assert check_ci_budgets.main(["--timings", str(timings_path), "--strict"]) == 1


def test_load_budgets_rejects_malformed_entries(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 1, "budgets": [{"pattern": "Python lints", "max_s": -5}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="positive max_s"):
        check_ci_budgets.load_budgets(bad)

    for bad_version in (None, 2, True, "1"):
        payload = {"budgets": [{"pattern": "Python lints", "max_s": 100}]}
        if bad_version is not None:
            payload["version"] = bad_version
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported budget schema version"):
            check_ci_budgets.load_budgets(bad)


def test_fmt_s_rounds_before_splitting_minutes():
    assert check_ci_budgets._fmt_s(5.0) == "5.0s"
    assert check_ci_budgets._fmt_s(59.96) == "1m00s"
    assert check_ci_budgets._fmt_s(119.7) == "2m00s"
    assert check_ci_budgets._fmt_s(179.6) == "3m00s"
    assert check_ci_budgets._fmt_s(419.6) == "7m00s"
    assert check_ci_budgets._fmt_s(125.2) == "2m05s"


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
                "duration_s": 450.0,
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

    # Strict mode exits 1 when the nested lane exceeds its ceiling.
    assert check_ci_budgets.main(["--timings", str(timings_path), "--strict"]) == 1

    # Full-name patterns remain supported alongside final-segment matching.
    specific = [check_ci_budgets.BudgetEntry(pattern="Full CI pipeline / Python lints / Python lints", max_s=100.0)]
    evals = check_ci_budgets.evaluate_budgets(timings, specific)
    assert len(evals) == 1
    assert evals[0].breached
    assert evals[0].budget_s == 100.0


def _expand_job_names(job_id: str, job_cfg: dict) -> list[str]:
    template = str(job_cfg.get("name") or job_id)
    matrix = (job_cfg.get("strategy") or {}).get("matrix")
    if not isinstance(matrix, dict):
        return [template]
    combos: list[dict[str, str]] = []
    include = matrix.get("include")
    axis_keys = [k for k in matrix if k not in ("include", "exclude")]
    if axis_keys:
        axis_values: list[list[str]] = []
        for k in axis_keys:
            raw = matrix[k]
            axis_values.append([str(v) for v in raw] if isinstance(raw, list) and raw else [f"{k}-1"])
        for prod in itertools.product(*axis_values):
            combos.append(dict(zip(axis_keys, prod, strict=True)))
    if isinstance(include, list):
        for entry in include:
            if isinstance(entry, dict):
                combos.append({str(k): str(v) for k, v in entry.items()})
    if not combos:
        return [template]
    total = str(len(combos))
    expanded: list[str] = []
    for combo in combos:
        def _sub(match: re.Match[str], c: dict[str, str] = combo) -> str:
            expr = match.group(1)
            if expr == "strategy.job-total":
                return total
            if expr.startswith("matrix."):
                return c.get(expr.removeprefix("matrix."), "sample")
            return "sample"
        expanded.append(_EXPR_RE.sub(_sub, template))
    return expanded


def _collect_ci_workflow_jobs() -> list[str]:
    yaml = YAML(typ="safe")
    ci_doc = yaml.load(CI_WORKFLOW.read_text(encoding="utf-8"))
    names: list[str] = []
    for jid, jcfg in ci_doc["jobs"].items():
        caller = str(jcfg.get("name") or jid)
        uses = jcfg.get("uses")
        if isinstance(uses, str) and uses.startswith("./.github/workflows/"):
            sub_doc = yaml.load((ROOT / uses).read_text(encoding="utf-8"))
            for sjid, sjcfg in sub_doc.get("jobs", {}).items():
                for leaf in _expand_job_names(sjid, sjcfg):
                    names.append(f"{caller} / {leaf}")
        else:
            names.extend(_expand_job_names(jid, jcfg))
    return names


def _matches_exempt(job_name: str) -> bool:
    parts = job_name.split(" / ")
    candidates = [" / ".join(parts[i:]) for i in range(len(parts))]
    return any(
        fnmatch.fnmatchcase(name, pattern)
        for pattern in EXEMPT_CI_JOBS
        for name in candidates
    )


def test_every_ci_workflow_job_is_budgeted_or_explicitly_exempt():
    budgets = check_ci_budgets.load_budgets(check_ci_budgets.DEFAULT_BUDGETS)
    workflow_jobs = _collect_ci_workflow_jobs()
    assert workflow_jobs

    unmapped: list[str] = []
    both: list[str] = []
    matched_patterns: set[str] = set()
    for job_name in workflow_jobs:
        entry = check_ci_budgets._match_budget(job_name, budgets)
        exempt = _matches_exempt(job_name)
        if entry is not None:
            matched_patterns.add(entry.pattern)
        if entry is None and not exempt:
            unmapped.append(job_name)
        elif entry is not None and exempt:
            both.append(job_name)

    stale_patterns = [b.pattern for b in budgets if b.pattern not in matched_patterns]
    assert not unmapped, f"CI jobs missing from ci_budgets.json and EXEMPT_CI_JOBS: {unmapped}"
    assert not both, f"CI jobs listed as both budgeted and exempt: {both}"
    assert not stale_patterns, f"Budget patterns matching no job in ci.yaml reusable workflows: {stale_patterns}"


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


def _hash_files_condition_holds(cwd: Path, condition: str) -> bool:
    required = re.findall(r"hashFiles\('([^']+)'\)\s*!=\s*''", condition)
    return bool(required) and all((cwd / rel).is_file() for rel in required)


def test_ci_budget_workflow_step_guards_with_hash_files_and_runs_cleanly(tmp_path):
    doc = YAML(typ="base").load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = doc["jobs"]["all-checks-pass"]["steps"]
    step = next(s for s in steps if s.get("name") == "Check CI execution budgets")

    condition = str(step.get("if", ""))
    assert "always()" in condition
    assert "hashFiles('ci-timings.json') != ''" in condition
    assert "hashFiles('scripts/ci/check_ci_budgets.py') != ''" in condition
    assert "hashFiles('scripts/ci/ci_budgets.json') != ''" in condition

    run_script = str(step["run"])
    assert "if [ ! -f" not in run_script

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

    # Older checkout missing evaluator/config is skipped by the step's hashFiles(...) condition.
    older = tmp_path / "older"
    older.mkdir()
    (older / "ci-timings.json").write_text(timings_payload, encoding="utf-8")
    assert not _hash_files_condition_holds(older, condition)

    # Partial checkout missing ci_budgets.json is also skipped by hashFiles(...).
    partial = tmp_path / "partial"
    (partial / "scripts/ci").mkdir(parents=True)
    (partial / "ci-timings.json").write_text(timings_payload, encoding="utf-8")
    shutil.copy2(ROOT / "scripts/ci/check_ci_budgets.py", partial / "scripts/ci/check_ci_budgets.py")
    assert not _hash_files_condition_holds(partial, condition)

    # Current checkout satisfies hashFiles(...) and executes the step script cleanly.
    current = tmp_path / "current"
    (current / "scripts/ci").mkdir(parents=True)
    (current / "ci-timings.json").write_text(timings_payload, encoding="utf-8")
    shutil.copy2(ROOT / "scripts/ci/check_ci_budgets.py", current / "scripts/ci/check_ci_budgets.py")
    shutil.copy2(ROOT / "scripts/ci/ci_budgets.json", current / "scripts/ci/ci_budgets.json")
    assert _hash_files_condition_holds(current, condition)
    current_proc = _replay_budget_step(current, run_script)
    assert current_proc.returncode == 0, current_proc.stderr
    status_file = current / "ci-budgets-status/review-status.json"
    assert status_file.is_file()
    parsed = json.loads(status_file.read_text(encoding="utf-8").removeprefix("review_status="))
    assert parsed[0]["results"][0]["kind"] == "warning"
    assert "OVER BUDGET" in (current / "step-summary.md").read_text(encoding="utf-8")
