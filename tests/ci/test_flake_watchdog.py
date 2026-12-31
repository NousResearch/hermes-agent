"""Behavior-contract tests for scripts/ci/flake_watchdog/."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.parse
import zipfile
from datetime import UTC, date, datetime
from http.client import IncompleteRead
from pathlib import Path

import pytest

from scripts.ci import flake_watchdog as fw
from scripts.ci.flake_watchdog import github_api
from scripts.ci.test_quarantine import QuarantineEntry

REPO = Path(__file__).resolve().parents[2]


def _pw_report(tests: list[tuple[str, str | None, str, str]]) -> dict:
    """Build a Playwright JSON payload from ``(file, describe, title, status)`` tuples."""
    suites = []
    for spec_file, describe, title, status in tests:
        spec = {"title": title, "file": spec_file, "tests": [{"expectedStatus": "passed", "status": status}]}
        if describe:
            suites.append(
                {
                    "title": spec_file,
                    "file": spec_file,
                    "suites": [{"title": describe, "file": spec_file, "specs": [spec]}],
                }
            )
        else:
            suites.append({"title": spec_file, "file": spec_file, "specs": [spec]})
    return {"suites": suites}


def _zip_files(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _q_entry(
    suite: str,
    test_id: str,
    *,
    quarantined_at: date = date(2026, 12, 1),
    expires_at: date = date(2026, 12, 14),
    owner: str = "@alice",
    issue: str = "#100",
) -> QuarantineEntry:
    return QuarantineEntry(
        suite=suite,
        test_id=test_id,
        issue=issue,
        owner=owner,
        reason="tracked flake",
        quarantined_at=quarantined_at,
        expires_at=expires_at,
    )


# ── Parsers ─────────────────────────────────────────────────────────────────


def test_parse_playwright_json_extracts_nested_describes_flaky_and_ignores_skipped():
    payload = _pw_report(
        [
            ("packaged-smoke.spec.ts", None, "boots cleanly", "expected"),
            ("discovery-splash-smoke.spec.ts", "waitForChatReady", "settles fast", "flaky"),
            ("webapp-gateway-attach.spec.ts", None, "signs out", "unexpected"),
            ("boot-lifecycle.spec.ts", None, "skipped case", "skipped"),
        ]
    )
    obs = fw.parse_playwright_json(payload, run_id="101", timestamp="2026-12-09T00:00:00Z", head_sha="abc")
    assert [(o.suite, o.test_id, o.outcome) for o in obs] == [
        ("desktop-core-e2e", "apps/desktop/e2e/core/packaged-smoke.spec.ts::boots cleanly", "passed"),
        (
            "desktop-core-e2e",
            "apps/desktop/e2e/core/discovery-splash-smoke.spec.ts::waitForChatReady › settles fast",
            "flaky",
        ),
        ("desktop-core-e2e", "apps/desktop/e2e/core/webapp-gateway-attach.spec.ts::signs out", "failed"),
    ]


def test_parse_junit_xml_handles_nodeid_classes_failures_flaky_and_skips():
    xml = """\
<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="5">
    <testcase classname="tests.agent.test_loop" name="test_pass" time="0.1"/>
    <testcase classname="tests.agent.test_loop.TestRetry" name="test_backoff[2]" time="0.2">
      <flakyFailure message="attempt 1 timed out">trace</flakyFailure>
    </testcase>
    <testcase classname="tests.gateway.test_ws" file="tests/gateway/test_ws.py" name="test_drop" time="0.3">
      <failure message="boom"/>
    </testcase>
    <testcase classname="tests.custom.mod" name="test_prop" time="0.1">
      <properties><property name="nodeid" value="tests/custom/mod.py::test_prop[ok]"/></properties>
    </testcase>
    <testcase classname="tests.agent.test_loop" name="test_skip" time="0.0">
      <skipped message="macOS only"/>
    </testcase>
  </testsuite>
</testsuites>
"""
    obs = fw.parse_junit_xml(xml, run_id="202")
    assert [(o.suite, o.test_id, o.outcome) for o in obs] == [
        ("python", "tests/agent/test_loop.py::test_pass", "passed"),
        ("python", "tests/agent/test_loop.py::TestRetry::test_backoff[2]", "flaky"),
        ("python", "tests/gateway/test_ws.py::test_drop", "failed"),
        ("python", "tests/custom/mod.py::test_prop[ok]", "passed"),
    ]


# ── Flake-rate aggregation & manifest cross-reference ───────────────────────


def test_aggregation_computes_flake_rates_and_separates_regressions():
    observations: list[fw.TestObservation] = []

    # 1. Healthy test: 20/20 passed -> 0% flake rate.
    for i in range(20):
        observations.append(
            fw.TestObservation("python", "tests/a/test_ok.py::test_clean", f"r{i:02}", "passed", f"2026-12-01T{i:02}:00:00Z")
        )

    # 2. Intermittent flake: 19 passed + 1 failed -> 5.0% (> 2% threshold).
    for i in range(20):
        outcome = "failed" if i == 7 else "passed"
        observations.append(
            fw.TestObservation("desktop-core-e2e", "apps/desktop/e2e/core/a.spec.ts::intermittent", f"r{i:02}", outcome, f"2026-12-01T{i:02}:00:00Z")
        )

    # 3. Within-run retry flake on just 2 runs -> flagged even below min_runs=5.
    observations.append(fw.TestObservation("python", "tests/a/test_retry.py::test_flaked", "r00", "passed", "2026-12-01T00:00:00Z"))
    observations.append(fw.TestObservation("python", "tests/a/test_retry.py::test_flaked", "r01", "flaky", "2026-12-01T01:00:00Z"))

    # 4. At-threshold noise: 100 runs with 2 fails = exactly 2.0% (NOT strictly > 2%).
    for i in range(100):
        outcome = "failed" if i in (10, 50) else "passed"
        observations.append(
            fw.TestObservation("python", "tests/a/test_edge.py::test_exact_2pct", f"e{i:03}", outcome, f"2026-12-02T00:{i // 60:02}:{i % 60:02}Z")
        )

    # 5. Deterministic trailing regression: 6 passes followed by 4 consecutive fails (distinct SHAs).
    for i in range(10):
        outcome = "failed" if i >= 6 else "passed"
        observations.append(
            fw.TestObservation("python", "tests/a/test_broken.py::test_regressed", f"r{i:02}", outcome, f"2026-12-01T{i:02}:00:00Z", f"sha{i}")
        )

    report = fw.aggregate_observations(
        observations,
        quarantined_entries=[],
        today=date(2026, 12, 10),
        threshold=0.02,
        min_runs=5,
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
    )

    assert [(s.test_id, round(s.flake_rate, 3)) for s in report.newly_flaky] == [
        ("tests/a/test_retry.py::test_flaked", 0.5),
        ("apps/desktop/e2e/core/a.spec.ts::intermittent", 0.05),
    ]
    assert [s.test_id for s in report.persistent_failures] == ["tests/a/test_broken.py::test_regressed"]
    assert report.needs_attention is True


def test_aggregation_reports_expired_healthy_and_active_quarantines():
    expired = _q_entry(
        "desktop-core-e2e",
        "apps/desktop/e2e/core/packaged-smoke.spec.ts::boots",
        quarantined_at=date(2026, 11, 20),
        expires_at=date(2026, 12, 4),
        owner="@bob",
        issue="#501",
    )
    healthy = _q_entry(
        "python",
        "tests/a/test_fixed.py::test_now_green",
        quarantined_at=date(2026, 12, 5),
        expires_at=date(2026, 12, 18),
        owner="@carol",
        issue="#502",
    )
    still_flaky = _q_entry(
        "python",
        "tests/a/test_wip.py::test_still_flaking",
        quarantined_at=date(2026, 12, 8),
        expires_at=date(2026, 12, 20),
        owner="@dave",
        issue="#503",
    )

    observations = [
        *[
            fw.TestObservation("python", "tests/a/test_fixed.py::test_now_green", f"r{i}", "passed")
            for i in range(6)
        ],
        *[
            fw.TestObservation(
                "python",
                "tests/a/test_wip.py::test_still_flaking",
                f"r{i}",
                "failed" if i == 2 else "passed",
            )
            for i in range(6)
        ],
    ]

    report = fw.aggregate_observations(
        observations,
        quarantined_entries=[expired, healthy, still_flaky],
        today=date(2026, 12, 10),
        threshold=0.02,
        min_runs=5,
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
    )

    # Already-quarantined tests never show up under newly_flaky.
    assert report.newly_flaky == ()
    assert [e.test_id for e, _ in report.expired_quarantines] == [expired.test_id]
    assert [e.test_id for e, _ in report.healthy_quarantines] == [healthy.test_id]
    assert len(report.active_quarantines) == 3

    md = fw.render_markdown(report, repo="NousResearch/hermes-agent")
    assert "Expired Quarantines (1)" in md
    assert "6d overdue" in md
    assert "Ready to Unquarantine (1)" in md
    assert "6/6 green" in md
    assert "Active Quarantines (3)" in md


def test_entry_graduation_counts_distinct_runs_not_matched_cases():
    """An entry matching five green parameter cases in one run has one run of evidence, not five."""
    entry = _q_entry("python", "tests/a/test_file.py::test_p")
    one_run = [fw.TestObservation("python", f"tests/a/test_file.py::test_p[{i}]", "r1", "passed") for i in range(5)]
    report = fw.aggregate_observations(
        one_run, quarantined_entries=[entry], today=date(2026, 12, 10), min_runs=5,
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
    )
    assert report.healthy_quarantines == ()
    [(_, st)] = report.active_quarantines
    assert (st.runs, st.passed) == (1, 1)

    five_runs = [
        fw.TestObservation("python", f"tests/a/test_file.py::test_p[{i}]", f"r{r}", "passed")
        for r in range(5) for i in range(2)
    ]
    report = fw.aggregate_observations(
        five_runs, quarantined_entries=[entry], today=date(2026, 12, 10), min_runs=5,
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
    )
    assert [e.test_id for e, _ in report.healthy_quarantines] == [entry.test_id]


def test_entry_with_a_red_case_and_a_green_sibling_is_failing_not_flaky():
    """Per-case collapse first: a consistently red case beside a green one fails every run."""
    entry = _q_entry("python", "tests/a/test_file.py::test_p")
    observations = [
        fw.TestObservation("python", f"tests/a/test_file.py::test_p[{name}]", f"r{r}", outcome, f"2026-12-0{r + 1}T00:00:00Z")
        for r in range(5)
        for name, outcome in (("red", "failed"), ("green", "passed"))
    ]
    report = fw.aggregate_observations(
        observations, quarantined_entries=[entry], today=date(2026, 12, 10), min_runs=5,
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
    )
    [(_, st)] = report.active_quarantines
    assert (st.runs, st.passed, st.flaky, st.failed, st.flake_events) == (5, 0, 0, 5, 0)

    retried = [
        fw.TestObservation("python", "tests/a/test_file.py::test_p[retry]", "r0", outcome) for outcome in ("failed", "passed")
    ] + [fw.TestObservation("python", "tests/a/test_file.py::test_p[green]", "r0", "passed")]
    report = fw.aggregate_observations(
        retried, quarantined_entries=[entry], today=date(2026, 12, 10), min_runs=5,
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
    )
    [(_, st)] = report.active_quarantines
    assert (st.runs, st.flaky, st.failed) == (1, 1, 0)


def test_a_test_red_on_one_os_only_is_a_failure_and_a_retry_is_a_flake():
    def seen(test, lane, *outcomes):
        return [
            fw.TestObservation("python", f"tests/a/test_os.py::{test}", f"r{r}", outcome, f"2026-12-0{r + 1}", lane=lane)
            for r in range(5) for outcome in outcomes
        ]

    report = fw.aggregate_observations(
        [*seen("test_posix", "linux", "passed"), *seen("test_posix", "macos", "failed"),
         *seen("test_retried", "linux", "failed", "passed"), *seen("test_retried", "macos", "passed")],
        quarantined_entries=[], today=date(2026, 12, 10),
    )
    assert [s.test_id for s in report.persistent_failures] == ["tests/a/test_os.py::test_posix"]
    assert [s.test_id for s in report.newly_flaky] == ["tests/a/test_os.py::test_retried"]


# ── GitHub Actions artifact collection ──────────────────────────────────────


def test_collect_github_observations_filters_runs_and_extracts_artifact_zips():
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    runs_response = {
        "workflow_runs": [
            # In-scope main push run.
            {
                "id": 1001,
                "status": "completed",
                "conclusion": "success",
                "event": "push",
                "head_branch": "main",
                "head_sha": "sha-1001",
                "created_at": "2026-12-09T10:00:00Z",
            },
            # Out-of-scope: PR run.
            {
                "id": 1002,
                "status": "completed",
                "conclusion": "failure",
                "event": "pull_request",
                "head_branch": "main",
                "head_sha": "sha-1002",
                "created_at": "2026-12-09T11:00:00Z",
            },
            # Out-of-scope: cancelled run.
            {
                "id": 1003,
                "status": "completed",
                "conclusion": "cancelled",
                "event": "push",
                "head_branch": "main",
                "head_sha": "sha-1003",
                "created_at": "2026-12-09T12:00:00Z",
            },
            # Out-of-scope: older than 14-day window.
            {
                "id": 1004,
                "status": "completed",
                "conclusion": "success",
                "event": "push",
                "head_branch": "main",
                "head_sha": "sha-1004",
                "created_at": "2026-11-01T10:00:00Z",
            },
        ]
    }
    artifacts_response = {
        "artifacts": [
            {
                "name": "flake-report-desktop-core-e2e-sha-1001-shard-1",
                "expired": False,
                "archive_download_url": "https://api.github.com/dl/pw",
            },
            {
                "name": "flake-report-python-sha-1001-slice-1",
                "expired": False,
                "archive_download_url": "https://api.github.com/dl/py",
            },
            {
                "name": "review-status-ci-timings",
                "expired": False,
                "archive_download_url": "https://api.github.com/dl/ignored",
            },
            {
                "name": "flake-report-expired",
                "expired": True,
                "archive_download_url": "https://api.github.com/dl/expired",
            },
        ]
    }
    pw_zip = _zip_files({"shard-1.json": json.dumps(_pw_report([("boot-lifecycle.spec.ts", None, "boots", "flaky")]))})
    py_zip = _zip_files(
        {
            "pytest-junit-slice-1.xml": (
                '<testsuites><testsuite tests="1">'
                '<testcase classname="tests.ci.test_demo" name="test_ok"/>'
                "</testsuite></testsuites>"
            )
        }
    )

    api_calls: list[str] = []

    def fake_api_get(path: str, token: str, params=None):
        assert token == "tok"
        api_calls.append(path)
        if path.endswith("/runs"):
            return runs_response
        if path == "/repos/o/r/actions/runs/1001/artifacts":
            return artifacts_response
        if path == "/repos/o/r/actions/runs/1001/jobs":
            return {"jobs": []}
        raise AssertionError(f"unexpected api path: {path}")

    def fake_download(url: str, token: str) -> bytes:
        assert token == "tok"
        return {"https://api.github.com/dl/pw": pw_zip, "https://api.github.com/dl/py": py_zip}[url]

    result = fw.collect_github_observations(
        repo="o/r",
        token="tok",
        workflows=("ci.yaml",),
        branch="main",
        days=14,
        now=now,
        api_get=fake_api_get,
        download_zip=fake_download,
    )
    assert result.complete is True
    assert result.failures == 0
    assert result.reports_parsed == 2
    assert [(o.suite, o.test_id, o.outcome, o.run_id) for o in result.observations] == [
        ("desktop-core-e2e", "apps/desktop/e2e/core/boot-lifecycle.spec.ts::boots", "flaky", "1001"),
        ("python", "tests/ci/test_demo.py::test_ok", "passed", "1001"),
    ]
    assert "/repos/o/r/actions/runs/1002/artifacts" not in api_calls


def test_collect_github_observations_paginates_runs_and_artifacts_with_api_filters():
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    run_queries: list[dict] = []
    art_queries: list[dict] = []

    pw_zip = _zip_files({"s1.json": json.dumps(_pw_report([("boot-lifecycle.spec.ts", None, "boots", "expected")]))})
    py_zip = _zip_files(
        {
            "junit.xml": (
                '<testsuites><testsuite tests="1">'
                '<testcase classname="tests.ci.test_demo" name="test_page2"/>'
                "</testsuite></testsuites>"
            )
        }
    )

    def fake_api_get(path: str, token: str, params=None):
        assert token == "tok"
        params = dict(params or {})
        if path.endswith("/runs"):
            run_queries.append(params)
            if params["page"] == 1:
                # Page 1 filled with PR runs (head_branch == main from forks) — must keep paging.
                return {
                    "total_count": 4,
                    "workflow_runs": [
                        {
                            "id": 2001,
                            "status": "completed",
                            "conclusion": "success",
                            "event": "pull_request",
                            "head_branch": "main",
                            "head_sha": "pr1",
                            "created_at": "2026-12-09T12:00:00Z",
                        },
                        {
                            "id": 2002,
                            "status": "completed",
                            "conclusion": "failure",
                            "event": "pull_request",
                            "head_branch": "main",
                            "head_sha": "pr2",
                            "created_at": "2026-12-09T11:00:00Z",
                        },
                    ],
                }
            if params["page"] == 2:
                return {
                    "total_count": 4,
                    "workflow_runs": [
                        {
                            "id": 2003,
                            "status": "completed",
                            "conclusion": "success",
                            "event": "push",
                            "head_branch": "main",
                            "head_sha": "sha-2003",
                            "created_at": "2026-12-09T10:00:00Z",
                        },
                        {
                            "id": 2004,
                            "status": "completed",
                            "conclusion": "success",
                            "event": "push",
                            "head_branch": "main",
                            "head_sha": "sha-old",
                            "created_at": "2026-11-01T10:00:00Z",
                        },
                    ],
                }
            raise AssertionError("should stop at cutoff without requesting page 3")
        if path == "/repos/o/r/actions/runs/2003/jobs":
            return {"jobs": []}
        if path == "/repos/o/r/actions/runs/2003/artifacts":
            art_queries.append(params)
            if params["page"] == 1:
                return {
                    "total_count": 3,
                    "artifacts": [
                        {"name": "unrelated-1", "expired": False, "archive_download_url": "https://api.github.com/dl/u1"},
                        {
                            "name": "flake-report-desktop-core-e2e-sha-2003",
                            "expired": False,
                            "archive_download_url": "https://api.github.com/dl/pw",
                        },
                    ],
                }
            if params["page"] == 2:
                return {
                    "total_count": 3,
                    "artifacts": [
                        {
                            "name": "flake-report-python-sha-2003",
                            "expired": False,
                            "archive_download_url": "https://api.github.com/dl/py",
                        }
                    ],
                }
        raise AssertionError(f"unexpected api call: {path} {params}")

    def fake_download(url: str, token: str) -> bytes:
        return {"https://api.github.com/dl/pw": pw_zip, "https://api.github.com/dl/py": py_zip}[url]

    result = fw.collect_github_observations(
        repo="o/r",
        token="tok",
        workflows=("ci.yaml",),
        branch="main",
        days=14,
        max_runs_per_workflow=5,
        per_page=2,
        now=now,
        api_get=fake_api_get,
        download_zip=fake_download,
    )
    assert [q["page"] for q in run_queries] == [1, 2]
    assert all(q["branch"] == "main" and q["status"] == "completed" and q["created"].startswith(">=") for q in run_queries)
    assert [q["page"] for q in art_queries] == [1, 2]
    assert [(o.suite, o.test_id, o.run_id) for o in result.observations] == [
        ("desktop-core-e2e", "apps/desktop/e2e/core/boot-lifecycle.spec.ts::boots", "2003"),
        ("python", "tests/ci/test_demo.py::test_page2", "2003"),
    ]


def test_collect_github_observations_download_failure_prevents_auto_close():
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)

    def fake_api_get(path: str, token: str, params=None):
        if path.endswith("/runs"):
            return {
                "workflow_runs": [
                    {
                        "id": 3001,
                        "status": "completed",
                        "conclusion": "success",
                        "event": "push",
                        "head_branch": "main",
                        "head_sha": "sha-3001",
                        "created_at": "2026-12-09T10:00:00Z",
                    }
                ]
            }
        return {
            "artifacts": [
                {
                    "name": "flake-report-python-sha-3001",
                    "expired": False,
                    "archive_download_url": "https://api.github.com/dl/broken",
                }
            ]
        }

    def failing_download(url: str, token: str) -> bytes:
        raise RuntimeError("503 transient outage")

    res = fw.collect_github_observations(
        repo="o/r",
        token="tok",
        workflows=("ci.yaml",),
        now=now,
        api_get=fake_api_get,
        download_zip=failing_download,
    )
    assert res.failures == 1
    assert res.complete is False
    report = fw.aggregate_observations(
        res.observations,
        quarantined_entries=[],
        today=date(2026, 12, 10),
        collection_complete=res.complete,
        collection_failures=res.failures,
    )
    assert report.can_close_existing is False
    assert fw.plan_issue_action([_bot_issue(42)], report) == ("noop", 42)
    assert "auto-close paused" in fw.render_markdown(report)


def test_collect_github_observations_survives_a_run_github_cannot_list():
    """GitHub refuses a big release run's jobs 100 at a time; a run it refuses anyway costs only that run."""
    runs = [{"id": n, "status": "completed", "conclusion": "success", "event": "push", "head_branch": "main",
             "head_sha": f"sha-{n}", "created_at": "2026-12-09T10:00:00Z"} for n in (3201, 3202, 3203)]
    junit = _zip_files({"junit.xml": '<testsuite><testcase classname="tests.ci.test_demo" name="test_ok"/></testsuite>'})

    def fake_api_get(path: str, token: str, params=None):
        if path.endswith("/runs"):
            return {"workflow_runs": runs}
        if "/3202/" in path:
            raise RuntimeError("HTTP Error 502: Bad Gateway")
        if path.endswith("/3201/jobs") and params["per_page"] > 50:
            raise RuntimeError("HTTP Error 502: Bad Gateway")
        return {"jobs": [], "artifacts": [
            {"name": "flake-report-python", "expired": False, "archive_download_url": "https://dl/junit"}]}

    res = fw.collect_github_observations(
        repo="o/r", token="tok", workflows=("ci.yaml",), now=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
        api_get=fake_api_get, download_zip=lambda url, token: junit,
    )
    assert [o.run_id for o in res.observations] == ["3201", "3203"]
    assert res.failures == 1
    assert res.complete is False


def test_collect_github_observations_artifact_without_a_report_prevents_auto_close():
    """A green JUnit report next to a desktop artifact holding no recognisable report is not a clean run."""
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    run = {"id": 3101, "status": "completed", "conclusion": "success", "event": "push",
           "head_branch": "main", "head_sha": "sha-3101", "created_at": "2026-12-09T10:00:00Z"}
    blobs = {
        "https://dl/junit": _zip_files(
            {"junit.xml": '<testsuite><testcase classname="tests.ci.test_demo" name="test_ok"/></testsuite>'}
        ),
        "https://dl/desktop": _zip_files({"desktop-core-e2e-1.json": "{}"}),
    }

    def fake_api_get(path: str, token: str, params=None):
        if path.endswith("/runs"):
            return {"workflow_runs": [run]}
        return {"artifacts": [
            {"name": "flake-report-python-sha-3101", "expired": False, "archive_download_url": "https://dl/junit"},
            {"name": "flake-report-desktop-core-e2e-sha-3101-shard-1", "expired": False,
             "archive_download_url": "https://dl/desktop"},
        ]}

    res = fw.collect_github_observations(
        repo="o/r", token="tok", workflows=("ci.yaml",), now=now,
        api_get=fake_api_get, download_zip=lambda url, token: blobs[url],
    )
    assert [o.test_id for o in res.observations] == ["tests/ci/test_demo.py::test_ok"]
    assert res.failures == 1
    assert res.complete is False


@pytest.mark.parametrize("body, tries", [(TimeoutError("read timed out"), 4), (IncompleteRead(b"{"), 4), (b"<html>", 1)],
                         ids=["stalls", "cut-off", "not-json"])
def test_an_answer_that_breaks_off_is_a_failed_request(monkeypatch, body, tries):
    """The collector skips a run on RuntimeError; anything else ended the whole report."""
    opened = []

    class Response(io.BytesIO):
        def read(self, *_args):
            if isinstance(body, Exception):
                raise body
            return body

    monkeypatch.setattr(github_api.urllib.request, "urlopen", lambda req, timeout: opened.append(req) or Response())
    monkeypatch.setattr(github_api.time, "sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="/repos/o/r/actions/runs/1/jobs"):
        github_api._api_get_json("/repos/o/r/actions/runs/1/jobs", "tok")
    assert len(opened) == tries


def test_a_report_too_big_to_read_is_named_in_the_log(monkeypatch, capsys):
    """Dropped silently, one slice's tests were missing from every run and nothing said why."""
    monkeypatch.setattr("scripts.ci.flake_watchdog.parsers._MAX_MEMBER_BYTES", 10)
    res = fw.parse_artifact_zip_result(_zip_files({"pytest-junit-slice-6.xml": "<testsuite></testsuite>"}), run_id="77")
    assert res.failures == 1
    warning = capsys.readouterr().err
    assert "77" in warning and "pytest-junit-slice-6.xml" in warning


def test_parse_artifact_zip_counts_each_unrecognised_report_next_to_a_valid_one():
    """The desktop shard uploads its blocking and quarantine JSON in one artifact: a bad member
    is a failure even when its sibling parses; an empty `suites` list is still a valid report."""
    ok = json.dumps({"suites": [{"title": "a.spec.ts", "specs": [{"title": "works", "file": "a.spec.ts",
                                                                  "tests": [{"results": [{"status": "passed"}]}]}]}]})
    mixed = fw.parse_artifact_zip_result(
        _zip_files({"desktop-core-e2e-shard-1.json": ok, "desktop-core-e2e-quarantine.json": "{}"}), run_id="1")
    assert (mixed.reports_parsed, mixed.failures) == (1, 1)
    empty = fw.parse_artifact_zip_result(
        _zip_files({"desktop-core-e2e-shard-1.json": ok, "desktop-core-e2e-quarantine.json": '{"suites": []}'}),
        run_id="1")
    assert (empty.reports_parsed, empty.failures) == (2, 0)


@pytest.mark.parametrize(
    "payload, reports_parsed, failures",
    [("{}", 1, 1), ("[]", 1, 1), ('{"suites": {}}', 1, 1), ("not JSON", 1, 1), ('{"suites": []}', 2, 0)],
)
@pytest.mark.parametrize("via_directory", [False, True])
def test_local_playwright_reports_match_artifact_collection_health(tmp_path, payload, reports_parsed, failures, via_directory):
    """Missing telemetry must not look complete when a sibling report is valid."""
    ok = json.dumps(_pw_report([("a.spec.ts", None, "works", "expected")]))
    valid = tmp_path / "ok.json"
    other = tmp_path / "other.json"
    valid.write_text(ok, encoding="utf-8")
    other.write_text(payload, encoding="utf-8")
    if via_directory:
        local = fw.load_reports_from_paths(reports_dir=tmp_path)
    else:
        local = fw.load_reports_from_paths(playwright_files=[valid, other])
    artifact = fw.parse_artifact_zip_result(_zip_files({"ok.json": ok, "other.json": payload}), run_id="1")
    assert (local.reports_parsed, local.failures, local.complete) == (reports_parsed, failures, failures == 0)
    assert (local.reports_parsed, local.failures, local.complete) == (
        artifact.reports_parsed, artifact.failures, artifact.complete
    )
    assert [(o.test_id, o.outcome) for o in local.observations] == [("apps/desktop/e2e/core/a.spec.ts::works", "passed")]


@pytest.mark.parametrize("malformed", [
    {"suites": [None]},
    {"suites": [{"specs": [42]}]},
    {"suites": [{"suites": [True]}]},
    {"suites": [{"specs": 42}]},
    {"suites": [{"suites": {}}]},
    {"suites": [{"specs": [{"title": "broken", "file": "a.spec.ts", "tests": [None]}]}]},
    {"suites": [{"specs": [{"title": "broken", "file": "a.spec.ts", "tests": False}]}]},
    {"suites": [{"specs": [{"title": "broken", "file": "a.spec.ts", "tests": [{"results": 42}]}]}]},
    {"suites": [{"specs": [{"title": "broken", "file": "a.spec.ts", "tests": [{"expectedStatus": "skipped", "results": [None]}]}]}]},
    {"suites": [{"specs": None}]},
    {"suites": [], "errors": True},
])
def test_malformed_nested_playwright_telemetry_keeps_valid_siblings_but_is_incomplete(tmp_path, malformed):
    first = _pw_report([("a.spec.ts", None, "works", "expected")])
    second = _pw_report([("b.spec.ts", None, "still works", "expected")])
    malformed["suites"].extend(second["suites"])
    good = tmp_path / "good.json"
    mixed = tmp_path / "mixed.json"
    good.write_text(json.dumps(first), encoding="utf-8")
    mixed.write_text(json.dumps(malformed), encoding="utf-8")

    artifact = fw.parse_artifact_zip_result(
        _zip_files({"good.json": good.read_text(), "mixed.json": mixed.read_text()}), run_id="1"
    )
    expected = [("apps/desktop/e2e/core/a.spec.ts::works", "passed"),
                ("apps/desktop/e2e/core/b.spec.ts::still works", "passed")]
    for result in (fw.load_reports_from_paths(playwright_files=[good, mixed]),
                   fw.load_reports_from_paths(reports_dir=tmp_path), artifact):
        assert (result.reports_parsed, result.failures, result.complete) == (2, 1, False)
        assert [(o.test_id, o.outcome) for o in result.observations] == expected
    assert [(o.test_id, o.outcome) for o in fw.parse_playwright_json(malformed, run_id="1")] == expected[1:]


def test_local_playwright_invalid_utf8_is_a_collection_failure(tmp_path):
    valid = tmp_path / "ok.json"
    valid.write_text(json.dumps(_pw_report([("a.spec.ts", None, "works", "expected")])), encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    invalid.write_bytes(b"\xff")

    result = fw.load_reports_from_paths(playwright_files=[valid, invalid])

    assert (result.reports_parsed, result.failures, result.complete) == (1, 1, False)
    assert len(result.observations) == 1


@pytest.mark.parametrize("payload, failures", [
    ({"suites": [], "errors": []}, 0),  # what the workflow leaves for a proven all-quarantined shard
    ({"suites": [], "errors": [{"message": "Error: No tests found."}]}, 1),  # a stale title or spec path
    ({"suites": [], "errors": [{"message": "SyntaxError: a.spec.ts: Unexpected token"}]}, 1),
    ({"suites": [], "errors": [{"message": "Error: No tests found."}, {"message": "Error: setup failed"}]}, 2),
])
def test_a_desktop_collection_error_is_missing_telemetry(payload, failures):
    res = fw.parse_artifact_zip_result(_zip_files({"shard.json": json.dumps(payload)}), run_id="1")
    assert (res.reports_parsed, res.failures) == (1, failures)


def test_a_lane_that_uploaded_no_report_prevents_auto_close_and_reports_name_the_tested_commit():
    run = {"id": 3401, "status": "completed", "conclusion": "success", "event": "workflow_dispatch",
           "head_branch": "main", "head_sha": "f" * 40, "created_at": "2026-12-09T10:00:00Z"}
    green = _zip_files({"junit.xml": '<testsuite><testcase classname="tests.ci.test_demo" name="test_ok"/></testsuite>'})
    tested = "a" * 40
    report = {"name": f"flake-report-python-{tested}-slice-1", "expired": False, "archive_download_url": "https://dl/j"}

    def job(conclusion):
        return {"steps": [{"name": "Upload flake telemetry JUnit reports", "conclusion": conclusion}]}

    def collect(*jobs):
        def fake_api_get(path: str, token: str, params=None):
            if path.endswith("/runs"):
                return {"workflow_runs": [run]}
            return {"jobs": list(jobs)} if path.endswith("/jobs") else {"artifacts": [report]}

        return fw.collect_github_observations(
            repo="o/r", token="tok", workflows=("ci.yaml",), now=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
            api_get=fake_api_get, download_zip=lambda url, token: green,
        )

    whole = collect(job("success"), job("skipped"), {"steps": [{"name": "Upload logs", "conclusion": "success"}]})
    assert whole.complete and [(o.head_sha, o.lane) for o in whole.observations] == [(tested, report["name"])]
    short = collect(job("success"), job("success"))
    assert (short.failures, short.complete) == (1, False)
    two_reports_owed = {"steps": job("success")["steps"] * 2}
    assert collect(two_reports_owed).failures == 1
    report["expired"] = True
    assert collect(job("success")).failures == 1


def test_an_observation_report_alone_does_not_stand_in_for_the_blocking_one():
    junit = '<testsuite><testcase classname="tests.ci.test_demo" name="test_ok"/></testsuite>'
    blocking = "pytest-junit-e2e-1.xml"
    for members, count in (([blocking, "pytest-junit-e2e-quarantine.xml"], 1), (["pytest-junit-e2e-quarantine.xml"], 0)):
        res = fw.parse_artifact_zip_result(_zip_files(dict.fromkeys(members, junit)), run_id="1")
        assert (res.reports_parsed, res.blocking_reports) == (len(members), count)


def test_collect_github_observations_truncated_artifact_listing_prevents_auto_close():
    """Past the artifact page bound a run's flake report may be unseen: that is not a clean run."""
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    run = {"id": 3201, "status": "completed", "conclusion": "success", "event": "push",
           "head_branch": "main", "head_sha": "sha-3201", "created_at": "2026-12-09T10:00:00Z"}
    report = {"name": "flake-report-python-sha-3201", "expired": False, "archive_download_url": "https://dl/junit"}
    filler = [{"name": f"coverage-{i}", "expired": False, "archive_download_url": f"https://dl/{i}"} for i in range(99)]
    green = _zip_files({"junit.xml": '<testsuite><testcase classname="tests.ci.test_demo" name="test_ok"/></testsuite>'})

    def fake_api_get(path: str, token: str, params=None):
        if path.endswith("/runs"):
            return {"workflow_runs": [run]}
        return {"artifacts": [report, *filler], "total_count": 100_000}  # every page full, more remain

    res = fw.collect_github_observations(
        repo="o/r", token="tok", workflows=("ci.yaml",), now=now,
        api_get=fake_api_get, download_zip=lambda url, token: green,
    )
    assert res.observations and res.failures == 1
    assert res.complete is False


def test_collect_github_observations_exactly_full_listing_at_the_bound_is_complete():
    """20 full artifact pages whose total_count says that is everything are not a truncated listing."""
    now = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    run = {"id": 3301, "status": "completed", "conclusion": "success", "event": "push",
           "head_branch": "main", "head_sha": "sha-3301", "created_at": "2026-12-09T10:00:00Z"}
    page = [{"name": "flake-report-python-sha-3301", "expired": False, "archive_download_url": "https://dl/junit"},
            *({"name": f"coverage-{i}", "expired": False, "archive_download_url": f"https://dl/{i}"} for i in range(99))]
    green = _zip_files({"junit.xml": '<testsuite><testcase classname="tests.ci.test_demo" name="test_ok"/></testsuite>'})

    def fake_api_get(path: str, token: str, params=None):
        if path.endswith("/runs"):
            return {"workflow_runs": [run], "total_count": 1}
        return {"artifacts": page, "total_count": 2000} if int((params or {}).get("page", 1)) <= 20 else {"artifacts": []}

    res = fw.collect_github_observations(
        repo="o/r", token="tok", workflows=("ci.yaml",), now=now,
        api_get=fake_api_get, download_zip=lambda url, token: green,
    )
    assert res.failures == 0
    assert res.complete is True


# ── Single rolling GitHub issue lifecycle ───────────────────────────────────


def _bot_issue(
    number: int,
    *,
    title: str = fw.ISSUE_TITLE,
    body: str = f"{fw.ISSUE_MARKER}\nreport",
    login: str = "github-actions[bot]",
    created_at: str = "2026-12-08T00:00:00Z",
    extra: dict | None = None,
) -> dict:
    doc = {
        "number": number,
        "title": title,
        "body": body,
        "user": {"login": login},
        "created_at": created_at,
    }
    if extra:
        doc.update(extra)
    return doc


def _sample_report(
    *,
    needs_attention: bool,
    runs_analyzed: int = 10,
    observations_count: int = 10,
    collection_complete: bool = True,
    collection_failures: int = 0,
    expired: tuple = (),
) -> fw.FlakeReport:
    flaky = (
        (fw.TestFlakeStats("python", "tests/a/test_x.py::test_f", 10, 9, 1, 0, 1, 0.1, False, False),)
        if needs_attention and not expired
        else ()
    )
    return fw.FlakeReport(
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
        as_of=date(2026, 12, 10),
        threshold=0.02,
        min_runs=5,
        runs_analyzed=runs_analyzed,
        observations_count=observations_count,
        newly_flaky=flaky,
        persistent_failures=(),
        expired_quarantines=expired,
        healthy_quarantines=(),
        active_quarantines=expired,
        collection_complete=collection_complete,
        collection_failures=collection_failures,
    )


def test_find_rolling_issue_requires_bot_author_and_marker():
    spoofed_title_and_marker = _bot_issue(
        999,
        login="external-attacker",
        created_at="2026-12-10T08:00:00Z",
    )
    bot_without_marker = _bot_issue(
        888,
        body="unrelated bot issue without hidden marker",
        created_at="2026-12-10T07:00:00Z",
    )
    bot_pr = _bot_issue(
        777,
        created_at="2026-12-10T06:00:00Z",
        extra={"pull_request": {}},
    )
    genuine = _bot_issue(42, created_at="2026-12-01T00:00:00Z")

    assert fw.find_rolling_issue([spoofed_title_and_marker, bot_without_marker, bot_pr]) is None
    assert fw.find_rolling_issue([spoofed_title_and_marker, bot_without_marker, bot_pr, genuine]) == 42

    # Rendered Markdown always embeds the hidden marker on line 1 (survives body truncation).
    md = fw.render_markdown(_sample_report(needs_attention=True))
    assert md.splitlines()[0] == fw.ISSUE_MARKER


def test_missing_or_failed_reports_never_close_existing_rolling_issue():
    existing = [_bot_issue(42)]

    # Zero collected observations -> leave existing issue open (noop, not close).
    empty_report = _sample_report(
        needs_attention=False, runs_analyzed=0, observations_count=0, collection_complete=False
    )
    assert empty_report.can_close_existing is False
    assert fw.plan_issue_action(existing, empty_report) == ("noop", 42)

    # Partial download failures even with some observations -> never auto-close.
    partial_failure = _sample_report(
        needs_attention=False,
        runs_analyzed=5,
        observations_count=20,
        collection_complete=False,
        collection_failures=1,
    )
    assert partial_failure.can_close_existing is False
    assert fw.plan_issue_action(existing, partial_failure) == ("noop", 42)

    # Expired quarantines still trigger update even when zero run reports were collected.
    expired_entry = _q_entry(
        "python",
        "tests/a/test_x.py::test_f",
        quarantined_at=date(2026, 11, 20),
        expires_at=date(2026, 12, 4),
    )
    expired_only = _sample_report(
        needs_attention=True,
        runs_analyzed=0,
        observations_count=0,
        collection_complete=False,
        expired=((expired_entry, None),),
    )
    assert fw.plan_issue_action(existing, expired_only) == ("update", 42)


def test_sync_rolling_issue_paginates_bot_issues_to_find_older_report():
    requested_pages: list[int] = []
    writes: list[tuple[tuple[str, ...], dict | None]] = []

    def fake_gh(*args: str, body=None):
        if len(args) == 1 and "issues?" in args[0]:
            parsed = urllib.parse.parse_qs(urllib.parse.urlsplit(args[0]).query)
            assert parsed["creator"] == ["github-actions[bot]"]
            page = int(parsed["page"][0])
            requested_pages.append(page)
            if page == 1:
                return [
                    _bot_issue(101, title="[other-bot] alert 1", body="other"),
                    _bot_issue(102, title="[other-bot] alert 2", body="other"),
                ]
            if page == 2:
                return [_bot_issue(42, created_at="2026-11-01T00:00:00Z")]
            return []
        writes.append((args, body))
        return {"number": 42}

    noisy = _sample_report(needs_attention=True)
    action, num = fw.sync_rolling_issue(
        repo="o/r", report=noisy, body=f"{fw.ISSUE_MARKER}\nupdated", gh_api=fake_gh, per_page=2
    )
    assert requested_pages == [1, 2]
    assert (action, num) == ("update", 42)
    assert writes == [(("repos/o/r/issues/42", "-X", "PATCH"), {"title": fw.ISSUE_TITLE, "body": f"{fw.ISSUE_MARKER}\nupdated"})]


def test_sync_rolling_issue_creates_updates_closes_and_respects_dry_run():
    calls: list[tuple[tuple[str, ...], dict | None]] = []

    def make_gh(existing: list[dict]):
        def _gh(*args: str, body=None):
            calls.append((args, body))
            if len(args) == 1 and "issues?" in args[0]:
                return existing
            return {"number": 77}
        return _gh

    noisy = _sample_report(needs_attention=True)
    clean = _sample_report(needs_attention=False)
    empty = _sample_report(needs_attention=False, runs_analyzed=0, observations_count=0, collection_complete=False)

    # 1. No owned open issue (ignores spoofed non-bot issues, PRs, and missing-marker issues) -> creates one.
    unrelated = [
        _bot_issue(5, title="Re: [flake-watchdog] discussion"),
        _bot_issue(6, extra={"pull_request": {}}),
        _bot_issue(7, login="random-user"),
    ]
    action, num = fw.sync_rolling_issue(repo="o/r", report=noisy, body="body", gh_api=make_gh(unrelated))
    assert (action, num) == ("create", 77)
    assert calls[-1][0] == ("repos/o/r/issues", "-X", "POST")

    # 2. Existing bot-owned open issue + needs attention -> updates body in-place via PATCH.
    calls.clear()
    existing = [_bot_issue(42)]
    action, num = fw.sync_rolling_issue(repo="o/r", report=noisy, body="updated", gh_api=make_gh(existing))
    assert (action, num) == ("update", 42)
    assert calls[-1][0] == ("repos/o/r/issues/42", "-X", "PATCH")
    assert calls[-1][1] == {"title": fw.ISSUE_TITLE, "body": "updated"}

    # 3. Existing open issue + clean usable telemetry -> closes issue via PATCH.
    calls.clear()
    action, num = fw.sync_rolling_issue(repo="o/r", report=clean, body="all clear", gh_api=make_gh(existing))
    assert (action, num) == ("close", 42)
    assert calls[-1][1] == {"title": fw.ISSUE_TITLE, "body": "all clear", "state": "closed"}

    # 4. Existing open issue + missing telemetry -> noop (0 writes; leaves issue open).
    calls.clear()
    action, num = fw.sync_rolling_issue(repo="o/r", report=empty, body="no data", gh_api=make_gh(existing))
    assert (action, num) == ("noop", 42)
    assert len(calls) == 1

    # 5. No open issue + all clear -> noop (only 1 GET call, 0 writes).
    calls.clear()
    action, num = fw.sync_rolling_issue(repo="o/r", report=clean, body="all clear", gh_api=make_gh([]))
    assert (action, num) == ("noop", None)
    assert len(calls) == 1

    # 6. Dry-run never writes.
    calls.clear()
    action, num = fw.sync_rolling_issue(repo="o/r", report=noisy, body="body", dry_run=True, gh_api=make_gh(existing))
    assert (action, num) == ("update", 42)
    assert len(calls) == 1


@pytest.mark.platforms("posix")
def test_cli_dry_run_aggregates_local_reports_and_keeps_token_out_of_argv(tmp_path):
    reports = tmp_path / "reports"
    for i in range(5):
        run_dir = reports / f"run-{i}"
        run_dir.mkdir(parents=True)
        status = "unexpected" if i == 2 else "expected"
        (run_dir / "pw.json").write_text(
            json.dumps(_pw_report([("packaged-smoke.spec.ts", None, "boots", status)])),
            encoding="utf-8",
        )

    manifest = tmp_path / "quarantined_tests.json"
    manifest.write_text(json.dumps({"schema": 1, "entries": []}), encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls_log = tmp_path / "gh-calls.jsonl"
    gh_stub = bin_dir / "gh"
    gh_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'with open(os.environ["STUB_CALLS"], "a", encoding="utf-8") as fh:\n'
        '    fh.write(json.dumps({"argv": sys.argv[1:], "token": os.environ.get("GH_TOKEN")}) + "\\n")\n'
        'print("[]")\n',
        encoding="utf-8",
    )
    gh_stub.chmod(0o755)

    json_out = tmp_path / "report.json"
    summary_out = tmp_path / "summary.md"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GH_TOKEN": "ghs_test_secret_token",
        "STUB_CALLS": str(calls_log),
    }
    proc = subprocess.run(
        [
            sys.executable, "-m", "scripts.ci.flake_watchdog",
            "--root", str(tmp_path),
            "--manifest", str(manifest),
            "--reports-dir", str(reports),
            "--repo", "NousResearch/hermes-agent",
            "--today", "2026-12-10",
            "--json-out", str(json_out),
            "--summary-out", str(summary_out),
            "--update-issue",
            "--dry-run",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[dry run] rolling issue action: create" in proc.stdout
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["runs_analyzed"] == 5
    assert data["newly_flaky"][0]["test_id"] == "apps/desktop/e2e/core/packaged-smoke.spec.ts::boots"
    assert data["newly_flaky"][0]["flake_rate"] == pytest.approx(0.2)
    assert "Newly Flaky Tests Above 2.0%" in summary_out.read_text(encoding="utf-8")

    # Only read call to list open issues; token stays in env, never argv.
    recorded = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
    assert len(recorded) == 1
    assert recorded[0]["token"] == "ghs_test_secret_token"
    assert all("ghs_test_secret_token" not in arg for arg in recorded[0]["argv"])
