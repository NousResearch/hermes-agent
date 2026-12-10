"""Behavior-contract tests for scripts/ci/flake_watchdog.py."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from scripts.ci import flake_watchdog as fw
from scripts.ci.test_quarantine import QuarantineEntry

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ci" / "flake_watchdog.py"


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
        raise AssertionError(f"unexpected api path: {path}")

    def fake_download(url: str, token: str) -> bytes:
        assert token == "tok"
        return {"https://api.github.com/dl/pw": pw_zip, "https://api.github.com/dl/py": py_zip}[url]

    obs = fw.collect_github_observations(
        repo="o/r",
        token="tok",
        workflows=("ci.yaml",),
        branch="main",
        days=14,
        now=now,
        api_get=fake_api_get,
        download_zip=fake_download,
    )
    assert [(o.suite, o.test_id, o.outcome, o.run_id) for o in obs] == [
        ("desktop-core-e2e", "apps/desktop/e2e/core/boot-lifecycle.spec.ts::boots", "flaky", "1001"),
        ("python", "tests/ci/test_demo.py::test_ok", "passed", "1001"),
    ]
    assert "/repos/o/r/actions/runs/1002/artifacts" not in api_calls


# ── Single rolling GitHub issue lifecycle ───────────────────────────────────


def _empty_report(*, needs_attention: bool) -> fw.FlakeReport:
    flaky = (
        (fw.TestFlakeStats("python", "tests/a/test_x.py::test_f", 10, 9, 1, 0, 1, 0.1, False, False),)
        if needs_attention
        else ()
    )
    return fw.FlakeReport(
        generated_at=datetime(2026, 12, 10, 8, 15, tzinfo=UTC),
        as_of=date(2026, 12, 10),
        threshold=0.02,
        min_runs=5,
        runs_analyzed=10,
        observations_count=10,
        newly_flaky=flaky,
        persistent_failures=(),
        expired_quarantines=(),
        healthy_quarantines=(),
        active_quarantines=(),
    )


def test_sync_rolling_issue_creates_updates_closes_and_respects_dry_run():
    calls: list[tuple[tuple[str, ...], dict | None]] = []

    def make_gh(existing: list[dict]):
        def _gh(*args: str, body=None):
            calls.append((args, body))
            if len(args) == 1 and "issues?state=open" in args[0]:
                return existing
            return {"number": 77}
        return _gh

    noisy = _empty_report(needs_attention=True)
    clean = _empty_report(needs_attention=False)

    # 1. No open issue (ignores PRs and mid-title mentions) + needs attention -> creates one.
    unrelated = [
        {"number": 5, "title": "Re: [flake-watchdog] discussion", "created_at": "2026-12-09T00:00:00Z"},
        {"number": 6, "title": fw.ISSUE_TITLE, "pull_request": {}, "created_at": "2026-12-09T00:00:00Z"},
    ]
    action, num = fw.sync_rolling_issue(repo="o/r", report=noisy, body="body", gh_api=make_gh(unrelated))
    assert (action, num) == ("create", 77)
    assert calls[-1][0] == ("repos/o/r/issues", "-X", "POST")

    # 2. Existing open issue + needs attention -> updates body in-place via PATCH.
    calls.clear()
    existing = [{"number": 42, "title": fw.ISSUE_TITLE, "created_at": "2026-12-08T00:00:00Z"}]
    action, num = fw.sync_rolling_issue(repo="o/r", report=noisy, body="updated", gh_api=make_gh(existing))
    assert (action, num) == ("update", 42)
    assert calls[-1][0] == ("repos/o/r/issues/42", "-X", "PATCH")
    assert calls[-1][1] == {"title": fw.ISSUE_TITLE, "body": "updated"}

    # 3. Existing open issue + all clear -> closes issue via PATCH.
    calls.clear()
    action, num = fw.sync_rolling_issue(repo="o/r", report=clean, body="all clear", gh_api=make_gh(existing))
    assert (action, num) == ("close", 42)
    assert calls[-1][1] == {"title": fw.ISSUE_TITLE, "body": "all clear", "state": "closed"}

    # 4. No open issue + all clear -> noop (only 1 GET call, 0 writes).
    calls.clear()
    action, num = fw.sync_rolling_issue(repo="o/r", report=clean, body="all clear", gh_api=make_gh([]))
    assert (action, num) == ("noop", None)
    assert len(calls) == 1

    # 5. Dry-run never writes.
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
            sys.executable, str(SCRIPT),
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
