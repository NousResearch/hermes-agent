"""Behavior-contract tests for test-level quarantine manifest, SLA guard, and runner split."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

import pytest
from defusedxml import ElementTree as SafeET
from ruamel.yaml import YAML

from hermes_platform.resolver import locate_command
from scripts.ci import junit_collector
from scripts.ci import test_quarantine as tq
from scripts.ci.flake_watchdog.models import ARTIFACT_PREFIX, UPLOAD_STEP_RE
from scripts.ci.flake_watchdog.parsers import parse_artifact_zip_result
from scripts.run_tests.quarantine import apply_quarantine_selection
from tests.ci import _gha_expr as gha

REPO = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = REPO / "scripts" / "ci" / "check_quarantine_manifest.py"
CLI_SCRIPT = REPO / "scripts" / "ci" / "test_quarantine.py"
E2E_WORKFLOW = REPO / ".github" / "workflows" / "e2e-desktop-core.yml"
TESTS_WORKFLOW = REPO / ".github" / "workflows" / "tests.yml"
TESTS_OS_WORKFLOW = REPO / ".github" / "workflows" / "tests-os.yml"
REPO_GUARDS_WORKFLOW = REPO / ".github" / "workflows" / "repo-guards.yml"
WATCHDOG_WORKFLOW = REPO / ".github" / "workflows" / "flake-watchdog.yml"


def _valid_entry(**overrides) -> dict:
    base = {
        "suite": "python",
        "test_id": "tests/sample/test_demo.py::test_flaky",
        "issue": "https://github.com/NousResearch/hermes-agent/issues/4242",
        "owner": "@alice",
        "reason": "Intermittent port bind race on shared runner",
        "quarantined_at": "2026-12-01",
        "expires_at": "2026-12-14",
    }
    return {**base, **overrides}


def _zip(report: Path) -> bytes:
    """What the upload step makes of *report*."""
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as archive:
        archive.write(report, report.name)
    return blob.getvalue()


def _seed_test_files(root: Path) -> None:
    (root / "tests/sample").mkdir(parents=True, exist_ok=True)
    (root / "tests/sample/test_demo.py").write_text("def test_flaky():\n    pass\n", encoding="utf-8")
    (root / "apps/desktop/e2e/core").mkdir(parents=True, exist_ok=True)
    (root / "apps/desktop/e2e/core/packaged-smoke.spec.ts").write_text("", encoding="utf-8")
    (root / "apps/desktop/e2e/core/webapp-gateway-attach.spec.ts").write_text("", encoding="utf-8")


# ── Committed manifest & schema validation ──────────────────────────────────


def test_empty_manifest_validates_cleanly_with_no_filters(tmp_path):
    manifest = tmp_path / "quarantined_tests.json"
    manifest.write_text(json.dumps({"schema": 1, "entries": []}), encoding="utf-8")
    report = tq.validate_manifest(manifest, repo_root=tmp_path, today=date(2026, 12, 10))
    assert report.ok(fail_on_expired=True)
    assert report.entries == ()
    assert tq.playwright_blocking_args(report.entries) == []
    assert tq.playwright_quarantine_args(report.entries) == []
    assert tq.select_python_files([], tmp_path, report.entries, "only") == ([], [])


@pytest.mark.parametrize(
    ("raw", "expected_fragment"),
    [
        ([], "manifest root must be a JSON object"),
        ({"schema": 2, "entries": []}, "unsupported manifest schema"),
        ({"schema": True, "entries": []}, "unsupported manifest schema"),
        ({"schema": 1, "entries": [], "extra": 1}, "unknown key"),
        ({"schema": 1, "entries": "nope"}, "must be a JSON array"),
        ({"schema": 1, "entries": ["not-an-obj"]}, "expected JSON object"),
        (
            {"schema": 1, "entries": [{k: v for k, v in _valid_entry().items() if k != "owner"}]},
            "missing required field(s): owner",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(unexpected="x")]},
            "unknown field(s): unexpected",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(suite="unknown-suite")]},
            "unsupported suite",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(issue="not-an-issue")]},
            "'issue' must be a GitHub issue",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(issue=True)]},
            "'issue' must be a GitHub issue",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(owner="not a handle!")]},
            "'owner' must be a GitHub handle",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(reason="   ")]},
            "'reason' must be a non-empty string",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(quarantined_at="12/01/2026")]},
            "must be an ISO date",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(expires_at="2026-02-30")]},
            "invalid 'expires_at' date",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(quarantined_at="2026-12-10", expires_at="2026-12-09")]},
            "precedes 'quarantined_at'",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(quarantined_at="2026-12-01", expires_at="2026-12-20")]},
            "exceeds maximum SLA of 14 days",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(quarantined_at="2027-01-01", expires_at="2027-01-15")]},
            "'quarantined_at' cannot be in the future",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(test_id="tests/../escape.py")]},
            "safe repo-relative path",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(test_id="tests\\sample\\test_demo.py")]},
            "must use forward slashes",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(test_id="tests/sample/test_demo.py::")]},
            "empty selector",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(test_id="apps/desktop/e2e/core/packaged-smoke.spec.ts")]},
            "python test_id must start with 'tests/'",
        ),
        (
            {
                "schema": 1,
                "entries": [
                    _valid_entry(suite="desktop-core-e2e", test_id="tests/sample/test_demo.py"),
                ],
            },
            "desktop-core-e2e test_id must start with 'apps/desktop/e2e/core/'",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(test_id="tests/sample/test_demo.py")]},
            "must name one test",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(test_id="tests/sample/test_demo.py::TestSuite")]},
            "must end in a test function",
        ),
        (
            {
                "schema": 1,
                "entries": [
                    _valid_entry(suite="desktop-core-e2e", test_id="apps/desktop/e2e/core/packaged-smoke.spec.ts"),
                ],
            },
            "must name one test",
        ),
        (
            {"schema": 1, "entries": [_valid_entry(), _valid_entry()]},
            "duplicate quarantine entry",
        ),
    ],
)
def test_schema_validation_rejects_malformed_or_excessive_ttl_entries(tmp_path, raw, expected_fragment):
    _seed_test_files(tmp_path)
    report = tq.validate_manifest_data(raw, repo_root=tmp_path, today=date(2026, 12, 10))
    assert not report.ok(fail_on_expired=True)
    assert any(expected_fragment in err for err in report.schema_errors), report.schema_errors


def test_validation_rejects_deleted_files_and_enforces_expiry_sla(tmp_path):
    _seed_test_files(tmp_path)
    active = _valid_entry(quarantined_at="2026-12-01", expires_at="2026-12-15", issue=9876)
    missing = _valid_entry(
        suite="desktop-core-e2e",
        test_id="apps/desktop/e2e/core/deleted-test.spec.ts::gone",
        quarantined_at="2026-12-01",
        expires_at="2026-12-15",
        issue="#9877",
    )

    # Missing file always fails, even before expiry.
    with_stale = tq.validate_manifest_data(
        {"schema": 1, "entries": [active, missing]}, repo_root=tmp_path, today=date(2026, 12, 10)
    )
    assert not with_stale.ok(fail_on_expired=False)
    assert len(with_stale.missing_files) == 1
    assert "deleted-test.spec.ts" in with_stale.missing_files[0]

    # Fourteen days, Dec 1 to 14, pass; the expiry date itself fails the SLA unless --allow-expired.
    manifest_raw = {"schema": 1, "entries": [active]}
    last_day = tq.validate_manifest_data(manifest_raw, repo_root=tmp_path, today=date(2026, 12, 14))
    assert last_day.ok(fail_on_expired=True)
    assert last_day.entries[0].issue == "#9876"

    past_deadline = tq.validate_manifest_data(manifest_raw, repo_root=tmp_path, today=date(2026, 12, 15))
    assert not past_deadline.ok(fail_on_expired=True)
    assert past_deadline.ok(fail_on_expired=False)
    assert len(past_deadline.expired_entries) == 1


def test_repo_guard_script_reports_errors_and_publishes_review_status(tmp_path):
    _seed_test_files(tmp_path)
    manifest = tmp_path / tq.DEFAULT_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"schema": 1, "entries": [_valid_entry(quarantined_at="2026-12-01", expires_at="2026-12-10")]}),
        encoding="utf-8",
    )

    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    gh_out = tmp_path / "gh-output"
    env = {**os.environ, "RUNNER_TEMP": str(runner_temp), "GITHUB_OUTPUT": str(gh_out)}

    # Before expiry -> green, empty review_status.
    ok_proc = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--root", str(tmp_path), "--today", "2026-12-09"],
        capture_output=True, text=True, env=env, timeout=30, check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr
    artifact = runner_temp / "review-status/quarantine-manifest/review-status.json"
    assert json.loads(artifact.read_text(encoding="utf-8").removeprefix("review_status=")) == []

    # Past expiry -> red, ::error:: annotation, action_required review_status.
    bad_proc = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--root", str(tmp_path), "--today", "2026-12-12"],
        capture_output=True, text=True, env=env, timeout=30, check=False,
    )
    assert bad_proc.returncode == 1
    assert "::error::[expired]" in bad_proc.stdout
    assert "2d overdue" in bad_proc.stdout
    status = json.loads(artifact.read_text(encoding="utf-8").removeprefix("review_status="))
    assert status[0]["source"] == "test quarantine"
    assert status[0]["results"][0]["kind"] == "action_required"

    # With --allow-expired -> exit 0 + ::warning:: annotation.
    warn_proc = subprocess.run(
        [
            sys.executable, str(CHECK_SCRIPT), "--root", str(tmp_path),
            "--today", "2026-12-12", "--allow-expired",
        ],
        capture_output=True, text=True, env=env, timeout=30, check=False,
    )
    assert warn_proc.returncode == 0
    assert "::warning::Quarantined test" in warn_proc.stdout


# ── Playwright filter generation & precision ────────────────────────────────


def test_playwright_filters_empty_manifest_produce_no_extra_args():
    assert tq.playwright_blocking_args([]) == []
    assert tq.playwright_quarantine_args([]) == []


def _playwright_regex(arg: str) -> re.Pattern[str]:
    """Compile a ``--grep`` value as Playwright 1.65 does: ``/body/flags`` as written, else ``new RegExp(arg, "gi")``."""
    literal = re.fullmatch(r"/(.*)/([gi]*)", arg)
    if literal:
        return re.compile(literal[1], re.IGNORECASE if "i" in literal[2] else 0)
    return re.compile(arg, re.IGNORECASE)


def test_playwright_filters_isolate_exact_tests_and_avoid_sibling_file_collisions(tmp_path):
    _seed_test_files(tmp_path)
    raw = {
        "schema": 1,
        "entries": [
            _valid_entry(
                suite="desktop-core-e2e",
                test_id="apps/desktop/e2e/core/packaged-smoke.spec.ts::packaged binary boots",
            ),
            _valid_entry(
                suite="desktop-core-e2e",
                test_id=(
                    "apps/desktop/e2e/core/webapp-gateway-attach.spec.ts"
                    "::Suite (v2) › signing out [auth] costs $0.00?"
                ),
            ),
            # Python entries must not leak into Playwright args.
            _valid_entry(suite="python", test_id="tests/sample/test_demo.py::test_flaky"),
        ],
    }
    report = tq.validate_manifest_data(raw, repo_root=tmp_path, today=date(2026, 12, 10))
    assert report.ok()

    blocking = tq.playwright_blocking_args(report.entries)
    assert len(blocking) == 2 and blocking[0] == "--grep-invert"
    regex = _playwright_regex(blocking[1])

    # An entry matches its own file but NOT hyphen-prefixed sibling files.
    assert regex.search(" packaged-smoke.spec.ts packaged binary boots")
    assert not regex.search(" my-packaged-smoke.spec.ts packaged binary boots")
    assert not regex.search(" Packaged-Smoke.spec.ts packaged binary boots")

    # Test-level entry matches its exact title (with regex metacharacters) and NOT sibling tests.
    assert regex.search(" webapp-gateway-attach.spec.ts Suite (v2) signing out [auth] costs $0.00?")
    assert regex.search(" webapp-gateway-attach.spec.ts Suite (v2) signing out [auth] costs $0.00? @slow")
    assert not regex.search(" webapp-gateway-attach.spec.ts the gateway serves the Webapp")
    assert not regex.search(" webapp-gateway-attach.spec.ts Suite (v2) signing out [auth] costs $0.00? extra")
    assert not regex.search(" webapp-gateway-attach.spec.ts Other Suite (v2) signing out [auth] costs $0.00?")
    assert not regex.search(" webapp-gateway-attach.spec.ts Suite (v2) Signing Out [auth] costs $0.00?")

    # Quarantine pass args narrow file loading to ONLY the quarantined spec files + --grep.
    quarantine = tq.playwright_quarantine_args(report.entries)
    assert quarantine[:2] == ["--grep", blocking[1]]
    assert quarantine[2:] == [
        "e2e/core/packaged-smoke.spec.ts",
        "e2e/core/webapp-gateway-attach.spec.ts",
    ]


# ── Python nodeid matching & runner integration ─────────────────────────────


@pytest.mark.parametrize(
    ("pattern", "nodeid", "expected"),
    [
        ("tests/a/test_x.py", "tests/a/test_x.py::test_one", False),
        ("tests/a/test_x.py::test_fn", "tests/a/test_x.py::test_fn", True),
        ("tests/a/test_x.py::test_fn", "tests/a/test_x.py::test_fn[case1]", True),
        ("tests/a/test_x.py::test_fn", "tests/a/test_x.py::test_fn_other", False),
        ("tests/a/test_x.py::test_fn[case1]", "tests/a/test_x.py::test_fn[case1]", True),
        ("tests/a/test_x.py::test_fn[case1]", "tests/a/test_x.py::test_fn[case2]", False),
        ("tests/a/test_x.py::TestSuite", "tests/a/test_x.py::TestSuite::test_a", False),
        ("tests/a/test_x.py::TestSuite::test_a", "tests/a/test_x.py::TestSuite::test_b", False),
        ("tests/a/test_x.py::test_fn", "tests\\a\\test_x.py::test_fn", True),
        (r"tests/a/test_x.py::test_fn[a\b]", r"tests/a/test_x.py::test_fn[a\b]", True),
        (r"tests/a/test_x.py::test_fn[a\b]", "tests/a/test_x.py::test_fn[a/b]", False),
    ],
)
def test_python_nodeid_matching_precision(pattern, nodeid, expected):
    assert tq.match_python_nodeid(nodeid, pattern) is expected


def _build_mini_runner_repo(tmp_path: Path) -> Path:
    """Copy the parallel test runner + quarantine helpers into a fast temp checkout."""
    root = tmp_path / "mini-repo"
    (root / "scripts" / "ci").mkdir(parents=True)
    (root / "tests" / "_fixtures").mkdir(parents=True)
    real = REPO / "scripts"
    for name in (
        "run_tests_parallel.py",
        "run_tests_launch.py",
        "run_tests_fork_child.py",
        "run_tests_pooled.py",
    ):
        shutil.copy2(real / name, root / "scripts" / name)
    shutil.copytree(real / "run_tests", root / "scripts/run_tests", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("list_os_marked_tests.py", "test_quarantine.py", "junit_collector.py"):
        shutil.copy2(real / "ci" / name, root / "scripts" / "ci" / name)
    (root / "scripts" / "__init__.py").write_text("", encoding="utf-8")
    (root / "scripts" / "ci" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "_fixtures" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(REPO / "tests/_fixtures/quarantine_hooks.py", root / "tests/_fixtures/quarantine_hooks.py")
    shutil.copy2(REPO / "tests/_fixtures/pooled_hooks.py", root / "tests/_fixtures/pooled_hooks.py")
    (root / "tests" / "conftest.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
        "from tests._fixtures.pooled_hooks import (\n"
        "    flush_pooled_report, maybe_shuffle_items, record_collected_items,\n"
        "    record_collectreport, record_logreport,\n"
        ")\n"
        "from tests._fixtures.quarantine_hooks import apply_quarantine_filter\n\n"
        "import pytest\n"
        "@pytest.hookimpl(trylast=True)\n"
        "def pytest_collection_modifyitems(config, items):\n"
        "    apply_quarantine_filter(config, items)\n"
        "    maybe_shuffle_items(items)\n"
        "    record_collected_items(items)\n\n"
        "def pytest_runtest_logreport(report):\n"
        "    record_logreport(report)\n\n"
        "def pytest_collectreport(report):\n"
        "    record_collectreport(report)\n\n"
        "def pytest_sessionfinish(session, exitstatus):\n"
        "    flush_pooled_report()\n",
        encoding="utf-8",
    )
    return root


@pytest.mark.parametrize("broken, content, missing, mode", [
    ("tests/test_broken.py", "def test_hangs():\n    __import__('time').sleep(90)\n", 1, "--no-pooled"),
    ("tests/sub/conftest.py", "raise ImportError('build failed with 1 error')\n", 1, "--no-pooled"),
    ("tests/sub/conftest.py", "raise ImportError('build failed with 1 error')\n", 1, "--pooled"),
    ("tests/test_broken.py", "def test_dies():\n    __import__('os')._exit(23)\n", 1, "--no-pooled"),
    ("tests/test_broken.py", "def test_fails():\n    assert False\n", 0, "--no-pooled"),
    ("tests/test_broken.py", "def test_fails():\n    assert False\n", 0, "--pooled"),
], ids=["hangs", "unloadable-conftest", "unloadable-conftest-pooled", "dies-silently", "reports-its-failure",
        "reports-its-failure-pooled"])
def test_a_file_that_never_finished_is_missing_telemetry(tmp_path, broken, content, missing, mode):
    """Its healthy sibling's results must not make the merged report look complete."""
    root = _build_mini_runner_repo(tmp_path)
    (root / "tests/sub").mkdir()
    (root / "tests/sub/test_below.py").write_text("def test_below():\n    pass\n", encoding="utf-8")
    (root / "tests/test_healthy.py").write_text("def test_healthy():\n    pass\n", encoding="utf-8")
    (root / broken).write_text(content, encoding="utf-8")
    report = tmp_path / "report.xml"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_TEST_")} | {
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    run = subprocess.run(
        [sys.executable, str(root / "scripts/run_tests_parallel.py"), "-j", "2", "--file-retries", "0",
         "--file-timeout", "8", mode, "--junit-xml", str(report), "tests/", "--", "-qq"],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    collected = parse_artifact_zip_result(_zip(report), run_id="1")
    assert (collected.reports_parsed, collected.failures) == (1, missing)
    assert "tests/test_healthy.py::test_healthy" in {o.test_id for o in collected.observations}


@pytest.mark.parametrize("pooled", [False, True])
def test_python_runner_splits_blocking_and_quarantine_and_writes_junit(tmp_path, pooled):
    root = _build_mini_runner_repo(tmp_path)
    # Exercise the per-chunk collector as well as the pooled path.
    (root / "scripts/run_tests_slice_weights.json").write_text(
        json.dumps({"tests/test_mixed.py": 512}), encoding="utf-8",
    )
    (root / "tests" / "test_mixed.py").write_text(
        "def test_healthy_sibling():\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_second_sibling():\n"
        "    assert True\n\n"
        "def test_known_flaky():\n"
        "    assert False, 'known flaky failure'\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_other.py").write_text(
        "def test_other_healthy():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    manifest = root / tq.DEFAULT_MANIFEST
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "entries": [
                    _valid_entry(
                        suite="python",
                        test_id="tests/test_mixed.py::test_known_flaky",
                    )
                ],
            }
        ),
        encoding="utf-8",
    )

    runner = root / "scripts" / "run_tests_parallel.py"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("HERMES_TEST_")
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    pooled_flag = ["--pooled"] if pooled else ["--no-pooled", "--split-over", "300"]

    # 1. Blocking pass (--quarantine-mode exclude): deselects test_known_flaky,
    #    keeps every healthy sibling blocking.
    blocking_junit = tmp_path / f"blocking-{pooled}.xml"
    blocking = subprocess.run(
        [
            sys.executable, str(runner), "-j", "2", "--file-retries", "0",
            *pooled_flag, "--quarantine-mode", "exclude",
            "--junit-xml", str(blocking_junit), "tests/",
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert blocking.returncode == 0, blocking.stdout + blocking.stderr
    if not pooled:
        assert "runs as 2 parallel chunks" in blocking.stdout
    assert "3 tests passed, 0 failed" in blocking.stdout
    xml_root = SafeET.fromstring(blocking_junit.read_text(encoding="utf-8"))
    case_names = sorted(el.attrib["name"] for el in xml_root.iter("testcase"))
    assert case_names == ["test_healthy_sibling", "test_other_healthy", "test_second_sibling"]

    # 2. Quarantine pass (--quarantine-mode only): runs ONLY test_known_flaky -> fails as expected,
    #    and writes JUnit XML with only that test without writing test_durations.json.
    durations_file = root / "test_durations.json"
    durations_file.unlink(missing_ok=True)
    quarantine_junit = tmp_path / f"quarantine-{pooled}.xml"
    quarantine = subprocess.run(
        [
            sys.executable, str(runner), "-j", "1", "--file-retries", "0",
            *pooled_flag, "--quarantine-mode", "only",
            "--junit-xml", str(quarantine_junit), "tests/",
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert quarantine.returncode == 1
    assert "0 tests passed, 1 failed" in quarantine.stdout
    assert not durations_file.exists()
    q_root = SafeET.fromstring(quarantine_junit.read_text(encoding="utf-8"))
    assert [el.attrib["name"] for el in q_root.iter("testcase")] == ["test_known_flaky"]
    assert q_root.find(".//testcase/failure") is not None

    #    A pass cut off before it reports leaves a file the watchdog counts as missing telemetry.
    cut_off = tmp_path / "cut-off.xml"
    args = argparse.Namespace(quarantine_mode="only", quarantine_manifest=str(manifest), junit_xml=str(cut_off))
    files, _, skipped = apply_quarantine_selection([root / "tests/test_mixed.py"], args, root)
    assert files and not skipped
    assert parse_artifact_zip_result(_zip(cut_off), run_id="1").failures == 1
    cut_off.write_text("kept", encoding="utf-8")
    args.generate_slices = 2  # prints a matrix and runs nothing
    apply_quarantine_selection([root / "tests/test_mixed.py"], args, root)
    assert cut_off.read_text(encoding="utf-8") == "kept"

    # 3. Empty manifest in quarantine-only mode -> exits 0 immediately with zero overhead.
    manifest.write_text(json.dumps({"schema": 1, "entries": []}), encoding="utf-8")
    empty_q = subprocess.run(
        [
            sys.executable, str(runner), "-j", "1", "--quarantine-mode", "only", "tests/",
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert empty_q.returncode == 0, empty_q.stdout + empty_q.stderr
    assert "No quarantined python tests in manifest" in empty_q.stdout


def test_python_runner_records_flaky_retry_in_junit_xml(tmp_path):
    root = _build_mini_runner_repo(tmp_path)
    marker = tmp_path / "attempt-marker"
    (root / "tests" / "test_flaky_retry.py").write_text(
        "from pathlib import Path\n\n"
        f"MARKER = Path({str(marker)!r})\n\n"
        "def test_heals_on_retry():\n"
        "    if not MARKER.exists():\n"
        "        MARKER.write_text('1', encoding='utf-8')\n"
        "        assert False, 'transient attempt-1 failure'\n"
        "    assert True\n",
        encoding="utf-8",
    )
    junit_out = tmp_path / "retry.xml"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_TEST_")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [
            sys.executable, str(root / "scripts/run_tests_parallel.py"),
            "-j", "1", "--no-pooled", "--file-retries", "1",
            "--junit-xml", str(junit_out), "tests/test_flaky_retry.py",
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    xml_root = SafeET.fromstring(junit_out.read_text(encoding="utf-8"))
    tc = xml_root.find(".//testcase[@name='test_heals_on_retry']")
    assert tc is not None
    assert tc.find("failure") is None
    flaky_el = tc.find("flakyFailure")
    assert flaky_el is not None
    assert "transient attempt-1 failure" in (flaky_el.attrib.get("message", "") + (flaky_el.text or ""))


def test_runner_accumulates_intermediate_retry_failures_across_multiple_attempts(tmp_path):
    root = _build_mini_runner_repo(tmp_path)
    state_file = tmp_path / "attempt.txt"
    (root / "tests/test_multi_retry.py").write_text(
        "from pathlib import Path\n"
        f"STATE = Path({str(state_file)!r})\n"
        "# Advanced once per pytest process (at import), so each attempt fails a different test.\n"
        "ATTEMPT = int(STATE.read_text(encoding='utf-8')) + 1 if STATE.exists() else 1\n"
        "STATE.write_text(str(ATTEMPT), encoding='utf-8')\n"
        "def test_fails_attempt_one():\n"
        "    assert ATTEMPT != 1, 'attempt-1 flake in test_first'\n"
        "def test_fails_attempt_two():\n"
        "    assert ATTEMPT != 2, 'attempt-2 flake in test_second'\n",
        encoding="utf-8",
    )
    junit_out = tmp_path / "multi-retry.xml"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_TEST_")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [
            sys.executable, str(root / "scripts/run_tests_parallel.py"),
            "-j", "1", "--no-pooled", "--file-retries", "2",
            "--junit-xml", str(junit_out), "tests/test_multi_retry.py",
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert state_file.read_text(encoding="utf-8") == "3"  # failed, failed, passed
    xml_root = SafeET.fromstring(junit_out.read_text(encoding="utf-8"))
    tc1 = xml_root.find(".//testcase[@name='test_fails_attempt_one']")
    tc2 = xml_root.find(".//testcase[@name='test_fails_attempt_two']")
    assert tc1 is not None and tc2 is not None
    assert tc1.find("failure") is None and tc2.find("failure") is None
    f1 = tc1.findall("flakyFailure")
    f2 = tc2.findall("flakyFailure")
    assert len(f1) == 1 and "attempt-1 flake" in (f1[0].attrib.get("message", "") + (f1[0].text or ""))
    assert len(f2) == 1 and "attempt-2 flake" in (f2[0].attrib.get("message", "") + (f2[0].text or ""))


@pytest.mark.parametrize("mode", ["--no-pooled", "--pooled"])
def test_recovered_case_keeps_its_failure_when_a_sibling_fails_the_retry(tmp_path, mode):
    root = _build_mini_runner_repo(tmp_path)
    (root / "tests/test_mixed.py").write_text(
        "from pathlib import Path\n"
        "marker = Path(__file__).with_suffix('.retried')\n"
        "retry = marker.exists()\n"
        "marker.touch()\n"
        "def test_recovers(): assert retry, 'first attempt'\n"
        "def test_skips():\n"
        "    import pytest\n"
        "    if retry: pytest.skip('not a pass')\n"
        "    assert False\n"
        "def test_breaks(): assert not retry, 'last attempt'\n",
        encoding="utf-8",
    )
    # Two files are needed to enter the pooled dispatcher.
    (root / "tests/test_other.py").write_text("def test_other(): pass\n", encoding="utf-8")
    xml = tmp_path / "mixed.xml"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_TEST_")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [sys.executable, "scripts/run_tests_parallel.py", "-j", "1", mode, "--file-retries", "1",
         "--junit-xml", str(xml), "tests/test_mixed.py", "tests/test_other.py"],
        cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    cases = SafeET.fromstring(xml.read_bytes()).findall(".//testcase")
    assert sorted(c.get("name") for c in cases) == ["test_breaks", "test_other", "test_recovers", "test_skips"]
    assert [c.get("name") for c in cases if c.find("skipped") is not None] == ["test_skips"]
    assert {c.get("name") for c in cases if c.find("failure") is not None} == {"test_breaks"}
    assert [c.get("name") for c in cases if c.find("flakyFailure") is not None] == ["test_recovers"]


def test_identical_failures_on_two_attempts_are_both_recorded():
    """Two attempts failing with the same text are two failures, not one."""
    failed = (
        '<testsuite><testcase classname="tests.a.test_x" name="test_f">'
        '<failure message="AssertionError: same flake">same traceback</failure></testcase></testsuite>'
    )
    passed = '<testsuite><testcase classname="tests.a.test_x" name="test_f"/></testsuite>'
    [case] = junit_collector.annotate_retry_flakes([failed, failed], passed, default_file="tests/a/test_x.py")
    flaky = case.findall("flakyFailure")
    assert [(el.attrib["message"], el.text) for el in flaky] == [("AssertionError: same flake", "same traceback")] * 2
    assert case.find("failure") is None


@pytest.mark.parametrize("pooled", [False, True])
def test_empty_blocking_run_requires_a_quarantined_match_after_selection(tmp_path, pooled):
    root = _build_mini_runner_repo(tmp_path)
    files = ["tests/test_one.py", "tests/test_two.py"] if pooled else ["tests/test_one.py"]
    for target in files:
        (root / target).write_text("def test_flaky(): assert False\n", encoding="utf-8")
    entries = [_valid_entry(test_id=f"{target}::test_flaky") for target in files]
    (root / tq.DEFAULT_MANIFEST).write_text(json.dumps({"schema": 1, "entries": entries}), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_TEST_")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

    def run(*filters):
        return subprocess.run(
            [sys.executable, "scripts/run_tests_parallel.py", "-j", "1", "--file-retries", "0",
             "--pooled" if pooled else "--no-pooled", "--quarantine-mode", "exclude", "--fail-on-skip",
             *files, *filters],
            cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False,
        )

    for flag in ("-k", "-m"):
        missing = run(flag, "does_not_exist")
        assert missing.returncode == 1 and "NO TESTS RAN" in missing.stdout
    blocked = run()
    assert blocked.returncode == 0, blocked.stdout + blocked.stderr
    assert "NO TESTS RAN" not in blocked.stdout


def test_has_entries_prefix_exclude_and_files_from_filters(tmp_path):
    (tmp_path / "tests/e2e/core/upgrade").mkdir(parents=True)
    (tmp_path / "tests/e2e/core/windows").mkdir(parents=True)
    (tmp_path / "tests/unit").mkdir(parents=True)
    (tmp_path / "tests/e2e/core/upgrade/test_up.py").write_text("", encoding="utf-8")
    (tmp_path / "tests/e2e/core/windows/test_win.py").write_text("", encoding="utf-8")
    (tmp_path / "tests/unit/test_u.py").write_text("", encoding="utf-8")

    manifest = tmp_path / "quarantined_tests.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "entries": [
                    _valid_entry(test_id="tests/e2e/core/upgrade/test_up.py::test_a"),
                    _valid_entry(test_id="tests/e2e/core/windows/test_win.py::test_b"),
                ],
            }
        ),
        encoding="utf-8",
    )
    win_list = tmp_path / "selected.txt"
    win_list.write_bytes(b"tests\\e2e\\core\\windows\\test_win.py\r\n")
    unit_list = tmp_path / "unit.txt"
    unit_list.write_text("tests/unit/test_u.py\n", encoding="utf-8")

    def _run_has(*extra: str) -> int:
        return tq.main(["--root", str(tmp_path), "--manifest", str(manifest), "has-entries", "--suite", "python", *extra])

    assert _run_has("--prefix", "tests/e2e/core/windows/") == 0
    assert _run_has("--prefix", "tests/unit/") == 1
    assert _run_has("--exclude-prefix", "tests/e2e/") == 1
    assert _run_has("--prefix", "tests/e2e/", "--exclude-prefix", "tests/e2e/core/upgrade/") == 0
    assert _run_has("--files-from", str(win_list)) == 0
    assert _run_has("--files-from", str(unit_list)) == 1


# ── Workflow wiring contracts ───────────────────────────────────────────────


_REPLAY_STUBS = r'''
record() {
  "$REPLAY_PYTHON" -c 'import json, os, sys; open(os.environ["REPLAY_CALLS"], "a", encoding="utf-8").write(json.dumps(sys.argv[1:]) + "\n")' "$@"
}
xvfb-run() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      -a) shift ;;
      --server-args=*) shift ;;
      --server-args) shift 2 ;;
      *) break ;;
    esac
  done
  "$@"
}
pnpm() { record pnpm "$@"; }
'''


@pytest.mark.platforms("linux")
def test_e2e_desktop_core_workflow_replays_blocking_and_quarantine_steps(tmp_path):
    doc = YAML(typ="safe").load(E2E_WORKFLOW.read_text(encoding="utf-8"))
    job = doc["jobs"]["core"]
    blocking_step = next(s for s in job["steps"] if s.get("name") == "Run the core suite under xvfb")
    quarantine_step = next(
        s for s in job["steps"] if s.get("name") == "Run quarantined Desktop core E2E tests (non-blocking)"
    )
    assert quarantine_step.get("continue-on-error") is True
    spec = "e2e/core/packaged-smoke.spec.ts"
    ctx = {
        "matrix": {"shard": 1}, "inputs": {"specs": ""},
        "steps": {blocking_step["id"]: {"outcome": "success"}, "specs": {"outputs": {"list": spec}}},
        "runner": {"temp": str(tmp_path)},
        "__status__": {"always": True, "success": True, "failure": False, "cancelled": False},
    }
    assert gha.condition(quarantine_step["if"], ctx)
    assert not gha.condition(quarantine_step["if"], {**ctx, "matrix": {"shard": 2}})
    assert not gha.condition(quarantine_step["if"], {**ctx, "inputs": {"specs": spec}})

    # Set up a mini repo tree so we can replay with both an empty and populated manifest.
    fake_repo = tmp_path / "repo"
    (fake_repo / "apps/desktop/e2e/core").mkdir(parents=True)
    (fake_repo / "apps/desktop/e2e/core/packaged-smoke.spec.ts").write_text("", encoding="utf-8")
    (fake_repo / "scripts/ci").mkdir(parents=True)
    shutil.copy2(CLI_SCRIPT, fake_repo / "scripts/ci/test_quarantine.py")
    manifest = fake_repo / tq.DEFAULT_MANIFEST

    bash = locate_command("bash").command[0]

    def _run_step(step: dict, tag: str) -> list[list[str]]:
        calls_file = tmp_path / f"{tag}-calls.jsonl"
        calls_file.write_text("", encoding="utf-8")
        script_file = tmp_path / f"{tag}.sh"
        script_file.write_text(_REPLAY_STUBS + gha.render(step["run"], ctx), encoding="utf-8")
        env = {
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath, str(Path(bash).parent))),
            "HOME": str(tmp_path),
            "REPLAY_PYTHON": sys.executable,
            "REPLAY_CALLS": str(calls_file),
            **{k: gha.to_string(gha.render(v, ctx)) for k, v in step["env"].items()},
        }
        proc = subprocess.run(
            [bash, "--noprofile", "--norc", "-eo", "pipefail", str(script_file)],
            cwd=fake_repo / "apps/desktop",
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"{tag} failed: {proc.stdout}\n{proc.stderr}"
        return [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines() if line]

    # Empty manifest: blocking runs without --grep-invert; quarantine step skips without calling pnpm.
    manifest.write_text(json.dumps({"schema": 1, "entries": []}), encoding="utf-8")
    b_empty = _run_step(blocking_step, "blocking-empty")
    assert len(b_empty) == 1 and "--grep-invert" not in b_empty[0]
    q_empty = _run_step(quarantine_step, "quarantine-empty")
    assert q_empty == []

    # Populated manifest: blocking excludes ONLY the quarantined test; quarantine runs ONLY it.
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "entries": [
                    _valid_entry(
                        suite="desktop-core-e2e",
                        test_id="apps/desktop/e2e/core/packaged-smoke.spec.ts::packaged binary boots",
                    )
                ],
            }
        ),
        encoding="utf-8",
    )
    b_pop = _run_step(blocking_step, "blocking-pop")
    assert len(b_pop) == 1 and "--grep-invert" in b_pop[0]
    assert spec in b_pop[0]
    inv_pat = b_pop[0][b_pop[0].index("--grep-invert") + 1]
    assert "packaged-smoke\\.spec\\.ts" in inv_pat

    q_pop = _run_step(quarantine_step, "quarantine-pop")
    assert len(q_pop) == 1
    assert "--grep" in q_pop[0]
    assert q_pop[0][q_pop[0].index("--grep") + 1] == inv_pat
    assert "e2e/core/packaged-smoke.spec.ts" in q_pop[0]
    # The stub writes no report, like a pass cut off by its timeout: the watchdog counts that as missing.
    assert parse_artifact_zip_result(_zip(tmp_path / "desktop-core-e2e-quarantine.json"), run_id="1").failures == 1

    ctx["inputs"]["specs"] = spec
    assert _run_step(blocking_step, "explicit-spec") == b_empty


@pytest.mark.platforms("linux")
def test_empty_desktop_shard_requires_proof_of_quarantine(tmp_path):
    job = YAML(typ="safe").load(E2E_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["core"]
    step = next(s for s in job["steps"] if s.get("id") == "run")
    _seed_test_files(tmp_path)
    (tmp_path / "scripts/ci").mkdir(parents=True)
    shutil.copy2(CLI_SCRIPT, tmp_path / "scripts/ci/test_quarantine.py")
    entry = _valid_entry(suite="desktop-core-e2e", test_id="apps/desktop/e2e/core/packaged-smoke.spec.ts::boots")
    (tmp_path / tq.DEFAULT_MANIFEST).write_text(json.dumps({"schema": 1, "entries": [entry]}), encoding="utf-8")
    # A filtered run and a misspelled spec both fail with the same Playwright diagnostic.
    stub = r'''
    xvfb-run() { shift 2; "$@"; }
    pnpm() {
      if [[ " $* " == *" --list "* ]]; then
        [[ " $* " == *" e2e/core/packaged-smoke.spec.ts "* && " $* " != *" --grep-invert "* ]]
        return
      fi
      printf '{"suites":[],"errors":[{"message":"%s"}]}' "$DIAGNOSTIC" > "$PLAYWRIGHT_JSON_OUTPUT_NAME"
      return 1
    }
    '''

    def run(spec, requested="", diagnostic="Error: No tests found."):
        env = {"PATH": os.environ["PATH"], "SPECS": spec, "REQUESTED_SPECS": requested,
               "DIAGNOSTIC": diagnostic, "PLAYWRIGHT_JSON_OUTPUT_NAME": str(tmp_path / "out.json")}
        return subprocess.run(
            [locate_command("bash").command[0], "-eo", "pipefail", "-c", stub + step["run"]],
            cwd=tmp_path / "apps/desktop", env=env, capture_output=True, text=True, timeout=30, check=False,
        ).returncode

    spec = "e2e/core/packaged-smoke.spec.ts"
    assert run(spec) == 0
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8")) == {"suites": [], "errors": []}
    assert run("e2e/core/missing.spec.ts") != 0
    assert run(spec, requested=spec) != 0
    assert run(spec, diagnostic="Error: setup failed") != 0


def test_repo_guards_and_watchdog_workflows_are_wired():
    guards = YAML(typ="safe").load(REPO_GUARDS_WORKFLOW.read_text(encoding="utf-8"))
    steps = guards["jobs"]["guards"]["steps"]
    q_step = next(s for s in steps if "check_quarantine_manifest.py" in str(s.get("run", "")))
    assert "!cancelled()" in str(q_step.get("if", ""))

    watchdog = YAML(typ="base").load(WATCHDOG_WORKFLOW.read_text(encoding="utf-8"))
    triggers = watchdog["on"]
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    assert str(triggers["workflow_dispatch"]["inputs"]["dry_run"]["default"]).lower() == "true"
    assert watchdog["permissions"] == {
        "contents": "read",
        "actions": "read",
        "issues": "write",
    }
    wd_step = watchdog["jobs"]["watchdog"]["steps"][-1]
    assert "python3 -m scripts.ci.flake_watchdog" in str(wd_step.get("run", ""))


@pytest.mark.platforms("linux")
def test_repo_guard_skips_only_a_pinned_commit_older_than_the_quarantine(tmp_path):
    guards = YAML(typ="safe").load(REPO_GUARDS_WORKFLOW.read_text(encoding="utf-8"))
    step = next(s for s in guards["jobs"]["guards"]["steps"] if s.get("id") == "quarantine-manifest")

    def run(pinned):
        return subprocess.run(
            [locate_command("bash").command[0], "-eo", "pipefail", "-c", step["run"]], cwd=tmp_path,
            env={"PATH": os.environ["PATH"], "PINNED_COMMIT": pinned}, capture_output=True, timeout=30, check=False,
        ).returncode

    assert run("a" * 40) == 0
    assert run("") != 0
    (tmp_path / "scripts/ci").mkdir(parents=True)
    (tmp_path / "scripts/ci/quarantined_tests.json").write_text("{}", encoding="utf-8")
    assert run("a" * 40) != 0


def test_the_watchdog_recognises_every_report_upload():
    """It counts the reports a run owes by these step names."""
    uploads = [
        step["name"]
        for workflow in sorted((REPO / ".github/workflows").glob("*.yml"))
        for job in (YAML(typ="safe").load(workflow.read_text(encoding="utf-8")).get("jobs") or {}).values()
        for step in job.get("steps") or []
        if str((step.get("with") or {}).get("name", "")).startswith(ARTIFACT_PREFIX)
    ]
    assert uploads and all(UPLOAD_STEP_RE.match(name) for name in uploads), uploads


def test_conftest_hook_loads_on_a_tree_without_the_matcher(tmp_path):
    """A release retry runs newer tests/ on an older checkout."""
    (tmp_path / "tests/_fixtures").mkdir(parents=True)
    shutil.copy2(REPO / "tests/_fixtures/quarantine_hooks.py", tmp_path / "tests/_fixtures/quarantine_hooks.py")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERMES_TEST_", "PYTHONPATH"))}
    code = "from tests._fixtures.quarantine_hooks import apply_quarantine_filter as f; f(None, [])"
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr


def test_each_blocking_report_has_its_own_upload():
    """The watchdog counts upload steps, so two reports in one artifact would hide a missing one."""
    for workflow in (TESTS_WORKFLOW, TESTS_OS_WORKFLOW):
        for job_id, job in YAML(typ="safe").load(workflow.read_text(encoding="utf-8"))["jobs"].items():
            steps = job.get("steps") or []
            written = [s for s in steps if "HERMES_TEST_JUNIT_XML" in (s.get("env") or {})]
            uploads = [s for s in steps if str((s.get("with") or {}).get("name", "")).startswith(ARTIFACT_PREFIX)]
            assert len(written) == len(uploads), f"{workflow.name}:{job_id}"


def _quarantine_lanes():
    """(label, steps, blocking index, observation index) for every job that excludes quarantined tests."""
    for workflow in (TESTS_WORKFLOW, TESTS_OS_WORKFLOW):
        doc = YAML(typ="safe").load(workflow.read_text(encoding="utf-8"))
        for job_id, job in doc["jobs"].items():
            steps = job.get("steps") or []
            blocking = [
                i for i, s in enumerate(steps) if (s.get("env") or {}).get("HERMES_TEST_QUARANTINE_MODE") == "exclude"
            ]
            observe = [i for i, s in enumerate(steps) if "--quarantine-mode only" in str(s.get("run", ""))]
            for required, optional in zip(blocking, observe, strict=True):
                yield f"{workflow.name}:{job_id}", steps, required, optional


def test_quarantine_pass_runs_only_when_the_blocking_suite_ran():
    """A failed setup step (bubblewrap, deps) skips the blocking suite; the quarantine pass must not
    then run quarantined tests in an environment the suite never got."""
    lanes = list(_quarantine_lanes())
    assert lanes
    for label, steps, blocking, observe in lanes:
        step_id = steps[blocking].get("id")
        assert step_id, f"{label}: the blocking step needs an id for the pass to gate on"

        def runs(outcome: str, job_failed: bool) -> bool:
            ctx = {
                "steps": {step_id: {"outcome": outcome}},
                "matrix": {"slice": 1},
                "__status__": {"always": True, "success": not job_failed, "failure": job_failed, "cancelled": False},
            }
            return gha.condition(steps[observe].get("if"), ctx)

        assert observe > blocking, label
        assert runs("success", job_failed=False), label
        assert runs("failure", job_failed=True), label
        assert not runs("skipped", job_failed=True), f"{label}: runs after setup failed and skipped the suite"


def test_sliced_e2e_observes_once_and_keeps_each_slices_telemetry():
    job = YAML(typ="safe").load(TESTS_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["e2e"]
    steps = job["steps"]
    blocking = next(s for s in steps if "HERMES_TEST_SLICE" in (s.get("env") or {}))
    observe = next(s for s in steps if "quarantined Python E2E" in s.get("name", ""))
    upload = next(s for s in steps if s.get("name") == "Upload E2E flake telemetry JUnit reports")
    slices = job["strategy"]["matrix"]["slice"]
    names = set()
    observers = []
    for index in slices:
        ctx = {
            "matrix": {"slice": index}, "inputs": {"commit": ""}, "github": {"sha": "a" * 40},
            "steps": {blocking["id"]: {"outcome": "success"}}, "__status__": {"cancelled": False},
        }
        names.add(gha.render(upload["with"]["name"], ctx))
        if gha.condition(observe["if"], ctx):
            observers.append(index)
    assert len(names) == len(slices)
    assert observers == [1]


def test_no_blocking_step_runs_after_a_quarantine_pass():
    """Leftover processes or files from a quarantined test must not turn a lane red, so every
    blocking check runs before the pass. The clean-worktree check (warning mode) stays last."""
    for label, steps, _blocking, observe in _quarantine_lanes():
        for later in steps[observe + 1:]:
            if later is steps[-1] and later.get("uses") == "./.github/actions/check-clean-worktree":
                continue
            blocking_run = "run" in later and later.get("continue-on-error") is not True
            assert not blocking_run, f"{label}: {later.get('name')!r} runs after the quarantine pass"


def test_os_and_upgrade_workflows_wire_quarantine_observation_and_junit():
    tests_doc = YAML(typ="safe").load(TESTS_WORKFLOW.read_text(encoding="utf-8"))
    tests_os_doc = YAML(typ="safe").load(TESTS_OS_WORKFLOW.read_text(encoding="utf-8"))

    checked_jobs = [
        ("tests.yml:e2e-upgrade", tests_doc["jobs"]["e2e-upgrade"]),
        ("tests-os.yml:os-tests", tests_os_doc["jobs"]["os-tests"]),
        ("tests-os.yml:os-tests-win-arm64", tests_os_doc["jobs"]["os-tests-win-arm64"]),
        ("tests-os.yml:e2e-windows", tests_os_doc["jobs"]["e2e-windows"]),
    ]
    for label, job in checked_jobs:
        steps = job["steps"]
        assert steps[-1].get("uses") == "./.github/actions/check-clean-worktree", label

        blocking = [
            s for s in steps if (s.get("env") or {}).get("HERMES_TEST_QUARANTINE_MODE") == "exclude"
        ]
        assert len(blocking) == 1, f"{label}: expected 1 blocking exclude step"
        assert "HERMES_TEST_JUNIT_XML" in (blocking[0].get("env") or {}), label

        quarantine = [
            s for s in steps if "--quarantine-mode only" in str(s.get("run", ""))
        ]
        assert len(quarantine) == 1, f"{label}: expected 1 non-blocking quarantine pass"
        assert quarantine[0].get("continue-on-error") is True, label
        assert "!cancelled()" in str(quarantine[0].get("if", "")), label

        uploads = [
            s
            for s in steps
            if str(s.get("uses", "")).startswith("actions/upload-artifact@")
            and str((s.get("with") or {}).get("name", "")).startswith("flake-report-python-")
        ]
        assert len(uploads) == 1, f"{label}: expected 1 flake-report-python upload step"
        assert uploads[0].get("if") == "always()", label
        assert uploads[0].get("continue-on-error") is True, label
        assert "${{ inputs.commit || github.sha }}" in str(uploads[0]["with"]["name"]), label
