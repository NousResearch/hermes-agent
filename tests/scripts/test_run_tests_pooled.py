"""Behavior contracts for pooled persistent-worker batching in run_tests_pooled.py."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.run_tests_pooled import (
    ISOLATED_FILES,
    plan_pooled_batches,
    sort_batch_for_pytest,
)


def test_sort_batch_places_deepest_subdirs_before_root_files(tmp_path):
    files = [
        tmp_path / "tests" / "test_root_a.py",
        tmp_path / "tests" / "hermes_cli" / "test_mid.py",
        tmp_path / "tests" / "hermes_cli" / "sub" / "test_deep.py",
        tmp_path / "tests" / "test_root_b.py",
    ]
    ordered = sort_batch_for_pytest(files, tmp_path)
    rels = [p.relative_to(tmp_path).as_posix() for p in ordered]
    assert rels == [
        "tests/hermes_cli/sub/test_deep.py",
        "tests/hermes_cli/test_mid.py",
        "tests/test_root_a.py",
        "tests/test_root_b.py",
    ]


def test_plan_pooled_batches_quarantines_isolated_and_reload_mutators(tmp_path):
    quarantined = tmp_path / next(iter(ISOLATED_FILES))
    quarantined.parent.mkdir(parents=True, exist_ok=True)
    quarantined.write_text("def test_q(): pass\n", encoding="utf-8")

    reloader = tmp_path / "tests" / "agent" / "test_reloader.py"
    reloader.parent.mkdir(parents=True, exist_ok=True)
    reloader.write_text("import importlib\ndef test_r(): importlib.reload(importlib)\n", encoding="utf-8")

    normal_a = tmp_path / "tests" / "agent" / "test_normal_a.py"
    normal_b = tmp_path / "tests" / "agent" / "test_normal_b.py"
    normal_a.write_text("def test_a(): assert True\n", encoding="utf-8")
    normal_b.write_text("def test_b(): assert True\n", encoding="utf-8")

    isolated, batches = plan_pooled_batches(
        [quarantined, reloader, normal_a, normal_b], {}, tmp_path, batch_size=10,
    )
    iso_rels = {p.relative_to(tmp_path).as_posix() for p in isolated}
    assert iso_rels == {
        quarantined.relative_to(tmp_path).as_posix(),
        "tests/agent/test_reloader.py",
    }
    assert len(batches) == 1
    assert {p.name for p in batches[0]} == {"test_normal_a.py", "test_normal_b.py"}


def test_pooled_runner_executes_batches_records_durations_and_reports_failures(tmp_path):
    real = Path(__file__).resolve().parents[2]
    root = tmp_path / "repo"
    scripts_dir = root / "scripts"
    (scripts_dir / "ci").mkdir(parents=True)
    for name in ("run_tests_parallel.py", "run_tests_launch.py", "run_tests_fork_child.py", "run_tests_pooled.py"):
        shutil.copy2(real / "scripts" / name, scripts_dir)
    shutil.copy2(real / "scripts" / "ci" / "list_os_marked_tests.py", scripts_dir / "ci")

    # Root + subdirectory with its own conftest fixture + pooled hooks wiring.
    tests_dir = root / "tests"
    sub_dir = tests_dir / "pkg" / "deep"
    sub_dir.mkdir(parents=True)
    (tests_dir / "_fixtures").mkdir(parents=True)
    (tests_dir / "_fixtures" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(real / "tests" / "_fixtures" / "pooled_hooks.py", tests_dir / "_fixtures")
    (tests_dir / "conftest.py").write_text(
        "from tests._fixtures.pooled_hooks import (\n"
        "    flush_pooled_report, maybe_shuffle_items, record_collectreport, record_logreport,\n"
        ")\n"
        "def pytest_collection_modifyitems(config, items): maybe_shuffle_items(items)\n"
        "def pytest_runtest_logreport(report): record_logreport(report)\n"
        "def pytest_collectreport(report): record_collectreport(report)\n"
        "def pytest_sessionfinish(session, exitstatus): flush_pooled_report()\n",
        encoding="utf-8",
    )
    (sub_dir / "conftest.py").write_text(
        "import pytest\n@pytest.fixture\ndef deep_token(): return 'deep-ok'\n",
        encoding="utf-8",
    )
    (tests_dir / "test_root_ok.py").write_text("def test_root_passes(): assert 1 + 1 == 2\n", encoding="utf-8")
    (sub_dir / "test_deep_ok.py").write_text(
        "def test_uses_subdir_fixture(deep_token): assert deep_token == 'deep-ok'\n",
        encoding="utf-8",
    )
    failing = sub_dir / "test_deep_fail.py"
    failing.write_text("def test_planted_red_canary(): assert False, 'canary-boom'\n", encoding="utf-8")

    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONPATH": str(root)}
    res = subprocess.run(
        [
            sys.executable, str(scripts_dir / "run_tests_parallel.py"),
            "--pooled", "--strict-pooled", "--shuffle", "42",
            "--batch-size", "10", "-j", "2", "--file-retries", "0",
            "--paths", str(tests_dir),
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert "test_planted_red_canary" in res.stdout and "canary-boom" in res.stdout, res.stdout
    durations = json.loads((root / "test_durations.json").read_text(encoding="utf-8"))
    assert "tests/test_root_ok.py" in durations
    assert "tests/pkg/deep/test_deep_ok.py" in durations
    assert "tests/pkg/deep/test_deep_fail.py" not in durations
