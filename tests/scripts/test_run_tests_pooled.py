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

    from_reloader = tmp_path / "tests" / "agent" / "test_from_reloader.py"
    from_reloader.write_text("from importlib import reload\ndef test_fr(): reload(object)\n", encoding="utf-8")

    alias_reloader = tmp_path / "tests" / "agent" / "test_alias_reloader.py"
    alias_reloader.write_text("import importlib as il\ndef test_ar(): il.reload(il)\n", encoding="utf-8")

    getattr_reloader = tmp_path / "tests" / "agent" / "test_getattr_reloader.py"
    getattr_reloader.write_text("import importlib\ndef test_gr(): getattr(importlib, 'reload')(importlib)\n", encoding="utf-8")

    normal_a = tmp_path / "tests" / "agent" / "test_normal_a.py"
    normal_b = tmp_path / "tests" / "agent" / "test_normal_b.py"
    normal_a.write_text("def test_a(): assert True\n", encoding="utf-8")
    normal_b.write_text("def test_b(): assert True\n", encoding="utf-8")

    isolated, batches = plan_pooled_batches(
        [quarantined, reloader, from_reloader, alias_reloader, getattr_reloader, normal_a, normal_b],
        {}, tmp_path, batch_size=10,
    )
    iso_rels = {p.relative_to(tmp_path).as_posix() for p in isolated}
    assert iso_rels == {
        quarantined.relative_to(tmp_path).as_posix(),
        "tests/agent/test_reloader.py",
        "tests/agent/test_from_reloader.py",
        "tests/agent/test_alias_reloader.py",
        "tests/agent/test_getattr_reloader.py",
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
    shutil.copytree(real / "scripts" / "run_tests", scripts_dir / "run_tests", ignore=shutil.ignore_patterns("__pycache__"))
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
        "    flush_pooled_report, maybe_shuffle_items, record_collected_items, record_collectreport,\n"
        "    record_logreport, record_logstart,\n"
        ")\n"
        "def pytest_collection_modifyitems(config, items):\n"
        "    maybe_shuffle_items(items)\n"
        "    record_collected_items(items)\n"
        "def pytest_runtest_logstart(nodeid): record_logstart(nodeid)\n"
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
    # Empties os.environ while its test runs (as the real-process child_env fixture does): its
    # passes must still be counted, or the red canary in its batch drags it into the failures.
    (sub_dir / "test_deep_env_cleared.py").write_text(
        "import os\nimport pytest\nfrom unittest.mock import patch\n"
        "@pytest.fixture\ndef empty_environ():\n"
        "    with patch.dict(os.environ, {}, clear=True): yield\n"
        "def test_runs_with_an_empty_environ(empty_environ): assert \"HERMES_TEST_POOLED_REPORT\" not in os.environ\n",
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
    recorded = json.loads((root / "test_durations.json").read_text(encoding="utf-8"))
    durations = {Path(name).as_posix(): duration for name, duration in recorded.items()}
    assert "tests/test_root_ok.py" in durations
    assert "tests/pkg/deep/test_deep_ok.py" in durations
    assert "tests/pkg/deep/test_deep_env_cleared.py" in durations, res.stdout
    assert "tests/pkg/deep/test_deep_fail.py" not in durations

    timeout_dir = tests_dir / "timeout"
    timeout_dir.mkdir()
    (timeout_dir / "test_a_done.py").write_text("def test_done(): pass\n", encoding="utf-8")
    (timeout_dir / "test_b_teardown.py").write_text(
        "import os\nimport pytest\n"
        "@pytest.fixture\ndef interrupted_teardown():\n    yield\n    os._exit(124)\n"
        "def test_interrupted(interrupted_teardown): pass\n",
        encoding="utf-8",
    )
    (timeout_dir / "test_c_pending.py").write_text(
        "def test_pending(): raise AssertionError('pending file ran')\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            sys.executable, str(scripts_dir / "run_tests_parallel.py"),
            "--pooled", "--batch-size", "10", "-j", "1", "--file-retries", "2",
            "--paths", str(timeout_dir),
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert "1 tests passed, 0 failed" in res.stdout, res.stdout
    assert "1 pooled worker timeout, 2 files with no finalized result" in res.stdout, res.stdout
    assert "Last active file: tests/timeout/test_b_teardown.py" in res.stdout, res.stdout
    assert "pending file ran" not in res.stdout


def test_real_conftest_hook_shuffles_items_when_wal_is_usable(monkeypatch):
    from types import SimpleNamespace
    import tests.conftest as root_conftest

    class _Item:
        def __init__(self, nodeid: str):
            self.nodeid = nodeid
            self.markers: list[object] = []

        def iter_markers(self, name: str | None = None):
            return iter(())

        def get_closest_marker(self, name: str):
            return None

        def add_marker(self, marker):
            self.markers.append(marker)

    monkeypatch.setenv("HERMES_TEST_SHUFFLE_SEED", "20261204")
    monkeypatch.setattr(root_conftest, "_wal_is_usable", lambda: True)
    items = [_Item(f"tests/pkg/test_f{i:02d}.py::test_x") for i in range(12)]
    before = [it.nodeid for it in items]

    root_conftest.pytest_collection_modifyitems(SimpleNamespace(), items)
    after = [it.nodeid for it in items]
    assert sorted(after) == sorted(before)
    assert after != before


def test_killed_batch_is_never_retried_and_worker_exception_fails_all_files(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import run_tests_pooled as rp

    f1 = tmp_path / "tests" / "a" / "test_one.py"
    f2 = tmp_path / "tests" / "a" / "test_two.py"
    f1.parent.mkdir(parents=True)
    f1.write_text("def test_1(): pass\n", encoding="utf-8")
    f2.write_text("def test_2(): pass\n", encoding="utf-8")

    solo_calls: list[Path] = []
    fake_runner = SimpleNamespace(
        _load_durations=lambda _root: {},
        _effective_file_timeout=lambda *_a: 60.0,
        _parse_pytest_summary=lambda _out: {},
        _run_one_file=lambda p, *_a: solo_calls.append(p) or (p, 0, "", {"passed": 1}, 0.1),
    )
    args = SimpleNamespace(batch_size=10, shuffle=None, strict_pooled=False, jobs=1, file_timeout=60, file_retries=2)

    # 1. Timeout/signal kill (rc=124) must NOT trigger solo retries.
    report_file = tmp_path / "partial-report.json"
    assert rp._load_batch_report(report_file) == {}
    report_file.write_text('{"unfinished":', encoding="utf-8")
    monkeypatch.setattr(
        rp, "_run_one_batch",
        lambda *_a: ([f1, f2], 124, "timed out", rp._load_batch_report(report_file), 1.0),
    )
    recorded: list[tuple[Path, int, dict[str, int]]] = []
    rp.execute_pooled_work(fake_runner, [f1, f2], args, [], tmp_path, lambda p, rc, _o, s, _w: recorded.append((p, rc, s)))
    assert solo_calls == []
    assert [rc for _, rc, _ in recorded] == [124, 124]
    assert sum(s.get("pooled_timeout", 0) for _, _, s in recorded) == 1
    assert all(s.get("pooled_unresolved") == 1 for _, _, s in recorded)
    assert all("crashed" not in s for _, _, s in recorded)

    # 2. Unexpected worker exception (e.g. mkdtemp/Popen OSError) fails every file in batch.
    def _boom(*_a):
        raise OSError("disk full")

    monkeypatch.setattr(rp, "_run_one_batch", _boom)
    recorded.clear()
    rp.execute_pooled_work(fake_runner, [f1, f2], args, [], tmp_path, lambda p, rc, _o, s, _w: recorded.append((p, rc, s)))
    assert [(p, rc, s.get("crashed")) for p, rc, s in recorded] == [(f1, 1, 1), (f2, 1, 1)]

    # 3. Nonzero batch exit with an unfinished file or all-clean entries never drops or double-counts files.
    rel1, rel2 = "tests/a/test_one.py", "tests/a/test_two.py"
    partial_report = {
        rel1: {"collected": 3, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "duration_s": 0.2},
    }
    passed_rows, failed_files = rp._split_batch_outcomes(fake_runner, [f1, f2], 2, "interrupted", partial_report, 0.5, tmp_path)
    assert passed_rows == []
    assert failed_files == [f1, f2]

    clean_report = {
        rel1: {"collected": 1, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "duration_s": 0.1},
        rel2: {"collected": 1, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "duration_s": 0.1},
    }
    passed_rows, failed_files = rp._split_batch_outcomes(fake_runner, [f1, f2], 1, "session teardown error", clean_report, 0.3, tmp_path)
    assert passed_rows == []
    assert failed_files == [f1, f2]


def test_pooled_timeout_preserves_only_finalized_file_results(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import run_tests_pooled as rp

    test_dir = tmp_path / "tests" / "pkg"
    test_dir.mkdir(parents=True)
    done, active, pending = [
        test_dir / f"test_{name}.py" for name in ("a_done", "b_active", "c_pending")
    ]
    files = [done, active, pending]
    for path in files:
        path.write_text("def test_it(): pass\n", encoding="utf-8")
    report = {
        done.relative_to(tmp_path).as_posix(): {"started": True, "collected": 1, "finished": 1, "passed": 1},
        active.relative_to(tmp_path).as_posix(): {"started": True, "collected": 1, "finished": 0, "passed": 1},
        pending.relative_to(tmp_path).as_posix(): {"collected": 1, "finished": 0},
    }

    def unexpected_retry(*_args):
        raise AssertionError("retry after timeout")

    def timed_out_batch(_runner, batch, *_args):
        assert batch == files
        return batch, 124, "timed out", report, 1.0

    runner = SimpleNamespace(_load_durations=lambda _root: {}, _run_one_file=unexpected_retry)
    args = SimpleNamespace(batch_size=10, shuffle=None, strict_pooled=False, jobs=1, file_timeout=60, file_retries=2)
    monkeypatch.setattr(rp, "_run_one_batch", timed_out_batch)
    results = {}
    rp.execute_pooled_work(
        runner, files, args, [], tmp_path,
        lambda path, rc, output, summary, _wall: results.update({path: (rc, output, summary)}),
    )
    assert results[done] == (0, "", {"passed": 1})
    assert results[active][0] == 124
    assert active.name in results[active][1]
    assert results[active][2] == {"pooled_timeout": 1, "pooled_unresolved": 1}
    assert results[pending][0] == 124
    assert results[pending][2] == {"pooled_unresolved": 1}
