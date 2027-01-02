"""--split-over: a slow file runs as parallel -k chunks, and no test is lost or set up twice."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REAL = Path(__file__).resolve().parents[3] / "scripts"

_PROBE = '''\
import os
from pathlib import Path

import pytest

RECEIPTS = Path({receipts!r})


def _mark(name):
    (RECEIPTS / f"{{name}}.{{os.getpid()}}").touch()


@pytest.fixture(scope="module")
def journey():
    _mark("journey-setup")
    return "ready"


def test_alpha():
    _mark("alpha")


def test_alpha_beta():
    _mark("alpha_beta")


def test_gamma():
    _mark("gamma")


def test_journey_one(journey):
    _mark("journey_one")


def test_journey_two(journey):
    _mark("journey_two")


class TestGrouped:
    def test_inside(self):
        _mark("inside")


def _build():
    def test():
        _mark("built")
    return test


# Invisible to the planner's AST walk: only the complement chunk can select it.
test_built_by_a_factory = _build()
'''


@pytest.fixture(autouse=True)
def isolated_probe_environment(monkeypatch):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")


def _repo(tmp_path: Path, weight: int) -> tuple[Path, Path, Path]:
    root = tmp_path / "repo"
    scripts = root / "scripts"
    (scripts / "ci").mkdir(parents=True)
    for name in ("run_tests_parallel.py", "run_tests_launch.py", "run_tests_fork_child.py", "run_tests_pooled.py"):
        shutil.copy2(_REAL / name, scripts)
    shutil.copytree(_REAL / "run_tests", scripts / "run_tests", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(_REAL / "ci" / "list_os_marked_tests.py", scripts / "ci")
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    probe = root / "tests" / "test_slow_probe.py"
    probe.parent.mkdir()
    probe.write_text(_PROBE.format(receipts=str(receipts)), encoding="utf-8")
    (scripts / "run_tests_slice_weights.json").write_text(
        json.dumps({"tests/test_slow_probe.py": weight}), encoding="utf-8")
    return root, probe, receipts


def _run(root: Path, probe: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(root / "scripts" / "run_tests_parallel.py"), str(probe), "-j", "4",
         "--file-timeout", "60", *extra],
        cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
        env={**os.environ, "HERMES_TEST_FILE_RETRIES": "0"},
    )


def _ran(receipts: Path) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = {}
    for mark in receipts.iterdir():
        name, pid = mark.name.rsplit(".", 1)
        seen.setdefault(name, set()).add(pid)
    return seen


_EVERY_TEST = {"alpha", "alpha_beta", "gamma", "journey_one", "journey_two", "inside", "built"}


def test_a_heavy_file_runs_in_parallel_chunks_without_losing_or_resharing_a_test(tmp_path) -> None:
    root, probe, receipts = _repo(tmp_path, weight=1000)

    result = _run(root, probe, "--split-over", "300")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "runs as 4 parallel chunks" in result.stdout, result.stdout
    seen = _ran(receipts)
    # Every test ran, including the one no parser could name.
    assert _EVERY_TEST <= set(seen), seen
    # ...each exactly once: -k matches substrings, so test_alpha's chunk must also own test_alpha_beta.
    assert all(len(seen[name]) == 1 for name in _EVERY_TEST), seen
    # The file really ran as several processes.
    assert len(set().union(*seen.values())) >= 2, seen
    # Tests sharing a module fixture stayed together: one setup, in the process that ran both.
    assert len(seen["journey-setup"]) == 1
    assert seen["journey_one"] == seen["journey_two"] == seen["journey-setup"]


def test_a_light_file_or_no_flag_runs_whole_in_one_process(tmp_path) -> None:
    root, probe, receipts = _repo(tmp_path, weight=100)

    result = _run(root, probe, "--split-over", "300")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "parallel chunks" not in result.stdout
    seen = _ran(receipts)
    assert _EVERY_TEST <= set(seen)
    assert len(set().union(*seen.values())) == 1


def test_a_failing_chunk_fails_the_run(tmp_path) -> None:
    root, probe, _receipts = _repo(tmp_path, weight=1000)
    probe.write_text(probe.read_text(encoding="utf-8").replace(
        'def test_gamma():\n    _mark("gamma")', 'def test_gamma():\n    raise AssertionError("gamma broke")'),
        encoding="utf-8")

    result = _run(root, probe, "--split-over", "300")

    assert result.returncode == 1
    assert "gamma broke" in result.stdout


def test_slice_weights_sum_a_split_files_chunks_within_one_log() -> None:
    sys.path.insert(0, str(_REAL.parent))
    try:
        import scripts.run_tests_parallel as rtp
    finally:
        sys.path.remove(str(_REAL.parent))
    log = "\n".join(
        f"[ 50.0% |     1/~4 | ✓1 | ✗0] ✓ tests/e2e/test_heavy.py (3✓, {wall}s)" for wall in (250.0, 260.0, 270.0, 240.0)
    )
    # Four chunks of ~255 s are one ~1,020 s file, not a 255 s one that would stop being split.
    assert rtp._slice_weights_from_logs([log, log]) == {"tests/e2e/test_heavy.py": 1024}
