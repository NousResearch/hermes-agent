"""scripts/run_tests/precompile.py: which sources run_tests.sh pre-compiles, and that a failure is visible."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "run_tests" / "precompile.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_tests_precompile_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_sources_pytest_does_not_rewrite_are_compiled() -> None:
    paths = [
        "agent/loop.py", "tests/waiting.py", "tests/_fixtures/home.py", "scripts/run_tests_parallel.py",
        "tests/agent/test_loop.py", "tests/conftest.py", "conftest.py", "tests/gateway/conftest.py",
        "tests/e2e/smoke_test.py", "README.md", "agent/test_utils_helper.txt",
        # Only the basename decides: a product directory named like a test is still product code.
        "tests/test_helpers/util.py",
    ]
    assert _load().plain_sources(paths) == [
        "agent/loop.py", "tests/waiting.py", "tests/_fixtures/home.py", "scripts/run_tests_parallel.py",
        "tests/test_helpers/util.py",
    ]


def test_paths_are_read_nul_separated_and_decoded_like_the_filesystem() -> None:
    raw = b"a.py\0dir with space/b.py\0caf\xc3\xa9.py\0\0"
    assert _load().read_paths(raw) == ["a.py", "dir with space/b.py", "café.py"]


def test_compiles_plain_sources_and_reports_each_failure(tmp_path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "test_mod.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "pkg" / "conftest.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "broken.py").write_text("def (:\n", encoding="utf-8")
    listing = b"\0".join([b"pkg/mod.py", b"pkg/test_mod.py", b"pkg/conftest.py", b"pkg/broken.py"]) + b"\0"

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPYCACHEPREFIX"}  # .pyc next to the source
    result = subprocess.run([sys.executable, str(_SCRIPT)], cwd=tmp_path, input=listing, env=env,
                            capture_output=True, timeout=120, check=False)

    out = result.stdout.decode()
    assert result.returncode == 1, out + result.stderr.decode()
    assert "precompiled 1/2 files" in out
    assert "1 failed to compile: pkg/broken.py" in out
    compiled = sorted(p.name.split(".")[0] for p in (tmp_path / "pkg" / "__pycache__").glob("*.pyc"))
    assert compiled == ["mod"]


def test_deleted_sources_are_not_counted_as_precompiled(tmp_path) -> None:
    (tmp_path / "present.py").write_bytes(b"VALUE = 1\n")
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=tmp_path, input=b"present.py\0deleted.py\0",
        capture_output=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert "precompiled 1/1 files" in result.stdout.decode()
