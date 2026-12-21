"""The root conftest patches product modules without importing them into every test process."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._fixtures.import_hooks import when_imported

_PROBE_ENV = "HERMES_TEST_LAZY_CONFTEST_PROBE"
# Modules the root conftest's autouse fixtures patch or reset; each used to be imported eagerly.
_FIXTURE_TARGETS = (
    "agent.moa_loop",
    "hermes_cli.plugins",
    "hermes_cli.voice",
    "hermes_cli.kanban_db_dispatch",
    "tools.computer_use.tool",
)


@pytest.mark.skipif(not os.environ.get(_PROBE_ENV), reason="runs only inside the subprocess below")
def test_probe_no_fixture_target_is_imported():
    assert [name for name in _FIXTURE_TARGETS if name in sys.modules] == []


def test_a_test_that_imports_nothing_loads_no_fixture_target():
    repo = Path(__file__).resolve().parent.parent
    env = {**os.environ, _PROBE_ENV: "1"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"{Path(__file__).relative_to(repo)}::test_probe_no_fixture_target_is_imported"],
        cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "1 passed" in result.stdout


def test_a_module_imported_mid_test_is_patched_until_monkeypatch_undoes(tmp_path, monkeypatch):
    (tmp_path / "lazy_target_mod.py").write_text("VALUE = 'real'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "lazy_target_mod", raising=False)
    calls = []

    def patch(module):
        calls.append(module)
        monkeypatch.setattr(module, "VALUE", "patched")

    when_imported(monkeypatch, "lazy_target_mod", patch)
    from lazy_target_mod import VALUE  # the import under test

    assert VALUE == "patched"
    del sys.modules["lazy_target_mod"]  # what a patch.dict(sys.modules) exit does to a module imported inside it
    fresh = importlib.import_module("lazy_target_mod")
    assert fresh.VALUE == "patched"
    assert importlib.reload(fresh).VALUE == "real"  # a reload discards a fixture patch, as it always did
    assert len(calls) == 2
