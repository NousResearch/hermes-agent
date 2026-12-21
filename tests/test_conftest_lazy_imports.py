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
    "hermes_cli.kanban_db_dispatch",
    "tools.computer_use.tool",
)
_probe_only = pytest.mark.skipif(not os.environ.get(_PROBE_ENV), reason="runs only inside the subprocess below")


@_probe_only
def test_probe_1_no_fixture_target_is_imported():
    assert [name for name in _FIXTURE_TARGETS if name in sys.modules] == []


@_probe_only
def test_probe_2_a_fixture_patches_its_target_when_the_test_imports_it():
    from hermes_cli import kanban_db_dispatch

    assert kanban_db_dispatch._system_memory_sample is dict


def test_a_single_leaf_file_loads_no_fixture_target_and_still_gets_the_patches():
    repo = Path(__file__).resolve().parent.parent
    env = {**os.environ, _PROBE_ENV: "1"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", "probe",
         str(Path(__file__).relative_to(repo))],
        cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "2 passed" in result.stdout


def test_a_module_imported_mid_test_is_patched_until_monkeypatch_undoes(tmp_path, monkeypatch):
    (tmp_path / "lazy_target_mod.py").write_text("VALUE = 'real'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "lazy_target_mod", raising=False)
    calls = []

    with pytest.MonkeyPatch.context() as fixture_mp:  # stands in for one test's monkeypatch

        def patch(module):
            calls.append(module)
            fixture_mp.setattr(module, "VALUE", "patched")

        when_imported(fixture_mp, "lazy_target_mod", patch)
        from lazy_target_mod import VALUE  # the import under test

        assert VALUE == "patched"
        del sys.modules["lazy_target_mod"]  # what a patch.dict(sys.modules) exit does to a module imported inside it
        fresh = importlib.import_module("lazy_target_mod")
        assert fresh.VALUE == "patched"
        assert importlib.reload(fresh).VALUE == "real"  # a reload discards a fixture patch, as it always did
        fresh.VALUE = "patched"

    assert fresh.VALUE == "real"  # undone with the monkeypatch
    del sys.modules["lazy_target_mod"]
    assert importlib.import_module("lazy_target_mod").VALUE == "real"  # nothing left armed for the next test
    assert len(calls) == 2
