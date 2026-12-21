"""The root conftest resets product-module state without importing those modules into every test process."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_PROBE_ENV = "HERMES_TEST_LAZY_CONFTEST_PROBE"
# Modules the root conftest's autouse fixtures reset through ``sys.modules.get``; each used to be imported eagerly.
_RESET_ONLY_TARGETS = ("agent.moa_loop", "hermes_cli.plugins", "tools.computer_use.tool")


@pytest.mark.skipif(not os.environ.get(_PROBE_ENV), reason="runs only inside the subprocess below")
def test_probe_no_reset_only_target_is_imported():
    assert [name for name in _RESET_ONLY_TARGETS if name in sys.modules] == []


def test_a_single_leaf_file_loads_no_reset_only_target():
    repo = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", "probe",
         str(Path(__file__).relative_to(repo))],
        cwd=repo, env={**os.environ, _PROBE_ENV: "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "1 passed" in result.stdout
