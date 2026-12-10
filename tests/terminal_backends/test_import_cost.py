"""Resolving the agent's cwd (``agent.runtime_cwd`` → ``terminal_backends.terminal_scope``) runs on
every ``hermes skills ...`` start. It once pulled in ``agent.model_metadata`` for one constant, and
that module's import loads every model-provider plugin (~0.17 s a start)."""

import subprocess
import sys
from pathlib import Path


def test_terminal_scope_import_loads_no_provider_plugins():
    code = (
        "import sys, terminal_backends.terminal_scope\n"
        "loaded = sorted(m for m in sys.modules if m == 'agent.model_metadata' or m.startswith('providers.'))\n"
        "print(loaded)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=Path(__file__).resolve().parents[2])
    assert result.stdout.strip() == "[]", result.stdout
