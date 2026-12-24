"""The plugin host child activates the committed runtime before any plugin import.

The child starts as ``python -P -m hermes_cli.plugin_host_child`` with only the
repo root on PYTHONPATH, so third-party packages from the committed
package-manager runtime are not importable until something activates it. The
gateway and CLI do this through ``hermes_bootstrap`` before importing
``hermes_cli``; without the same module-level import here, a plugin that
imports a third-party dependency at startup (conduit_push -> ruamel.yaml)
dies inside the child before any handler runs. Same lineage as #138878,
#122490 and #125654: entrypoints dying on ``No module named 'ruamel'`` when
the PM runtime was never activated. A stub bootstrap placed first on
PYTHONPATH proves the module import activates it — the same fixture precedent
as the desktop CLI wrapper tests.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _child_import_report(tmp_path: Path) -> str:
    """Run one child import and report whether the stub bootstrap was activated."""
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "hermes_bootstrap.py").write_text("STUBBED = True\n")
    # The test environment resolves hermes_cli natively (editable source checkout);
    # only the stub needs PYTHONPATH, placed first so it shadows the real bootstrap.
    env = {**os.environ, "PYTHONPATH": str(stub_dir)}
    proc = subprocess.run(
        [sys.executable, "-P", "-c", "\n".join([
            "import sys",
            "import hermes_cli.plugin_host_child",
            "mod = sys.modules.get('hermes_bootstrap')",
            "print('STUBBED' if getattr(mod, 'STUBBED', False) else 'NOT-STUBBED')",
        ])],
        capture_output=True, text=True, env=env, cwd=str(tmp_path), check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip().splitlines()[-1]


def test_plugin_host_child_activates_bootstrap_on_import(tmp_path):
    assert _child_import_report(tmp_path) == "STUBBED"
