"""The plugin host child must be importable before ``hermes_bootstrap`` runs.

The host spawns ``[sys.executable, "-P", "-m", "hermes_cli.plugin_host_child"]`` on the
store interpreter, whose own site-packages has none of Hermes' dependencies: they are
selected in-process by ``hermes_bootstrap`` -> ``activate_dependencies``, which
``plugin_host_child.main()`` imports after ``_take_protocol_streams()``. A top-level
import whose chain reaches a third-party package (``hermes_cli.plugins_manifest`` ->
``utils.files`` -> ``hermes_yaml`` -> ``ruamel.yaml``) kills the child before that, and
every plugin route for the profile then answers 502. ``-S`` hides site-packages, so
this import runs in the same dependency-less state the child is spawned in.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def test_plugin_host_child_imports_without_site_packages():
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-S", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import hermes_cli.plugin_host_child",
         str(_REPO)],
        cwd=str(_REPO), env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, f"hermes_cli.plugin_host_child must import before bootstrap runs:\n{proc.stderr}"
