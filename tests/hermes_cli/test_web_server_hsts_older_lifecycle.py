"""The dashboard module still imports beside a lifecycle module from before ``dashboard.hsts``.

A gateway updated in place keeps the ``web_server_lifecycle`` it loaded at boot and imports the new
``web_server`` when the dashboard is first opened. A name the old module lacks must not be needed at
import: the mount would fail for everyone, whether or not the setting is on.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Its own interpreter: only a first import shows this, and other test files may have loaded the dashboard here.
_CHILD = """
from hermes_cli import web_server_lifecycle
del web_server_lifecycle.hsts_app
from hermes_cli import web_server
assert web_server.app is not None
"""


def test_the_dashboard_imports_beside_a_lifecycle_module_without_the_new_name():
    child = subprocess.run([sys.executable, "-c", _CHILD], cwd=REPO, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", check=False, timeout=120)

    assert child.returncode == 0, child.stdout + child.stderr
