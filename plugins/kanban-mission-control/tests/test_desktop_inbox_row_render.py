"""Run the node render test of the desktop pane (InboxRow + DecideView)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "test_inbox_row_render.mjs"


def test_inbox_row_and_decide_view_render_their_content():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed on this host")
    desktop = HERE.parents[2] / "apps" / "desktop" / "node_modules" / "react"
    if not desktop.exists():
        pytest.skip("apps/desktop/node_modules/react not installed")
    proc = subprocess.run([node, str(SCRIPT)], capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, f"render test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "FAIL" not in proc.stdout, proc.stdout
