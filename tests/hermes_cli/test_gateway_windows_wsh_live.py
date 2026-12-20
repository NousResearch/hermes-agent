"""Live Windows probe: the Startup ``.lnk`` shortcut written via COM ``IShellLinkW`` launches the
GUI launcher under a non-ASCII directory with zero VBScript/WSH files (#143547, #107197).

Runs only on real Windows. Writes the shortcut through production ``_install_startup_entry`` under
a temp APPDATA, parses it back with ``lnk_command``, and launches it via ``pythonw.exe -I``.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import gateway_windows
from hermes_cli.gateway_migrate_backends_windows import lnk_command
from tests.waiting import wait_until


@pytest.mark.platforms("windows")
def test_startup_shortcut_launches_a_target_under_a_non_ascii_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    service_dir = tmp_path / "方舟 Usuário" / "gateway-service"
    service_dir.mkdir(parents=True)
    marker = service_dir / "ran.txt"
    stub = service_dir / "stub.py"
    stub.write_text(f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ok', encoding='utf-8')\n", encoding="utf-8")
    script_path = service_dir / "gateway.cmd"
    spec = gateway_windows.launcher_spec_path(script_path)
    spec.write_text(json.dumps({
        "version": 1,
        "hermes_home": str(service_dir.parent),
        "working_dir": str(service_dir),
        "env": {"HERMES_HOME": str(service_dir.parent)},
        "pythonpath": [],
        "argv": [sys.executable, str(stub)],
    }, ensure_ascii=False), encoding="utf-8")

    entry = gateway_windows._install_startup_entry(script_path)
    assert entry.suffix.lower() == ".lnk"
    assert not list(entry.parent.glob("*.vbs"))
    parsed = lnk_command(entry.read_bytes())
    assert parsed is not None and Path(parsed[0]).name.lower() == "pythonw.exe"
    assert "--startup" in parsed and str(spec) in parsed

    run = subprocess.run(parsed, capture_output=True, text=True, timeout=60, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    wait_until(marker.exists, timeout=30, what="the Startup shortcut to launch the target under the non-ASCII directory")
