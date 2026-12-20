"""A disabled Scheduled Task (#125437 M): a gateway whose task was disabled never starts, and the bare
``service_disabled`` code said nothing about why or how back. Real Task Scheduler on Windows."""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

import pytest


@pytest.mark.platforms("windows")
def test_a_disabled_gateway_task_names_itself_and_the_way_back(tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli.gateway_runtime_service import RuntimeStartError
    from hermes_cli.gateway_windows import _build_gateway_launcher_spec, _build_scheduled_task_xml

    home = tmp_path / "custom-hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    name = service._windows_task_name(home)
    user = subprocess.run(["whoami"], capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    script = home / "gateway.launcher.json"
    script.write_text(_build_gateway_launcher_spec(sys.executable, str(home), str(home), ""), encoding="utf-8")
    definition = tmp_path / "task.xml"
    definition.write_text(_build_scheduled_task_xml(name, script, user), encoding="utf-16")
    schtasks = shutil.which("schtasks") or "schtasks"
    for argv in ([schtasks, "/Create", "/F", "/TN", name, "/XML", str(definition)],
                 [schtasks, "/Change", "/TN", name, "/DISABLE"]):
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False)
        assert done.returncode == 0, (argv, done.stdout, done.stderr)
    try:
        with pytest.raises(RuntimeStartError) as caught:
            service._windows(home, time.monotonic() + 60)
    finally:
        subprocess.run([schtasks, "/Delete", "/F", "/TN", name], capture_output=True, text=True, timeout=60,
                       check=False)
    assert caught.value.reason == "service_disabled"
    assert f'"{name}"' in (caught.value.detail or "") and "/ENABLE" in (caught.value.detail or "")
