"""Tests that Windows service tools in gateway_runtime_service resolve to System32."""

import os
import subprocess
import time
from types import SimpleNamespace

from hermes_cli import gateway_runtime_service as grs


def test_run_resolves_system32_exe_on_windows(tmp_path, monkeypatch):
    sys32 = tmp_path / "System32"
    sys32.mkdir()
    whoami = sys32 / "whoami.exe"
    whoami.write_text("", encoding="utf-8")

    monkeypatch.setattr(grs.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))

    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = list(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    grs._run(["whoami.exe", "/USER", "/FO", "CSV", "/NH"], time.monotonic() + 5)

    assert seen["argv"][0] == os.path.join(str(tmp_path), "System32", "whoami.exe")
    assert seen["argv"][1:] == ["/USER", "/FO", "CSV", "/NH"]


def test_run_falls_back_to_bare_exe_when_missing_in_system32(tmp_path, monkeypatch):
    monkeypatch.setattr(grs.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))

    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = list(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    grs._run(["schtasks.exe", "/Query"], time.monotonic() + 5)

    assert seen["argv"] == ["schtasks.exe", "/Query"]
