"""macOS process start time: avoid psutil's create_time(), which can wedge (#111922)."""
import subprocess
import sys
from datetime import datetime

import pytest

from gateway import status


class _PS:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout


def test_macos_ps_start_time_parses_lstart(monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        seen["timeout"] = kw.get("timeout")
        return _PS(stdout="Wed Dec 16 22:50:52 2026\n")

    monkeypatch.setattr(status.subprocess, "run", fake_run)
    got = status._macos_ps_start_time(4242)
    assert got == round(datetime(2026, 12, 16, 22, 50, 52).timestamp() * 100)
    assert seen["argv"][:3] == ["/bin/ps", "-o", "lstart="] and "4242" in seen["argv"]
    assert seen["timeout"] and seen["timeout"] <= 5


def test_macos_ps_start_time_empty_output_is_none(monkeypatch):
    monkeypatch.setattr(status.subprocess, "run", lambda *a, **k: _PS(returncode=1, stdout=""))
    assert status._macos_ps_start_time(4242) is None


def test_macos_ps_start_time_timeout_is_none(monkeypatch):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired("ps", 5)

    monkeypatch.setattr(status.subprocess, "run", boom)
    assert status._macos_ps_start_time(4242) is None


def test_darwin_prefers_ps_branch(monkeypatch):
    monkeypatch.setattr(status.sys, "platform", "darwin")
    monkeypatch.setattr(status, "process_start_time_stdlib", lambda pid: None)
    monkeypatch.setattr(status, "_macos_ps_start_time", lambda pid: 424242)
    assert status._get_process_start_time(1) == 424242


def test_darwin_falls_back_to_psutil_when_ps_fails(monkeypatch):
    monkeypatch.setattr(status.sys, "platform", "darwin")
    monkeypatch.setattr(status, "process_start_time_stdlib", lambda pid: None)
    monkeypatch.setattr(status, "_macos_ps_start_time", lambda pid: None)

    class _Proc:
        pass

    class _Psutil:
        class Error(Exception):
            pass

        def Process(self, pid):
            return _Proc()

    monkeypatch.setitem(sys.modules, "psutil", _Psutil())
    from hermes_cli import process_identity

    monkeypatch.setattr(process_identity, "process_birth", lambda proc: 1797434997.08)
    assert status._get_process_start_time(1) == 179743499708


def test_supervised_gateway_probe_is_cached_per_process(monkeypatch):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_SUPERVISED_GATEWAY_CACHE", None)
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    calls = []

    from gateway import restart
    monkeypatch.setattr(restart, "is_supervised_gateway_launch", lambda: calls.append(1) or True)
    monkeypatch.setattr(
        "gateway.status.get_running_pid", lambda **kw: systemd_scope.os.getpid()
    )
    assert systemd_scope._is_supervised_gateway_process() is True
    assert systemd_scope._is_supervised_gateway_process() is True
    assert len(calls) == 1


def test_supervised_gateway_probe_false_when_env_missing(monkeypatch):
    from gateway import systemd_scope

    monkeypatch.delenv("_HERMES_GATEWAY", raising=False)
    assert systemd_scope._is_supervised_gateway_process() is False
