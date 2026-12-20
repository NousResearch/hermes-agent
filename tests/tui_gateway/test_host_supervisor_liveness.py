"""Regression tests for tui_gateway.host_supervisor._pid_alive liveness delegation."""

from __future__ import annotations

import os
from unittest.mock import Mock

import pytest

from tui_gateway import host_supervisor


@pytest.mark.parametrize("stage", ["_validate_hello", "_persist_registry"])
def test_failed_start_reaps_child_and_allows_retry(monkeypatch, tmp_path, stage):
    sup = host_supervisor.HostSupervisor(autostart=False, registry_path=tmp_path / "host.json")
    proc = Mock(pid=42)
    proc.poll.return_value = None
    monkeypatch.setattr(host_supervisor.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(sup, "_drain_stdout", lambda p: sup._handle_host_frame({"type": "hello"}))
    monkeypatch.setattr(sup, "_drain_stderr", lambda p: None)
    monkeypatch.setattr(sup, "_wait_for_exit", lambda p: None)
    with monkeypatch.context() as patch:
        patch.setattr(sup, stage, Mock(side_effect=RuntimeError("startup failed")))
        with pytest.raises(RuntimeError, match="startup failed"):
            sup.start()
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()
    assert not sup.is_running()
    sup.start()
    assert sup.is_running()


def test_host_supervisor_pid_alive_delegates_to_pid_exists_stdlib(monkeypatch):
    seen: list[int] = []

    def fake_exists(pid: int) -> bool:
        seen.append(pid)
        return pid == 4242

    def forbid_kill(*_args, **_kwargs):
        raise AssertionError("raw os.kill must not be called")

    monkeypatch.setattr(host_supervisor, "pid_exists_stdlib", fake_exists)
    monkeypatch.setattr(os, "kill", forbid_kill)

    assert host_supervisor._pid_alive(0) is False
    assert host_supervisor._pid_alive(-5) is False
    assert host_supervisor._pid_alive(4242) is True
    assert host_supervisor._pid_alive(9999) is False
    assert seen == [4242, 9999]
