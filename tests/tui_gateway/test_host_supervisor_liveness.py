"""Regression tests for tui_gateway.host_supervisor._pid_alive liveness delegation."""

from __future__ import annotations

import os

from tui_gateway import host_supervisor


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
