"""Regression tests for consolidating ad-hoc os.kill(pid, 0) probes onto pid_exists_stdlib."""

from __future__ import annotations

import builtins
import os
import sys

from agent.proxy_sources import iron_proxy
from gateway import delivery_ledger
from hermes_cli import auth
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


def test_auth_lock_holder_hint_filters_dead_pids_cross_platform(tmp_path, monkeypatch):
    lock_file = tmp_path / "auth.lock"
    dead_pid = os.getpid() + 100000
    lock_file.write_text(f"{dead_pid}\n", encoding="utf-8")

    monkeypatch.setattr(auth.os, "name", "nt")
    monkeypatch.setattr(auth, "pid_exists_stdlib", lambda _pid: False)
    assert auth._lock_holder_hint(lock_file) == ""

    monkeypatch.setattr(auth, "pid_exists_stdlib", lambda pid: pid == dead_pid)
    assert f"pid {dead_pid}" in auth._lock_holder_hint(lock_file)


def test_delivery_ledger_fallback_uses_pid_exists_stdlib_when_status_unavailable(monkeypatch):
    real_import = builtins.__import__

    def fail_gateway_status(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "gateway.status":
            raise ImportError("gateway.status unavailable")
        return real_import(name, globals, locals, fromlist, level)

    seen: list[int] = []
    monkeypatch.setattr(delivery_ledger, "_start_time", lambda _pid: None)
    monkeypatch.setattr(builtins, "__import__", fail_gateway_status)
    monkeypatch.delitem(sys.modules, "gateway.status", raising=False)
    import hermes_cli._subprocess_compat as compat

    monkeypatch.setattr(compat, "pid_exists_stdlib", lambda pid: (seen.append(pid), pid == 5151)[1])

    assert delivery_ledger._owner_alive(5151, None) is True
    assert delivery_ledger._owner_alive(6161, None) is False
    assert seen == [5151, 6161]


def test_iron_proxy_pid_alive_short_circuits_dead_pid_via_pid_exists_stdlib(monkeypatch):
    called: list[int] = []
    monkeypatch.setattr(iron_proxy, "pid_exists_stdlib", lambda pid: (called.append(pid), False)[1])
    assert iron_proxy._pid_alive(7777) is False
    assert called == [7777]
