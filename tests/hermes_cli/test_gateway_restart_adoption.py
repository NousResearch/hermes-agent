"""Restart's home adoption after the unit refresh (``systemd_restart``): system scope only."""

from __future__ import annotations

import pytest

from gateway import status
from hermes_cli import gateway as gw

pytestmark = pytest.mark.platforms("linux")


def test_user_restart_never_reads_the_system_unit(tmp_path, monkeypatch):
    """Restarting a valid user unit reaches its PID whatever the system fragment holds (here a legacy
    non-UTF-8 comment): the post-refresh adoption fallback belongs to system scope."""
    own, other = tmp_path / "user.service", tmp_path / "system.service"
    own.write_text("[Service]\nType=simple\nExecStart=/usr/bin/true\n", encoding="utf-8")
    other.write_bytes(b"[Unit]\n# old local note: \xe9\n[Service]\nExecStart=/usr/bin/true\n")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: other if system else own)
    monkeypatch.setattr(gw, "_systemd_scope_preamble", lambda action, system, **kw: False)
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **kw: own.read_text(encoding="utf-8"))
    monkeypatch.setattr(gw, "_retire_hermes_replace_dropin", lambda **kw: False)
    monkeypatch.setattr(status, "get_running_pid", lambda **kw: 5151)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")
    seen = []
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action", lambda system, pid: seen.append((system, pid)))

    gw.systemd_restart(system=False)

    assert seen == [(False, 5151)]


def test_systemd_restart_starts_a_unit_that_was_not_running_the_gateway(monkeypatch):
    """Start at login was turned on while the gateway ran: nothing relaunches it, so waiting for that is down time."""
    calls = []
    for name, value in {
        "_systemd_scope_preamble": lambda *args, **_: False,
        "refresh_systemd_unit_if_needed": lambda system=False: None,
        "_get_restart_exit_wait_budget": lambda: 27.0,
        "_graceful_restart_via_sigusr1": lambda pid, timeout, **_: True,
        "_read_systemd_unit_properties": lambda **_: {"ActiveState": "inactive", "MainPID": "0"},
        "_run_systemctl": lambda args, **_: calls.append(args[0]),
        "_wait_for_systemd_service_restart": lambda **_: calls.append("wait") or True,
    }.items():
        monkeypatch.setattr(gw, name, value)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: 654)

    gw.systemd_restart()

    assert calls == ["reset-failed", "start", "wait"]
