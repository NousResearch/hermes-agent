"""``gateway restart --when-idle`` schedules restart_when_idle instead of refusing live work."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_when_idle_skips_the_live_session_refusal(monkeypatch):
    from hermes_cli import gateway_restart_idle_cmd as idle

    scheduled = []
    monkeypatch.setattr(idle, "schedule_restart_when_idle", lambda args: scheduled.append(args))
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.refuse_while_sessions_live",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("live-session refusal must not run")),
    )
    args = SimpleNamespace(when_idle=True, interrupt=False)
    idle.apply_restart_live_session_policy(args)
    assert scheduled == [args]


def test_yes_still_uses_the_live_session_guard(monkeypatch):
    from hermes_cli import gateway_restart_idle_cmd as idle

    seen = []
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.refuse_while_sessions_live",
        lambda verb, args: seen.append((verb, args.interrupt)),
    )
    args = SimpleNamespace(when_idle=True, interrupt=True)
    idle.apply_restart_live_session_policy(args)
    assert seen == [("restart", True)]


def test_schedule_exits_when_the_gateway_does_not_accept(monkeypatch, capsys):
    from hermes_cli import gateway_restart_idle_cmd as idle

    monkeypatch.setattr(idle, "get_hermes_home", lambda: "/no/such/home", raising=False)
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control",
        lambda *a, **k: {"scheduled": False, "detail": "socket down"},
    )
    # schedule imports get_hermes_home from hermes_cli.gateway at call time
    monkeypatch.setattr("hermes_cli.gateway.get_hermes_home", lambda: "/no/such/home")
    with pytest.raises(SystemExit) as exited:
        idle.schedule_restart_when_idle(SimpleNamespace())
    assert exited.value.code == 1
    assert "socket down" in capsys.readouterr().out + capsys.readouterr().err


def test_restart_parser_accepts_when_idle():
    from hermes_cli.main import _build_cli_parser

    parser, _ = _build_cli_parser()
    args = parser.parse_args(["gateway", "restart", "--when-idle", "--detach"])
    assert args.when_idle is True
    assert args.detach is True
    assert args.interrupt is False
