"""``gateway restart --when-idle`` schedules restart_when_idle instead of refusing live work."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


def test_when_idle_returns_true_only_after_a_scheduled_restart(monkeypatch):
    from hermes_cli import gateway_restart_idle_cmd as idle

    monkeypatch.setattr(idle, "schedule_restart_when_idle", lambda args: "scheduled")
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.refuse_while_sessions_live",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("live-session refusal must not run")),
    )
    args = SimpleNamespace(when_idle=True, interrupt=False, all=False)
    assert idle.apply_restart_live_session_policy(args) is True


def test_unsupported_idle_restart_falls_through_to_the_live_session_guard(monkeypatch):
    from hermes_cli import gateway_restart_idle_cmd as idle

    seen = []
    monkeypatch.setattr(idle, "schedule_restart_when_idle", lambda args: "unsupported")
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.refuse_while_sessions_live",
        lambda verb, args: seen.append(verb),
    )
    args = SimpleNamespace(when_idle=True, interrupt=False, all=False)
    assert idle.apply_restart_live_session_policy(args) is False
    assert seen == ["restart"]


def test_yes_still_uses_the_live_session_guard(monkeypatch):
    from hermes_cli import gateway_restart_idle_cmd as idle

    seen = []
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.refuse_while_sessions_live",
        lambda verb, args: seen.append((verb, args.interrupt)),
    )
    args = SimpleNamespace(when_idle=True, interrupt=True, all=False)
    assert idle.apply_restart_live_session_policy(args) is False
    assert seen == [("restart", True)]


def test_when_idle_rejects_all(monkeypatch):
    from hermes_cli import gateway_restart_idle_cmd as idle

    args = SimpleNamespace(when_idle=True, interrupt=False, all=True)
    with pytest.raises(SystemExit) as exited:
        idle.apply_restart_live_session_policy(args)
    assert exited.value.code == 2


@pytest.mark.parametrize("error", [None, "unknown verb: 'restart-when-idle'"])
def test_unknown_verb_or_missing_socket_is_unsupported(monkeypatch, error):
    from hermes_cli import gateway_restart_idle_cmd as idle

    monkeypatch.setattr("hermes_cli.gateway.get_hermes_home", lambda: "/no/such/home")
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control_response",
        lambda *a, **k: (None, error is not None, error),
    )
    assert idle.schedule_restart_when_idle(SimpleNamespace()) == "unsupported"


def test_schedule_success_returns_scheduled(monkeypatch, capsys):
    from hermes_cli import gateway_restart_idle_cmd as idle

    monkeypatch.setattr("hermes_cli.gateway.get_hermes_home", lambda: "/no/such/home")
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control_response",
        lambda *a, **k: ({"scheduled": True, "waiting_on": [{"kind": "turn"}]}, True, None),
    )
    assert idle.schedule_restart_when_idle(SimpleNamespace()) == "scheduled"
    assert "Restart scheduled" in capsys.readouterr().out


def test_schedule_exits_when_the_gateway_understood_and_refused(monkeypatch, capsys):
    from hermes_cli import gateway_restart_idle_cmd as idle

    monkeypatch.setattr("hermes_cli.gateway.get_hermes_home", lambda: "/no/such/home")
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control_response",
        lambda *a, **k: ({"scheduled": False, "detail": "already stopping"}, True, None),
    )
    with pytest.raises(SystemExit) as exited:
        idle.schedule_restart_when_idle(SimpleNamespace())
    assert exited.value.code == 1
    assert "already stopping" in capsys.readouterr().out + capsys.readouterr().err


def test_cmd_restart_returns_before_the_hard_restart(monkeypatch):
    from hermes_cli import gateway as gateway_cli

    monkeypatch.setattr(gateway_cli, "_refuse_from_inside_gateway", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.profile_lifecycle", lambda *a, **k: False)
    monkeypatch.setattr(gateway_cli, "_guard_named_profile_under_multiplexer", lambda **k: None)
    monkeypatch.setattr(
        "hermes_cli.gateway_restart_idle_cmd.apply_restart_live_session_policy",
        lambda args: True,
    )
    monkeypatch.setattr(
        gateway_cli, "_dispatch_via_service_manager_if_s6",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("hard restart must not run")),
    )
    args = SimpleNamespace(system=False, all=False, force=False, when_idle=True, interrupt=False, detach=True)
    gateway_cli._cmd_restart(args)


def test_restart_parser_accepts_when_idle():
    from hermes_cli.main import _build_cli_parser

    parser, _ = _build_cli_parser()
    args = parser.parse_args(["gateway", "restart", "--when-idle", "--detach"])
    assert args.when_idle is True
    assert args.detach is True
    assert args.interrupt is False


def test_restart_when_idle_handler_schedules_and_is_idempotent(monkeypatch):
    from gateway.restart_when_idle import restart_when_idle_handler

    loop = asyncio.new_event_loop()
    calls = []

    class Runner:
        _restart_requested = False

        def _describe_active_work(self):
            return [{"kind": "turn"}]

    def fake_request(runner, *, detached, via_service):
        calls.append((detached, via_service))
        runner._restart_requested = True
        return len(calls) == 1

    import gateway.restart_when_idle as idle_mod
    monkeypatch.setattr(idle_mod, "request_restart", fake_request)
    handler = restart_when_idle_handler(Runner(), loop)
    thread_result = []

    def run():
        thread_result.append(handler({}))
        thread_result.append(handler({}))
        loop.call_soon_threadsafe(loop.stop)

    import threading
    worker = threading.Thread(target=run)
    worker.start()
    loop.run_forever()
    worker.join(timeout=5)
    loop.close()
    assert thread_result[0]["scheduled"] is True
    assert thread_result[1]["scheduled"] is True
    assert len(calls) == 2


def test_restart_when_idle_handler_reports_a_timeout():
    from gateway.restart_when_idle import restart_when_idle_handler

    loop = asyncio.new_event_loop()
    answer = restart_when_idle_handler(SimpleNamespace(), loop, timeout=0.05)({})
    loop.close()
    assert answer == {"scheduled": False, "waiting_on": [], "detail": "restart-when-idle request timed out"}


def test_restart_when_idle_handler_reports_a_closed_loop():
    from gateway.restart_when_idle import restart_when_idle_handler

    loop = asyncio.new_event_loop()
    loop.close()
    answer = restart_when_idle_handler(SimpleNamespace(), loop)({})
    assert answer["scheduled"] is False
    assert "closed" in answer["detail"]
