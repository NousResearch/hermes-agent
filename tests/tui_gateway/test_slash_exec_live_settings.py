"""``slash.exec`` /reasoning and /yolo change the LIVE session, not a slash-worker copy.

The slash worker is a separate HermesCLI: a worker run of ``/reasoning high`` or ``/yolo`` reported
the change while the session's agent kept its old effort and its approvals (ported from
rlaope/oh-my-hermes#2729, MIT, which had to route around it in its own TUI).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from tui_gateway import server


def _exec(sid: str, command: str) -> dict:
    return server._methods["slash.exec"]("rid", {"session_id": sid, "command": command})


def test_slash_reasoning_and_yolo_reach_the_live_session() -> None:
    from approval.gate import is_session_yolo_enabled
    from approval.yolo import toggle_session_yolo

    agent = SimpleNamespace(reasoning_config=None, service_tier=None, model="m", provider="p",
                            session_id="live-key")
    session = {"session_key": "live-key", "agent": agent, "history": [], "slash_worker": None}
    worker_spawn = patch.object(server, "_SlashWorker", side_effect=AssertionError("worker must not run"))
    try:
        with patch.dict(server._sessions, {"s1": session}), worker_spawn, \
                patch.object(server, "_write_config_key") as write_key, \
                patch.object(server, "_persist_live_session_runtime"), patch.object(server, "_emit"), \
                patch.object(server, "_session_db"):
            out = _exec("s1", "/reasoning high")["result"]["output"]
            assert "high" in out and agent.reasoning_config == {"enabled": True, "effort": "high"}
            write_key.assert_not_called()  # session scope: config.yaml untouched

            for typo, usage in (("/yolo of", "Usage: /yolo [on|off]"), ("/reasoning hihg", "Usage: /reasoning <")):
                assert usage in _exec("s1", typo)["result"]["output"]
            assert not is_session_yolo_enabled("live-key")  # a typo never turns approvals off
            assert agent.reasoning_config == {"enabled": True, "effort": "high"}
            assert "ON" in _exec("s1", "/yolo")["result"]["output"]
            assert is_session_yolo_enabled("live-key")
            assert "OFF" in _exec("s1", "/yolo off")["result"]["output"]
            assert not is_session_yolo_enabled("live-key")
    finally:
        toggle_session_yolo("live-key", False)


def test_mistyped_yolo_changes_nothing_in_the_cli_and_messaging(monkeypatch) -> None:
    import asyncio

    import cli
    from approval.gate import is_session_yolo_enabled
    from gateway.platforms.base import MessageEvent
    from gateway.slash_commands import GatewaySlashCommandsMixin

    said = []
    monkeypatch.setattr(cli, "_cprint", said.append)
    host = SimpleNamespace(session_id="typo-key", _toggle_yolo=lambda *a: said.append(a))
    for typed in ("/yolo of", "/yolo off", "/yolo"):
        cli.HermesCLI._cmd_yolo(host, typed)
    assert said == ["  Usage: /yolo [on|off]", (False,), ()]

    # The runner stand-in has no attributes: a typo is answered before any state is read.
    reply = asyncio.run(GatewaySlashCommandsMixin._handle_yolo_command(SimpleNamespace(), MessageEvent(text="/yolo of")))
    assert "Usage: /yolo [on|off]" in str(reply)
    assert not is_session_yolo_enabled("typo-key")
