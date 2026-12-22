"""``/approvals`` from TUI/Desktop (``slash.exec``) runs against the live gateway session, not the slash worker.

The worker is a separate process: a ``preapproved`` it turned on would live only in its memory while the live
session's gate kept prompting. These drive the real RPC and the real gate under the live session's key.
"""

from __future__ import annotations

import threading

import pytest

from approval import context as approval_context
from approval import gate
from approval import preapproved
from hermes_cli import config as hermes_config
from tui_gateway import server

SID, KEY = "approvals-live-sid", "approvals-live-key"


@pytest.fixture
def live_chat(monkeypatch):
    for name in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 5})
    monkeypatch.setattr(hermes_config, "set_config_value", lambda *a: pytest.fail("the profile was written"))
    monkeypatch.setattr(server, "_slash_worker_for", lambda *a, **k: pytest.fail("/approvals reached the slash worker"))
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a, **k: False)
    monkeypatch.setattr(server, "broadcast_session_info", lambda *a, **k: None)
    session = {"session_key": KEY, "agent": None, "profile_home": None, "running": False,
               "history": [], "history_lock": threading.Lock()}
    monkeypatch.setitem(server._sessions, SID, session)
    notified = []

    def notify(data):
        notified.append(data)
        threading.Timer(0.2, gate.resolve_gateway_approval, (KEY, "deny")).start()

    gate.register_gateway_notify(KEY, notify)
    token = approval_context.set_current_session_key(KEY)
    try:
        yield notified
    finally:
        approval_context.reset_current_session_key(token)
        gate.unregister_gateway_notify(KEY)
        preapproved.disable(KEY)


def _slash(command: str) -> str:
    response = server._methods["slash.exec"]("rid", {"session_id": SID, "command": command})
    assert "error" not in response, response
    return response["result"]["output"]


def test_tui_approvals_preapproved_enforces_on_the_live_session(live_chat):
    on = _slash("/approvals preapproved")

    assert "preapproved actions" in on
    assert preapproved.is_active(KEY)
    refused = gate.check_all_command_guards("git push --force origin main", "local")
    assert refused["approved"] is False and "preapproved" in refused["message"]
    assert live_chat == [], "a preapproved-only live session still prompted"

    off = _slash("/approvals manual")

    assert not preapproved.is_active(KEY)
    assert "Preapproved-only is off" in off and "git push --force origin main" in off
    asked = gate.check_all_command_guards("git push --force origin main", "local")
    assert asked["approved"] is False and live_chat, "leaving preapproved-only did not restore the prompt"


def test_tui_approvals_preapproved_refuses_while_the_live_session_is_yolo(live_chat):
    gate.enable_session_yolo(KEY)
    try:
        reply = _slash("/approvals preapproved")
    finally:
        gate.disable_session_yolo(KEY)

    assert "bypassed" in reply and not preapproved.is_active(KEY)
