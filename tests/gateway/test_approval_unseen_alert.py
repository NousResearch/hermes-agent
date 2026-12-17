"""A local chat's approval no Hermes app put on screen sends ONE opt-in alert before it expires.

Drives the real approval wait (``_await_gateway_decision``) with ``TurnRunner._approval_notify_sync``
as its notifier, so the prompt is registered for the chat's viewers exactly as in a served turn; the
only stand-ins are the viewer table and the home-channel transport the alert goes out on.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from approval import context as approval_context
from approval import gate
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner

SESSION_KEY = "unseen-alert-session"


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()
    gate._gateway_queues.clear()


def _turn(loop, sent, *, presented):
    from gateway.session_pending_controls import PendingControls
    events = SimpleNamespace(lock=threading.RLock(), publish=lambda *a, **k: None)
    controls = PendingControls(events)

    def register_approval(sid, gen, route, data, timeout_s=None):
        controls.register(sid, route, gen, data, timeout_s=timeout_s)
        if presented:  # the Desktop parks the card, then reports it on screen
            assert gate.ack_gateway_approval(route, data["request_id"]) is True

    authority = SimpleNamespace(profile_id="/nonexistent/hermes-home", check_approval_generation=lambda *a: None,
                                register_approval=register_approval)
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL, chat_id="s"), session_key=SESSION_KEY,
                                user_config={})
    turn._approval_owner = (authority, "s", 1)
    turn._render_approval_sync = lambda data: None

    async def send(platform, home, transport, message, failure_fmt):
        sent.append((home.chat_id, message))
        return True

    home = SimpleNamespace(chat_id="home-chat")
    turn._runner = SimpleNamespace(
        _profile_configs={}, _send_home_channel_message=send,
        _served_home_channel_transports=lambda: iter([(None, Platform.TELEGRAM, None, home, object())]))
    turn._schedule = lambda coro, _msg: asyncio.run_coroutine_threadsafe(coro, loop)
    return turn


@pytest.mark.parametrize("presented", [False, True])
def test_one_alert_only_when_no_client_showed_the_prompt(monkeypatch, loop, presented):
    monkeypatch.setattr(approval_context, "_get_approval_config",
                        lambda: {"mode": "manual", "timeout": 3, "unseen_alert_after": 1})
    sent = []
    turn = _turn(loop, sent, presented=presented)
    request = {}

    def notify(data):
        request.update(data)
        turn._approval_notify_sync(data)

    decision = gate._await_gateway_decision(SESSION_KEY, notify, {
        "command": "rm -rf /srv/secret-build", "description": "recursive delete",
        "pattern_key": "rm", "pattern_keys": ["rm"]})

    assert decision["resolved"] is False  # nobody answered: the prompt expired fail-closed
    if presented:
        assert sent == []
    else:
        assert len(sent) == 1
        chat, text = sent[0]
        assert chat == "home-chat" and "secret-build" not in text
    # A late answer (a tap on any surface after expiry) cannot authorize the expired request.
    assert gate.resolve_gateway_approval(SESSION_KEY, "once", request_id=request["request_id"]) == 0
