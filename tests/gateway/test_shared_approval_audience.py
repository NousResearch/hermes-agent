"""A shared chat with narrowed ``approvals.approvers`` shows who may answer; with the opt-in
``approvals.shared_chat_always: false`` it never writes Always.

Two members (Alice asks, Bob is another member) share one Telegram thread session. The card names
who can answer and Bob's approval is refused. By default Always stays offered and writes the rule;
opted in, an Always answer covers this chat's session only and leaves ``command_allowlist`` untouched.
"""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import hermes_yaml as yaml

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra={})})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner._running_agents = {}
    runner._background_tasks = set()
    return runner


def _event(text, user_id):
    return MessageEvent(text=text, message_id="m1", source=SessionSource(
        platform=Platform.TELEGRAM, chat_id="-100group", chat_type="group", thread_id="t1",
        user_id=user_id, user_name=user_id.title()))


def _config():
    from hermes_constants import get_hermes_home

    return yaml.safe_load((get_hermes_home() / "config.yaml").read_text(encoding="utf-8")) or {}


def _raise_approval(session_key, results):
    """The agent thread of Alice's turn hits a dangerous command and blocks on the approval."""
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gate import check_all_command_guards
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="telegram", chat_id="-100group", chat_type="group", thread_id="t1",
                              user_id="alice", user_name="Alice", session_key=session_key)
    key = set_current_session_key(session_key)
    try:
        results.append(check_all_command_guards("rm -rf /srv/build", "local"))
    finally:
        reset_current_session_key(key)
        clear_session_vars(tokens)


@pytest.fixture(autouse=True)
def _gateway_env(monkeypatch):
    from approval import gate

    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    gate._gateway_queues.clear()
    gate._session_approved.clear()
    yield
    gate._gateway_queues.clear()
    gate._session_approved.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "answerer", "audience"), [
    # Default: the card names who answers, and Always stays offered and writes its rule as before.
    ({"approvers": []}, "alice", "Who can answer: Alice, a listed approver or an admin."),
    ({"approvers": [], "shared_chat_always": False}, "alice", "Who can answer: Alice, a listed approver or an admin."),
    # Separate review: the requester is not an approver; only the listed reviewer approves.
    ({"approvers": ["carol"], "approvers_only": True, "shared_chat_always": False}, "carol",
     "Who can approve: a listed approver or an admin. Anyone here can deny."),
])
async def test_shared_chat_card_names_who_answers_and_always_is_opt_out(policy, answerer, audience):
    from approval.gate import register_gateway_notify, unregister_gateway_notify
    from hermes_constants import get_hermes_home

    keeps_always = policy.get("shared_chat_always", True)
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(
        {"approvals": {"mode": "manual", "timeout": 30, **policy}}), encoding="utf-8")
    runner = _runner()
    session_key = runner._session_key_for_source(_event("x", "alice").source)
    cards, results = [], []
    register_gateway_notify(session_key, cards.append)
    worker = threading.Thread(target=_raise_approval, args=(session_key, results), daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while not cards and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert cards, f"no approval card was raised: {results}"
        card = cards[0]
        assert card["allow_permanent"] is keeps_always

        from gateway.approval_actor import request_audience_line
        from gateway.run import _format_exec_approval_fallback
        line = request_audience_line(session_key, card["request_id"])
        assert line == audience
        text = _format_exec_approval_fallback(card["command"], card["description"], "/",
                                              allow_permanent=card["allow_permanent"], audience=line)
        assert audience in text and ("/approve always" in text) is keeps_always

        # Another member cannot approve on the requester's behalf.
        refused = await runner._handle_approve_command(_event("/approve always", "bob"))
        assert refused.startswith("Only ")
        assert worker.is_alive()

        reply = await runner._handle_approve_command(_event("/approve always", answerer))
        worker.join(timeout=10)
        assert results and results[0]["approved"] is True
        if keeps_always:
            assert "permanently" in reply and _config().get("command_allowlist")
        else:  # the typed `always` still runs the command, but writes no durable grant
            assert "for this session" in reply and not _config().get("command_allowlist")
    finally:
        unregister_gateway_notify(session_key)
