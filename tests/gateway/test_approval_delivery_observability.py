"""Every boundary of the gateway approval delivery path must leave a bounded log record (#138133).

A Telegram DM reported an approval card the user never saw and a five-minute tool timeout; the
delivery chain (terminal gate → notifier handoff → platform send/ack → wait settle) had exactly
one outcome with no log at all ("sent"), so the failing boundary could not be identified from
logs. These tests pin the correlation records — request_id / session / message_id / settle
state only; never the command text.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

# Imported at MODULE level on purpose: gateway.run's import side effects (hermes_bootstrap's
# interrupted-update probe) stat the checkout's git dir, which sits inside the real Hermes home
# when the suite runs from a developer worktree — the home-I/O guard is fixture-scoped and only
# active during a test, so the probe must happen here at collection time.
import gateway.run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.run_turn_runner import TurnRunner
from gateway.platforms.base import SendResult
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from plugins.platforms.telegram.adapter import TelegramAdapter
from approval import gate as _approval
from approval import gateway_wait as wait_mod

SESSION = "agent:main:telegram:dm:1"
APPROVAL = {"command": "rm -rf /tmp/x", "description": "recursive delete", "pattern_key": "k"}


def _clear_queues():
    with _approval._lock:
        _approval._gateway_queues.clear()
        _approval._gateway_notify_cbs.clear()


def test_timeout_settle_leaves_dispatch_and_settle_records(monkeypatch, caplog):
    """An unanswered prompt must log both the notifier handoff and how the wait ended."""
    _clear_queues()
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)
    monkeypatch.setattr(wait_mod, "_poll_event", lambda event, session_key, **_kw: "timeout")
    with caplog.at_level(logging.INFO, logger="approval.gate"):
        decision = wait_mod._await_gateway_decision(SESSION, lambda data: None, APPROVAL)

    assert decision == {"resolved": False, "choice": None, "reason": None}
    records = [r.message for r in caplog.records]
    dispatch = [m for m in records if m.startswith("Approval prompt handed to gateway notifier")]
    settle = [m for m in records if m.startswith("Approval wait ended")]
    assert len(dispatch) == 1 and f"session={SESSION}" in dispatch[0]
    assert len(settle) == 1 and "state=timeout, resolved=False, choice=None" in settle[0]
    # Bounded by contract: correlation fields only, never the command being approved.
    assert "rm -rf" not in " ".join(records)


def test_acknowledged_card_leaves_a_delivery_record(tmp_path, monkeypatch, caplog):
    """A platform-acked card must log its message_id — the acknowledgement entry #138133 lacked."""
    (tmp_path / "config.yaml").write_text("display: {}")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    class _ButtonAdapter:
        typed_command_prefix = "/"

        def pause_typing_for_chat(self, chat_id: str) -> None:
            return None

        async def send_exec_approval(self, *a: Any, **k: Any) -> SendResult:
            return SendResult(success=True, message_id="card-1")

        async def send(self, chat_id: str, message: str, **k: Any) -> SendResult:
            return SendResult(success=True, message_id="m2")

    monkeypatch.setattr("gateway.platforms.base_exec_approval.approval_timeout_seconds", lambda: 300)
    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(
        _status_adapter=_ButtonAdapter(), _status_chat_id="C1", _status_thread_metadata={"thread_id": "77"},
        session_key=SESSION,
    )

    class _Fut:
        def __init__(self, result): self._r = result
        def result(self, timeout=None): return self._r

    runner._schedule = lambda coro, _label: _Fut(asyncio.run(coro))
    runner._close_native_stream_boundary = lambda _why: None

    data = dict(APPROVAL, request_id="req-1")
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        runner._approval_notify_sync(data)

    delivered = [r.message for r in caplog.records if r.message.startswith("Exec approval card delivered")]
    assert len(delivered) == 1
    assert "message_id=card-1" in delivered[0] and "request_id=req-1" in delivered[0]
    assert f"session={SESSION}" in delivered[0]
    # Labelled as the REQUESTED lane: a stale-thread fallback can deliver elsewhere, so "thread=" would lie.
    assert "requested_chat=C1" in delivered[0] and "requested_thread=77" in delivered[0]
    assert " chat=" not in delivered[0] and " thread=" not in delivered[0]
    assert "rm -rf" not in delivered[0]


def test_handoff_failure_still_logs_the_wait_side_boundary(monkeypatch, caplog):
    """A raising notifier keeps its existing warning; the handoff INFO must not fire for it."""
    _clear_queues()
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)

    def _raising_notify(data):
        raise RuntimeError("boundary gone")

    with caplog.at_level(logging.INFO, logger="approval.gate"):
        decision = wait_mod._await_gateway_decision(SESSION, _raising_notify, APPROVAL)

    assert decision["notify_failed"] is True
    assert not [r for r in caplog.records if r.message.startswith("Approval prompt handed")]
    assert any(r.levelno == logging.WARNING and "notify failed" in r.message for r in caplog.records)


@pytest.mark.parametrize("text_ok, level, local", [
    (False, logging.WARNING, False), (True, logging.INFO, False), (False, logging.WARNING, True),
])
def test_text_fallback_send_leaves_a_record(tmp_path, monkeypatch, caplog, text_ok, level, local):
    """A failed card falls back to text; that send's own outcome must be logged, success or not."""
    (tmp_path / "config.yaml").write_text("display: {}")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    class _FailingCardAdapter:
        typed_command_prefix = "/"

        def pause_typing_for_chat(self, chat_id: str) -> None:
            return None

        async def send_exec_approval(self, *a: Any, **k: Any) -> SendResult:
            return SendResult(success=False, error="Not connected")

        async def send(self, chat_id: str, message: str, **k: Any) -> SendResult:
            return SendResult(success=True, message_id="t1") if text_ok else SendResult(success=False, error="Not connected")

    monkeypatch.setattr("gateway.platforms.base_exec_approval.approval_timeout_seconds", lambda: 300)
    runner = object.__new__(TurnRunner)
    runner._ctx = SimpleNamespace(
        _status_adapter=_FailingCardAdapter(), _status_chat_id="C1", _status_thread_metadata=None, session_key=SESSION)
    runner._schedule = lambda coro, _label: SimpleNamespace(result=lambda timeout=None, _r=asyncio.run(coro): _r)
    runner._close_native_stream_boundary = lambda _why: None

    authority = Mock()
    if local:
        runner._ctx.source = SessionSource(platform=Platform.LOCAL, chat_id="local")
        runner._approval_owner = (authority, "local", 1)
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        if text_ok or local:
            runner._approval_notify_sync(dict(APPROVAL, request_id="req-1"))
        else:
            with pytest.raises(RuntimeError, match="Approval notification was not delivered"):
                runner._approval_notify_sync(dict(APPROVAL, request_id="req-1"))

    if local:
        authority.register_approval.assert_called_once()
    text = [r for r in caplog.records if r.message.startswith("Exec approval text prompt send")]
    assert len(text) == 1 and text[0].levelno == level
    assert f"success={text_ok}" in text[0].message and "request_id=req-1" in text[0].message
    assert "rm -rf" not in text[0].message


@pytest.mark.parametrize(
    "delivery", ["flood_then_sent", "flood_over_cap", "flood_twice", "both_failed",
                 "card_ack_lost", "text_ack_lost", "index_failed"],
)
@pytest.mark.asyncio
async def test_telegram_approval_settles_by_delivery_outcome(monkeypatch, caplog, delivery):
    errors = pytest.importorskip("telegram.error")
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)
    pending = []

    def stop_waiting(event, session_key, **kwargs):
        pending.extend(_approval._gateway_queues[session_key])
        return "interrupted"

    poll = Mock(side_effect=stop_waiting)
    monkeypatch.setattr(wait_mod, "_poll_event", poll)
    sleep = AsyncMock()
    monkeypatch.setattr("plugins.platforms.telegram.telegram_resolved_prompt.sleep", sleep, raising=False)
    refused = errors.BadRequest("Chat not found")
    sent = SimpleNamespace(message_id=42, chat_id=1)
    replies = {
        "flood_then_sent": [errors.RetryAfter(5), sent],
        "flood_over_cap": [errors.RetryAfter(7), sent],
        "flood_twice": [errors.RetryAfter(5), errors.RetryAfter(5), sent],
        "both_failed": [refused, refused],
        "card_ack_lost": [errors.TimedOut()],
        "text_ack_lost": [refused, errors.TimedOut()],
        "index_failed": [sent],
    }
    bot_send = AsyncMock(side_effect=replies[delivery])
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test"))
    adapter._bot = SimpleNamespace(send_message=bot_send)
    adapter._rich_send_disabled = True
    if delivery == "index_failed":
        monkeypatch.setattr(adapter._dm_prompt_index, "remember", Mock(side_effect=RuntimeError("index unavailable")))
    turn = TurnRunner(None, TurnContext(
        _status_adapter_pinned=adapter, _status_chat_id="1", session_key=SESSION,
        _loop_for_step=asyncio.get_running_loop(),
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm"),
    ))
    _clear_queues()
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        decision = await asyncio.to_thread(wait_mod._await_gateway_decision, SESSION, turn._approval_notify_sync, APPROVAL)

    if delivery == "both_failed":
        assert decision["notify_failed"] is True
        poll.assert_not_called()
    else:
        assert not decision.get("notify_failed")
        poll.assert_called_once()
        assert len(pending) == 1
    assert not _approval._gateway_queues.get(SESSION)
    assert bot_send.await_count == len(replies[delivery])
    bot_calls = bot_send.await_args_list
    keyboard = bot_calls[0].kwargs["reply_markup"]
    if delivery in ("flood_then_sent", "flood_twice"):
        sleep.assert_awaited_once_with(5)
        assert bot_calls[0] == bot_calls[1]
    else:
        sleep.assert_not_awaited()
    if delivery in ("flood_then_sent", "card_ack_lost", "index_failed"):
        data = keyboard.inline_keyboard[0][0].callback_data
        card = int(data.rsplit(":", 1)[1])
        assert adapter._approval_state[card] == SESSION
        assert adapter._approval_request_ids[card] == pending[0].data["request_id"]
        assert adapter._approval_kinds[card] == "command"
        tap = SimpleNamespace(message=None, inline_message_id=None, from_user=SimpleNamespace(id=1), data=data)
        assert adapter._dm_prompt_index.track(tap, adapter._bot).message is (sent if delivery == "flood_then_sent" else None)
    else:
        assert not adapter._approval_state
        assert bot_calls[-1].kwargs.get("reply_markup") is None
    if delivery == "text_ack_lost":
        assert "outcome=ambiguous" in caplog.text
